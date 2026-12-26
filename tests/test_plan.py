import pytest
from conftest import BROKEN, step

from agentrouter.models import Fact, Ledger, Plan, Task, TaskState
from agentrouter.validate import validate_plan

AGENTS = {"a", "b"}


def errors(*steps, ledger=None, excluded=frozenset(), max_tasks=5):
    ledger = ledger or Ledger(conversation_id="c", turn=1)
    plan = Plan(steps=list(steps))
    return validate_plan(plan, ledger, AGENTS, max_tasks=max_tasks, max_depth=3, excluded=excluded)


def test_good_plans_pass():
    assert errors(step("s1", "a", "x"), step("s2", "b", "y", ["s1"])) == []
    assert errors() == []


@pytest.mark.parametrize(
    "steps, message",
    [
        ([step("s1", "zzz", "x")], "unknown agent"),
        ([step("s1", "a", "x", ["s9"])], "unknown dependency"),
        ([step("s1", "a", "x", ["T9"])], "unknown dependency"),
        ([step("s1", "a", "x", ["s2"]), step("s2", "b", "y", ["s1"])], "cycle"),
        ([step("s1", "a", "x", ["s1"])], "cycle"),
        ([step(f"s{i}", "a", f"x{i}") for i in range(6)], "at most 5"),
        ([step(f"s{i}", "a", f"x{i}", [f"s{i - 1}"] if i else []) for i in range(4)], "longest chain"),
        ([step("s1", "a", "x", facts=["nope"])], "unknown fact"),
        ([step("s1", "a", "Same  thing"), step("s2", "a", "same thing")], "repeats"),
        ([step("s1", "a", "  ")], "empty"),
        ([step("s1", "a", "x"), step("s1", "b", "y")], "unique"),
    ],
)
def test_bad_plans_are_rejected(steps, message):
    assert any(message in e for e in errors(*steps))


def test_ledger_dependencies_and_exclusions():
    ledger = Ledger(conversation_id="c", turn=2, facts={"client": Fact(value="Acme", turn=1)})
    ledger.tasks = {
        "T1": Task(id="T1", turn=1, agent_id="a", request="x", state=TaskState.stale, replaced_by="T2"),
        "T2": Task(id="T2", turn=1, agent_id="a", request="x", state=TaskState.completed),
        "T3": Task(id="T3", turn=1, agent_id="a", request="x", state=TaskState.failed),
    }
    assert errors(step("s1", "b", "y", ["T1"], ["client"]), ledger=ledger) == []  # T1 means T2 now
    assert "no usable result" in errors(step("s1", "b", "y", ["T3"]), ledger=ledger)[0]
    assert "declined" in errors(step("s1", "a", "y"), ledger=ledger, excluded={"a"})[0]


NOTE = ("s2", "client-briefing", "Draft a client note for Acme about LC-4471.")
CHECK = ("s1", "trade-finance", "Is letter of credit LC-4471 valid?")


async def test_a_draft_that_ignores_a_related_step_is_questioned_once(hub, models):
    """Found with a live model: the note was written before the answer it should contain was known."""
    from conftest import merged

    models.plan(step(*CHECK), step(*NOTE)).plan(step(*CHECK), step(*NOTE, ["s1"])).will("writer", merged)
    await hub.say("is LC-4471 valid, and draft a note")
    assert "s2 writes a text but takes nothing from s1" in models.prompts[1][2]
    assert "2027-01-31" in (await hub.ledger()).tasks["T2"].result


async def test_the_planner_may_stand_by_its_plan_and_a_worse_one_is_ignored(hub, models):
    from conftest import BROKEN

    other = step("s1", "nobody", "x")
    for n, second in enumerate(
        [Plan(steps=[step(*CHECK), step(*NOTE)]), Plan(steps=[other]), Plan(), BROKEN]
    ):
        models.plan(step(*CHECK), step(*NOTE)).will("planner", second)
        await hub.say("both", conversation=f"n{n}")
        tasks = (await hub.ledger(f"n{n}")).tasks
        assert [t.agent_id for t in tasks.values()] == ["trade-finance", "client-briefing"]
        assert not tasks["T2"].depends_on


def test_only_related_drafts_are_questioned():
    from agentrouter.validate import loose_drafts

    ledger = Ledger(conversation_id="c", turn=1)
    unrelated = step("s2", "b", "Draft a client note for Globex.")
    linked = step("s2", "b", "Draft a client note for Acme.", ["s1"])
    for second in (unrelated, linked, step("s2", "b", "What is Acme's screening status?")):
        assert (
            loose_drafts(Plan(steps=[step("s1", "a", "Why is Acme's payment stuck?"), second]), ledger) == []
        )


async def test_one_repair_attempt_with_the_errors(hub, models):
    models.plan(step("s1", "treasury-bot", "GBP position?"))
    models.plan(step("s1", "liquidity", "What is our GBP cash position?"))
    reply = await hub.say("GBP position?")
    assert "GBP 12,400,000.00" in reply.text
    assert "unknown agent 'treasury-bot'" in models.prompts[1][2]


async def test_second_bad_plan_fails_politely_and_calls_nobody(hub, models):
    models.plan(step("s1", "nobody", "x")).plan(step("s1", "nobody", "x"))
    reply = await hub.say("do a thing")
    assert "could not turn that into a workable plan" in reply.text
    assert not hub.faults.calls and not (await hub.ledger()).tasks


async def test_one_fact_name_with_several_values_is_not_an_agreed_fact(hub, models):
    from agentrouter.models import Plan, StatedFact

    several = [StatedFact(name="client_entity", value=v) for v in ("Acme UK", "Globex DE")]
    models.will(
        "planner",
        Plan(
            steps=[
                step("s1", "payments", "Payment status of Acme UK and Globex DE?", facts=["client_entity"])
            ],
            facts=several,
        ),
    )
    reply = await hub.say("payment status of Acme UK and Globex DE?")
    assert "P-881" in reply.text and "P-915" in reply.text
    assert not (await hub.ledger()).facts


async def test_limit_is_reported_to_the_user(hub, models):
    models.plan(step("s1", "liquidity", "Our GBP cash position?"), deferred=["screening for all clients"])
    reply = await hub.say("lots of things")
    assert "Left out because of the limit" in reply.text and "screening for all clients" in reply.text


async def test_model_outage_is_reported_and_the_next_message_works(hub, models):
    models.will("planner", BROKEN)
    assert "try again" in (await hub.say("GBP position?")).text
    models.will("interpreter", BROKEN)
    assert "try again" in (await hub.say("GBP position?")).text
    assert not hub.faults.calls


async def test_greeting_and_not_covered_call_nobody(hub, models):
    models.plan(chat_reply="Hello! Ask me about clients, payments or cash.")
    assert (await hub.say("hi", conversation="a")).text.startswith("Hello!")
    models.plan(not_covered=["the weather in Leeds"])
    assert (
        "Not covered by any available agent: the weather in Leeds"
        in (await hub.say("weather?", conversation="b")).text
    )
    models.plan().plan().plan(not_covered=["a song"])  # an empty plan is asked for again, then repaired
    assert "a song" in (await hub.say("sing", conversation="c")).text
    assert "the plan is empty" in models.prompts[-1][2]
    assert not hub.faults.calls
