"""Every row of the action table, beyond the four-turn script."""

import pytest
from conftest import BROKEN, act, merged, step

from agentrouter.models import StoredAnswer, TaskState

UK, HK = "Acme UK", "Acme HK"


async def start(hub, models, *, answered=None):
    """T1 briefing done, T2 payments asking which Acme entity (or answered)."""
    models.plan(
        step("s1", "client-briefing", "Give a briefing on Acme.", facts=["client"]),
        step("s2", "payments", "Why is Acme's payment stuck?", facts=["client"]),
        facts={"client": "Acme"},
    )
    await hub.say("Brief me on Acme and why is its payment stuck?")
    if answered:
        models.hears(act("answer", "T2", text=answered))
        await hub.say(answered)


# --- Answers --------------------------------------------------------------------------


async def test_wrong_task_id_with_one_open_question_goes_to_that_question(hub, models):
    await start(hub, models)
    models.hears(act("answer", "T9", text=UK))
    assert "P-881" in (await hub.say("UK")).text


async def test_answer_with_nothing_open_asks_the_user(hub, models):
    await start(hub, models, answered=UK)
    before = len(hub.calls("payments"))
    models.hears(act("answer", "T2", text="UK"))
    assert "no open question" in (await hub.say("UK")).text
    assert len(hub.calls("payments")) == before


async def test_answer_and_new_question_in_one_message(hub, models):
    await start(hub, models)
    models.hears(act("answer", "T2", text=UK), act("new_question", text="What is our HKD position?"))
    models.plan(step("s1", "liquidity", "What is our HKD cash position?")).will("writer", merged)
    reply = await hub.say("The UK one, and what's our HKD position?")
    assert "P-881" in reply.text and "HKD 88,200,000.00" in reply.text
    ledger = await hub.ledger()
    assert (
        set(ledger.tasks) == {"T1", "T2", "T3"} and "What is our HKD" not in hub.calls("payments")[-1]["text"]
    )


async def test_known_fact_answers_the_question_without_asking(hub, models):
    models.plan(step("s1", "payments", "Why is Acme's payment stuck?"), facts={"client_entity": UK})
    reply = await hub.say("I look after Acme UK. Why is Acme's payment stuck?")
    assert "P-881" in reply.text and not reply.questions
    calls = hub.calls("payments")
    assert len(calls) == 2 and calls[1]["task_id"] and calls[1]["text"] == UK


async def test_a_fact_about_another_client_does_not_answer(hub, models):
    models.plan(step("s1", "payments", "Why is Globex's payment late?"), facts={"client_entity": UK})
    reply = await hub.say("Globex?")
    assert reply.questions[0]["options"] == ["Globex DE", "Globex SG"]


async def test_two_different_questions_each_get_their_own_answer(hub, models):
    models.plan(
        step("s1", "payments", "Why is Acme's payment stuck?"),
        step("s2", "client-briefing", "Draft a client note for Globex."),
    )
    reply = await hub.say("Why is Acme's payment stuck, and draft Globex a note")
    assert "Payments asks" in reply.text and "Client Briefing asks" in reply.text
    models.hears(act("answer", "T1", text=UK), act("answer", "T2", text="We will call on Friday.")).will(
        "writer", merged
    )
    reply = await hub.say("UK. Say we will call on Friday.")
    assert hub.calls("payments")[-1]["text"] == UK
    assert hub.calls("client-briefing")[-1]["text"] == "We will call on Friday."
    assert not reply.questions


async def test_identical_questions_are_asked_once_and_answered_together(hub, models):
    models.plan(
        step("s1", "payments", "Why is Acme's payment stuck?"),
        step("s2", "trade-finance", "Are Acme's letters of credit valid?"),
    )
    reply = await hub.say("Acme payment and LC?")
    assert len(reply.questions) == 1 and reply.text.count("Which Acme entity") == 1
    assert "Payments and Trade Finance ask" in reply.text
    models.hears(act("answer", "T1", text=UK)).will("writer", merged)
    reply = await hub.say("UK")
    assert "P-881" in reply.text and "LC-4471" in reply.text and not reply.questions
    assert hub.calls("payments")[-1]["text"] == hub.calls("trade-finance")[-1]["text"] == UK


async def test_answer_that_contradicts_an_assumption_reruns_that_task(hub, models):
    models.plan(
        step("s1", "compliance", "What is Acme's screening status?", facts=["client"]),
        step("s2", "payments", "Why is Acme's payment stuck?", facts=["client"]),
        facts={"client": "Acme"},
    )
    reply = await hub.say("Acme: screening and stuck payment?")
    assert "Assuming the lead entity, Acme UK" in reply.text
    models.hears(act("answer", "T2", text=HK)).will("writer", merged)
    reply = await hub.say("HK")
    ledger = await hub.ledger()
    assert ledger.tasks["T1"].state == TaskState.stale and ledger.tasks["T1"].replaced_by == "T3"
    assert "Acme HK: screening is clear" in reply.text and "P-902" in reply.text


async def test_refining_a_group_to_an_entity_leaves_finished_work_alone(hub, models):
    await start(hub, models, answered=UK)
    ledger = await hub.ledger()
    assert ledger.tasks["T1"].state == TaskState.completed  # it used client = Acme
    assert ledger.facts["client"].value == "Acme" and ledger.facts["client_entity"].value == UK


async def test_vague_answer_two_round_limit(hub, models):
    hub.faults.set("payments", "ask")
    models.plan(step("s1", "payments", "Why is Acme's payment stuck?"))
    await hub.say("why stuck")
    for expected_open in (True, False):
        models.hears(act("answer", "T1", text="not sure"))
        reply = await hub.say("not sure")
        assert bool(reply.questions) is expected_open
    assert "still needs to know" in reply.text
    assert (await hub.ledger()).tasks["T1"].state == TaskState.failed
    assert len(hub.calls("payments")) == 3
    assert "booking_reference" not in (await hub.ledger()).facts


async def test_wrong_answer_is_not_recorded_as_a_fact(hub, models):
    await start(hub, models)
    models.hears(act("answer", "T2", text="Acme France"))
    reply = await hub.say("Acme France")
    assert "client_entity" not in (await hub.ledger()).facts and reply.questions


async def test_expired_question_can_still_be_answered(hub, models):
    hub.settings.question_ttl_s = 0
    await start(hub, models)
    models.hears(act("answer", "T2", text=UK))
    reply = await hub.say("UK")
    ledger = await hub.ledger()
    assert ledger.tasks["T2"].expired and ledger.tasks["T2"].state == TaskState.canceled
    assert ledger.tasks["T2"].replaced_by == "T3" and "P-881" in reply.text and "expired" in reply.text


async def test_ignored_question_stays_open_with_a_reminder_then_resumes(hub, models):
    await start(hub, models)
    first = (await hub.ledger()).tasks["T2"]
    models.hears(act("new_question", text="Our HKD position?")).plan(
        step("s1", "liquidity", "Our HKD cash position?")
    )
    reply = await hub.say("Our HKD position?")
    reminder = [line for line in reply.text.splitlines() if line.startswith("Still open")]
    assert len(reminder) == 1 and "HKD 88,200,000.00" in reply.text
    models.hears(act("answer", "T2", text=UK))
    await hub.say("back to that: UK")
    again = (await hub.ledger()).tasks["T2"]
    assert again.state == TaskState.completed and again.a2a_task_id == first.a2a_task_id


# --- Follow-ups -----------------------------------------------------------------------


async def test_follow_up_on_several_results_from_the_ledger_calls_no_agent(hub, models):
    await start(hub, models, answered=UK)
    before = sum(len(c) for c in hub.faults.calls.values())
    models.hears(act("follow_up", "T1", "T2", text="Is P-881 on the agenda?", from_stored=True))
    models.will(
        "writer",
        StoredAnswer(
            covered=True, text="Client Briefing: the agenda has supplier payments. Payments: P-881."
        ),
    )
    reply = await hub.say("is that on the agenda?")
    assert reply.text.startswith("Client Briefing: the agenda") and not reply.task_ids
    assert sum(len(c) for c in hub.faults.calls.values()) == before


@pytest.mark.parametrize("stored", [StoredAnswer(covered=False), BROKEN])
async def test_follow_up_on_several_results_falls_back_to_one_task_per_owner(hub, models, stored):
    await start(hub, models, answered=UK)
    models.hears(
        act(
            "follow_up",
            "T1",
            "T2",
            text="More?",
            from_stored=True,
            requests={"T1": "Who is Acme's relationship manager?", "T2": "When is payment P-881 due?"},
        )
    ).will("writer", stored, merged)
    await hub.say("more on both")
    ledger = await hub.ledger()
    for new, old in (("T3", "T1"), ("T4", "T2")):
        assert ledger.tasks[new].context_id == ledger.tasks[old].context_id
        assert ledger.tasks[new].reference_task_ids == [ledger.tasks[old].a2a_task_id]


async def test_stored_answer_with_an_invented_figure_is_replaced(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("follow_up", "T2", text="How much?", from_stored=True))
    models.will("writer", StoredAnswer(covered=True, text="Payments: GBP 9,999.00"))
    reply = await hub.say("how much was it?")
    assert "9,999.00" not in reply.text and "GBP 2,450,000.00" in reply.text


async def test_follow_up_about_another_entity_does_not_inherit_the_old_one(hub, models):
    """Found with a live model: the request said Acme HK, the inherited fact still said Acme UK."""
    await start(hub, models, answered=UK)
    models.hears(act("follow_up", "T2", requests={"T2": "Why is Acme HK's payment stuck?"}))
    reply = await hub.say("and the other one?")
    assert "P-902" in reply.text and "P-881" not in reply.text
    assert (await hub.ledger()).tasks["T3"].uses_facts == {}


async def test_a_correction_still_reaches_follow_ups(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("follow_up", "T2", requests={"T2": "When was Acme UK's payment put on hold?"}))
    await hub.say("when?")
    models.hears(act("correction", fact="client_entity", old_value=UK, value=HK)).will("writer", merged)
    reply = await hub.say("I meant Acme HK")
    tasks = (await hub.ledger()).tasks
    assert (
        tasks["T3"].state == TaskState.stale
        and tasks["T5"].request == "When was Acme HK's payment put on hold?"
    )
    assert tasks["T5"].depends_on == ["T4"] and "2026-11-20" in reply.text


async def test_the_interpreter_sees_what_the_owners_cover_and_no_one_else(hub, models):
    await start(hub, models, answered=UK)
    user = models.prompts[-1][2]
    assert "id: payments" in user and "id: client-briefing" in user and "id: liquidity" not in user


async def test_follow_up_on_an_unknown_task_asks_with_choices(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("follow_up", "T77", text="And the other one?"))
    reply = await hub.say("and the other one?")
    assert "Which result do you mean?" in reply.text and "Payments:" in reply.text
    assert len((await hub.ledger()).tasks) == 2


# --- Corrections ----------------------------------------------------------------------


async def test_correction_reruns_only_users_of_the_fact_and_dependents(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("new_question", text="note")).plan(
        step(
            "s1", "client-briefing", "Draft a client note for Acme UK on the hold.", ["T2"], ["client_entity"]
        ),
        step("s2", "liquidity", "Our GBP cash position?"),
    ).will("writer", merged)
    await hub.say("draft a note, and our GBP position")

    models.hears(act("correction", fact="client_entity", old_value=UK, value=HK)).will("writer", merged)
    reply = await hub.say("Sorry, I meant Acme HK")
    tasks = (await hub.ledger()).tasks
    assert [tasks[t].state.value for t in ("T1", "T2", "T3", "T4")] == [
        "completed",
        "stale",
        "stale",
        "completed",
    ]
    assert (tasks["T2"].replaced_by, tasks["T3"].replaced_by) == ("T5", "T6")
    assert tasks["T6"].depends_on == ["T5"] and "Acme HK" in tasks["T6"].request
    assert "P-902" in tasks["T5"].result and "P-902" in tasks["T6"].result
    assert "P-881" not in reply.text and "Changed client entity from Acme UK to Acme HK" in reply.text

    models.hears(act("correction", fact="client_entity", old_value=HK, value=UK)).will("writer", merged)
    reply = await hub.say("no, UK after all")
    assert "P-881" in reply.text and "P-902" not in reply.text
    assert (await hub.ledger()).facts["client_entity"].value == UK


async def test_correction_while_paused_cancels_and_restarts(hub, models):
    await start(hub, models)
    models.hears(act("correction", fact="client", old_value="Acme", value="Northwind")).will("writer", merged)
    reply = await hub.say("Sorry, I meant Northwind")
    tasks = (await hub.ledger()).tasks
    assert (tasks["T1"].state, tasks["T2"].state) == (TaskState.stale, TaskState.canceled)
    assert "P-944" in reply.text and "Oslo Seafood" in reply.text and not reply.questions
    assert await agent_state(hub, "payments", tasks["T2"].a2a_task_id) == "canceled"


async def test_correcting_the_group_drops_the_old_entity(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("correction", fact="client", old_value="Acme", value="Globex"))
    reply = await hub.say("I meant Globex")
    ledger = await hub.ledger()
    assert "client_entity" not in ledger.facts
    assert ledger.tasks["T4"].uses_facts == {"client": "Globex"} and "Which Globex entity" in reply.text


async def test_correction_with_a_wrong_fact_name_is_found_by_value_or_asked(hub, models):
    await start(hub, models, answered=UK)
    models.hears(act("correction", fact="company", old_value=UK, value=HK))
    assert "P-902" in (await hub.say("I meant HK")).text
    models.hears(act("correction", fact="colour", old_value="red", value="blue"))
    assert "What would you like to change?" in (await hub.say("I meant blue")).text


async def test_correction_that_is_really_the_answer_resumes_the_task(hub, models):
    await start(hub, models)
    models.hears(act("correction", fact="client", old_value="Acme", value=HK))
    assert "P-902" in (await hub.say("I meant Acme HK")).text
    ledger = await hub.ledger()
    assert set(ledger.tasks) == {"T1", "T2"} and ledger.tasks["T1"].state == TaskState.completed


async def test_an_action_without_its_words_gets_one_repair_attempt(hub, models):
    """Found with a live model: the right action and tasks, but no question to send."""
    await start(hub, models, answered=UK)
    models.hears(act("follow_up", "T2")).hears(
        act("follow_up", "T2", requests={"T2": "When was P-881 put on hold?"})
    )
    assert "2026-11-18" in (await hub.say("when?")).text
    assert "text and requests are empty" in models.prompts[-1][2]
    models.hears(act("follow_up", "T2")).hears(act("follow_up", "T2"))
    assert "Which result do you mean?" in (await hub.say("hm?")).text


async def test_a_second_try_at_a_refused_answer_reaches_the_agent(hub, models):
    """Found with a live model: it called "then try B" a correction of the answer the agent had refused."""
    hub.faults.set("payments", "ask", times=2)
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    await hub.say("P-915?")
    models.hears(act("answer", "T1", text="BR-A"))
    await hub.say("BR-A")
    models.hears(act("correction", fact="booking_reference", old_value="BR-A", value="BR-B"))
    reply = await hub.say("then try BR-B")
    assert "completed on 2026-11-12" in reply.text and hub.calls("payments")[-1]["text"] == "BR-B"


async def test_the_planner_is_told_what_is_already_being_handled(hub, models):
    await start(hub, models)
    models.hears(act("answer", "T2", text=UK), act("new_question", text="Our HKD position?"))
    models.plan(step("s1", "liquidity", "Our HKD cash position?")).will("writer", merged)
    await hub.say("UK, and our HKD position?")
    asked = next(user for role, _, user in reversed(models.prompts) if role == "planner")
    assert "Do not plan these again\n- T2: Why is Acme's payment stuck?" in asked


# --- Cancel, unclear, chat ------------------------------------------------------------


async def agent_state(hub, agent_id, task_id):
    from a2a.types.a2a_pb2 import GetTaskRequest

    from agentrouter.a2a_client import STATES

    agent = hub.router.registry.current.get(agent_id)
    client = await hub.router.router.client._client(agent)
    return STATES[(await client.get_task(GetTaskRequest(id=task_id))).status.state]


async def test_cancel_stops_the_task_here_and_at_the_agent(hub, models):
    await start(hub, models)
    models.hears(act("cancel"))  # no id: there is only one open question
    reply = await hub.say("skip it")
    task = (await hub.ledger()).tasks["T2"]
    assert task.state == TaskState.canceled and "Stopped: Payments" in reply.text and not reply.questions
    assert await agent_state(hub, "payments", task.a2a_task_id) == "canceled"


async def test_unclear_and_chat_call_no_agent(hub, models):
    await start(hub, models, answered=UK)
    before = sum(len(c) for c in hub.faults.calls.values())
    models.hears(act("unclear", text="Which one do you mean?", choices=["the briefing", "payment P-881"]))
    assert "the briefing / payment P-881" in (await hub.say("and that?")).text
    models.hears(act("chat", text="You're welcome."))
    assert (await hub.say("thanks")).text == "You're welcome."
    models.hears()
    assert "another way" in (await hub.say("???")).text
    assert sum(len(c) for c in hub.faults.calls.values()) == before
