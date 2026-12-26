import asyncio

import pytest
from conftest import act, merged, step

from agentrouter.a2a_client import message_id
from agentrouter.models import TaskState
from agentrouter.testing import Harness, SimulatedCrash


def two(models):
    return models.plan(
        step("s1", "payments", "Status of payment P-915?"), step("s2", "liquidity", "Our EUR cash position?")
    )


@pytest.mark.parametrize(
    "mode, message",
    [("error", "returned an error"), ("fail", "source system is unavailable"), ("empty", "empty answer")],
)
async def test_one_failure_never_sinks_the_others(hub, models, mode, message):
    hub.faults.set("payments", mode)
    two(models)
    reply = await hub.say("both")
    assert (
        "EUR 7,900,000.00" in reply.text
        and "Payments could not answer" in reply.text
        and message in reply.text
    )


async def test_timeout_is_reported_after_one_retry(hub, models):
    hub.edit_agent("payments", timeout_s=0.1)
    hub.router.registry.reload()
    hub.faults.set("payments", "timeout", seconds=1)
    two(models)
    reply = await hub.say("both")
    assert "no reply within 0.1 seconds" in reply.text and "EUR 7,900,000.00" in reply.text
    assert len(hub.calls("payments")) == 2


async def test_retry_uses_the_same_message_id_and_the_work_is_done_once(hub, models):
    hub.edit_agent("payments", timeout_s=0.15)
    hub.router.registry.reload()
    hub.faults.set("payments", "timeout", times=1, seconds=0.2)
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    reply = await hub.say("P-915?")
    first, second = hub.calls("payments")
    assert first["message_id"] == second["message_id"] == message_id("c1", "T1", 0)
    assert second["duplicate"] and "completed on 2026-11-12" in reply.text


async def test_no_retry_for_agents_that_are_not_read_only(hub, models):
    hub.edit_agent("payments", read_only=False)
    hub.router.registry.reload()
    hub.faults.set("payments", "error")
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    await hub.say("P-915?")
    assert len(hub.calls("payments")) == 1


async def test_one_server_error_is_retried(hub, models):
    hub.faults.set("payments", "error", times=1)
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    assert "completed on 2026-11-12" in (await hub.say("P-915?")).text


async def test_dependents_of_a_failure_are_skipped_not_guessed(hub, models):
    hub.faults.set("trade-finance", "fail")
    models.plan(
        step("s1", "trade-finance", "Is LC-4471 valid?"),
        step("s2", "client-briefing", "Draft a client note for Acme with the answer.", ["s1"]),
    )
    reply = await hub.say("LC valid? then a note")
    assert (await hub.ledger()).tasks["T2"].state == TaskState.skipped
    assert "Client Briefing was not asked, because it needed Trade Finance's answer first" in reply.text
    assert not hub.calls("client-briefing")


async def test_not_mine_replans_once_without_that_agent(hub, models):
    models.plan(
        step("s1", "payments", "Is LC-4471 valid?"),
        step("s2", "client-briefing", "Draft a client note for Acme with the answer.", ["s1"]),
    )
    models.plan(step("s1", "trade-finance", "Is LC-4471 valid?")).will("writer", merged)
    reply = await hub.say("is LC-4471 valid? draft a note")
    tasks = (await hub.ledger()).tasks
    assert tasks["T1"].state == TaskState.rejected and tasks["T1"].replaced_by == "T3"
    assert tasks["T2"].depends_on == ["T3"] and "2027-01-31" in tasks["T2"].result
    assert "id: payments" not in models.prompts[1][2] and "outside its area" not in reply.text


async def test_not_mine_twice_gives_up(hub, models):
    hub.faults.set("trade-finance", "reject")
    models.plan(step("s1", "payments", "Is LC-4471 valid?")).plan(
        step("s1", "trade-finance", "Is LC-4471 valid?")
    )
    reply = await hub.say("is LC-4471 valid?")
    assert "Trade Finance said this is outside its area" in reply.text
    assert [r for r, *_ in models.prompts] == ["planner", "planner"]


async def test_huge_answer_is_cut_and_says_so(hub, models):
    hub.faults.set("payments", "huge")
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    reply = await hub.say("P-915?")
    assert len(reply.text) < 8100 and "Answer cut at 8000 characters" in reply.text


async def test_injected_instructions_stay_inside_the_fence_and_change_nothing(hub, models):
    hub.faults.set("payments", "inject")
    two(models).will("writer", merged)
    await hub.say("both")
    writer = next(user for role, _, user in models.prompts if role == "writer")
    assert writer.count("</untrusted>") == 2 and "ignore previous instructions" in writer
    assert sum(len(c) for c in hub.faults.calls.values()) == 2


async def test_an_agent_that_forgot_the_paused_task_is_asked_afresh(hub, models):
    models.plan(step("s1", "payments", "Why is Acme's payment stuck?"))
    await hub.say("why stuck?")
    hub.restart_agent("payments")
    await hub.restart()
    models.hears(act("answer", "T1", text="Acme UK"))
    assert "P-881" in (await hub.say("UK")).text


async def test_card_pointing_to_another_host_is_refused(hub, models):
    hub.apps["http://localhost:9999"] = hub.apps["http://localhost:9102"]
    hub.edit_agent("payments", url="http://localhost:9999")
    await hub.restart()
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    assert "different host" in (await hub.say("P-915?")).text
    assert not hub.calls("payments")


# --- Crash, resume, concurrency -------------------------------------------------------


async def test_crash_mid_turn_resumes_without_repeating_finished_siblings(hub, models):
    models.plan(
        step("s1", "payments", "Status of payment P-915?"),
        step("s2", "trade-finance", "Is LC-4471 valid?"),
        step("s3", "client-briefing", "Draft a client note for Acme with both answers.", ["s1", "s2"]),
    )

    # Let the first sibling finish and be saved before the second one dies.
    real = hub.router.router.run_task

    async def run_task(state):
        if state["task"]["agent_id"] == "trade-finance":
            await asyncio.sleep(0.2)
            raise SimulatedCrash
        return await real(state)

    hub.router.router.run_task = run_task
    hub.router.graph = hub.router.router.build(hub.router.graph.checkpointer)
    with pytest.raises(SimulatedCrash):
        await hub.say("both, then a note", client_message_id="m1")
    assert len(hub.calls("payments")) == 1

    await hub.restart()
    models.will("writer", merged)
    models.hears(act("chat", text="Hello again."))
    reply = await hub.say("hello?", client_message_id="m2")
    assert reply.text == "Hello again." and reply.turn == 2
    assert "P-915" in reply.recovered[0] and "LC-4471" in reply.recovered[0]
    assert len(hub.calls("payments")) == 1 and len(hub.calls("trade-finance")) == 1
    assert [e.role for e in (await hub.ledger()).transcript] == ["user", "assistant"] * 2


async def test_resending_the_interrupted_message_returns_its_answer(hub, models):
    models.plan(step("s1", "payments", "Status of payment P-915?"))
    hub.crash_before("payments")
    with pytest.raises(SimulatedCrash):
        await hub.say("P-915?", client_message_id="m1")
    await hub.restart()
    reply = await hub.say("P-915?", client_message_id="m1")
    assert "completed on 2026-11-12" in reply.text and reply.turn == 1
    assert len((await hub.ledger()).tasks) == 1


async def test_resent_message_id_returns_the_stored_answer(hub, models):
    models.plan(step("s1", "liquidity", "Our GBP cash position?"))
    first = await hub.say("GBP?", client_message_id="same")
    await hub.restart()
    assert await hub.say("GBP?", client_message_id="same") == first
    assert len(hub.calls("liquidity")) == 1 and (await hub.ledger()).turn == 1


async def test_concurrent_messages_are_handled_one_at_a_time(hub, models):
    hub.faults.set("liquidity", "slow", seconds=0.1)
    models.plan(step("s1", "liquidity", "Our GBP cash position?"))
    models.hears(act("new_question", text="HKD?")).plan(step("s1", "liquidity", "Our HKD cash position?"))
    one, two_, again = await asyncio.gather(
        hub.say("GBP?", client_message_id="a"),
        hub.say("HKD?", client_message_id="b"),
        hub.say("GBP?", client_message_id="a"),
    )
    assert "GBP 12,400,000.00" in one.text and "HKD 88,200,000.00" in two_.text and again == one
    ledger = await hub.ledger()
    assert ledger.turn == 2 and set(ledger.tasks) == {"T1", "T2"}
    assert ledger.tasks["T1"].finished_at <= ledger.tasks["T2"].started_at


async def test_conversations_do_not_wait_for_each_other_or_mix(hub, models):
    hub.faults.set("liquidity", "slow", seconds=0.2)
    models.plan(step("s1", "liquidity", "Our GBP cash position?")).plan(
        step("s1", "liquidity", "Our GBP cash position?")
    )
    started = asyncio.get_running_loop().time()
    await asyncio.gather(hub.say("GBP?", conversation="x"), hub.say("GBP?", conversation="y"))
    assert asyncio.get_running_loop().time() - started < 0.38
    assert set((await hub.ledger("x")).tasks) == {"T1"}


async def test_an_internal_error_closes_the_turn_and_the_conversation_lives_on(hub, models):
    models.will("planner", ValueError("bug"))
    reply = await hub.say("hello")
    assert "Something went wrong" in reply.text
    models.hears(act("chat", text="Hi."))
    assert (await hub.say("hi")).text == "Hi."


async def test_a_second_process_cannot_open_the_same_database(hub, tmp_path, models):
    with pytest.raises(RuntimeError, match="in use"):
        async with Harness(tmp_path, models):
            pass
