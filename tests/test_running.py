import time

from conftest import act, merged, step

from agentrouter.models import TaskState


async def test_single_result_is_passed_through_word_for_word(hub, models):
    models.plan(step("s1", "compliance", "Screening status of Globex SG?"))
    reply = await hub.say("Is Globex SG clear?")
    assert reply.text == (await hub.ledger()).tasks["T1"].result
    assert [r for r, *_ in models.prompts] == ["planner"]  # no writer call


async def test_independent_tasks_run_in_parallel(hub, models):
    for agent in ("payments", "liquidity", "compliance"):
        hub.faults.set(agent, "slow", seconds=0.4)
    models.plan(
        step("s1", "payments", "Status of payment P-915?"),
        step("s2", "liquidity", "Our EUR cash position?"),
        step("s3", "compliance", "Screening status of Initech?"),
    ).will("writer", merged)
    started = time.monotonic()
    reply = await hub.say("three things")
    assert time.monotonic() - started < 0.9  # three times 0.4 in a row would be 1.2
    tasks = (await hub.ledger()).tasks.values()
    assert max(t.started_at for t in tasks) < min(t.finished_at for t in tasks)
    assert all(name in reply.text for name in ("Payments", "Liquidity", "Compliance"))


async def test_mixed_plan_runs_in_dependency_order_and_passes_results_on(hub, models):
    models.plan(
        step("s3", "client-briefing", "Draft a client note for Acme with the answers.", ["s1", "s2"]),
        step("s1", "trade-finance", "Is LC-4471 valid?"),
        step("s2", "compliance", "Screening status of Acme UK?"),
    ).will("writer", merged)
    await hub.say("check both, then draft")
    tasks = {t.agent_id: t for t in (await hub.ledger()).tasks.values()}
    note = tasks["client-briefing"]
    assert note.started_at >= max(tasks["trade-finance"].finished_at, tasks["compliance"].finished_at)
    assert "2027-01-31" in note.result and "2026-11-02" in note.result


async def test_an_agent_gets_only_its_request_facts_and_dependencies(hub, models):
    models.plan(
        step("s1", "client-briefing", "Brief me on Acme.", facts=["client"]),
        step("s2", "trade-finance", "Is LC-4471 valid?"),
        facts={"client": "Acme", "mood": "secretly worried"},
    ).will("writer", merged)
    await hub.say("I am secretly worried. Brief me on Acme, and is LC-4471 valid?")
    models.hears(act("new_question", text="Payment behind LC-4471?"))
    models.plan(step("s1", "payments", "Status of payment P-881?", ["T2"], ["client"]))
    await hub.say("payment?")
    sent = hub.calls("payments")[0]["text"]
    assert "Status of payment P-881?" in sent and "client: Acme" in sent and "2027-01-31" in sent
    assert "worried" not in sent and "Priya Shah" not in sent
    assert "Acme" not in hub.calls("trade-finance")[0]["text"]


async def test_new_work_may_wait_for_a_paused_task(hub, models):
    models.plan(step("s1", "payments", "Why is Acme's payment stuck?"))
    await hub.say("why stuck?")
    models.hears(act("new_question", text="Draft a client note with the reason"))
    models.plan(step("s1", "client-briefing", "Draft a client note for Acme with the hold reason.", ["T1"]))
    reply = await hub.say("and draft a note with the reason")
    assert "Client Briefing is waiting for Payments" in reply.text and not hub.calls("client-briefing")
    models.hears(act("answer", "T1", text="Acme UK")).will("writer", merged)
    await hub.say("UK")
    assert "LC-4471" in (await hub.ledger()).tasks["T2"].result


async def test_need_found_along_the_way_adds_one_task_once(hub, models):
    models.plan(step("s1", "payments", "What does it take to release payment P-881?"))
    models.plan(step("s1", "trade-finance", "What is the discrepancy on LC-4471?"))
    models.will("writer", merged)
    reply = await hub.say("what does it take to release P-881?")
    assert "bill of lading" in reply.text
    assert "also needs" in models.prompts[1][2]
    assert (await hub.ledger()).tasks["T2"].depends_on == ["T1"]  # linked by code
    assert [t.state for t in (await hub.ledger()).ordered()] == [TaskState.completed] * 2


async def test_need_that_does_not_matter_adds_nothing(hub, models):
    models.plan(step("s1", "payments", "What does it take to release payment P-881?")).plan()
    reply = await hub.say("release P-881?")
    assert reply.text == (await hub.ledger()).tasks["T1"].result


async def test_writer_that_invents_or_fails_is_replaced_by_sections(hub, models):
    from conftest import BROKEN

    for n, bad in enumerate(
        ["Payments and Liquidity: GBP 99,000,000.00.", "Payments says it is done.", BROKEN]
    ):
        models.plan(
            step("s1", "payments", "Status of payment P-915?"),
            step("s2", "liquidity", "Our EUR cash position?"),
        ).will("writer", bad)
        reply = await hub.say("both", conversation=f"w{n}")
        assert "**Payments**\n" in reply.text and "**Liquidity**\n" in reply.text
        assert "EUR 7,900,000.00" in reply.text and "99,000,000" not in reply.text


def test_amounts_keep_their_currency_directly_in_front():
    from agentrouter.respond import altered

    source = ["UK USD 21,300,000.00, HK USD 16,750,000.00. 62% used, due 2026-11-20."]
    for good in (
        "**USD 21,300,000.00** in the UK",
        "USD 16,750,000.00; 62%; 2026-11-20",
        "| USD 21,300,000.00 |",
    ):
        assert not altered(good, source)
    for bad in (
        "UK USD: 21,300,000.00",
        "$21,300,000.00",
        "| USD | 21,300,000.00 |",
        "GBP 21,300,000.00",
        "21,300,000.00",
    ):
        assert altered(bad, source) == {"21,300,000.00"}, bad
    assert not altered("21,300,000.00", ["USD 21,300,000.00", "a total of 21,300,000.00"])


async def test_partial_coverage_survives_a_writer_that_drops_it(hub, models):
    models.plan(
        step("s1", "payments", "Status of payment P-915?"), step("s2", "liquidity", "Our EUR cash position?")
    ).will("writer", "Payments: P-915 completed. Liquidity: EUR 7,900,000.00.")
    reply = await hub.say("both")
    assert "covers UK and HK only" in reply.text


async def test_disagreement_reaches_the_writer_and_the_user(hub, models):
    models.plan(
        step("s1", "payments", "Why is payment P-902 on hold?"),
        step("s2", "compliance", "Screening of Acme HK?"),
    ).will("writer", merged)
    reply = await hub.say("why is P-902 held, and is screening done?")
    assert "open compliance screening review" in reply.text and "screening is clear" in reply.text
