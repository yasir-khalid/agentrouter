"""The four-turn conversation from the brief, with a restart in the middle."""

from conftest import act, merged, step

from agentrouter.models import TaskState


async def test_four_turn_script_with_restart(hub, models):
    models.plan(
        step("s1", "client-briefing", "Give a briefing on Acme.", facts=["client"]),
        step("s2", "payments", "Why is Acme's payment stuck?", facts=["client"]),
        facts={"client": "Acme"},
    )
    one = await hub.say("Brief me on Acme and why is its payment stuck?")
    ledger = await hub.ledger()
    t1, t2 = ledger.tasks["T1"], ledger.tasks["T2"]
    assert (t1.state, t2.state) == (TaskState.completed, TaskState.input_required)
    assert "Priya Shah" in one.text and "Acme UK or Acme HK" in one.text and "Payments asks" in one.text

    await hub.restart()

    models.hears(act("answer", "T2", text="the UK one"))
    two = await hub.say("the UK one")
    ledger = await hub.ledger()
    after = ledger.tasks["T2"]
    assert after.state == TaskState.completed and len(ledger.tasks) == 2
    assert (after.a2a_task_id, after.context_id) == (t2.a2a_task_id, t2.context_id)
    assert ledger.facts["client_entity"].value == "Acme UK"
    assert "P-881" in two.text and "LC-4471" in two.text and "2026-11-18" not in two.text
    assert len(hub.calls("client-briefing")) == 1

    models.hears(
        act(
            "follow_up",
            "T2",
            text="When?",
            requests={"T2": "When was payment P-881 for Acme UK put on hold?"},
        )
    )
    three = await hub.say("when was it put on hold?")
    t3 = (await hub.ledger()).tasks["T3"]
    assert "2026-11-18" in three.text
    assert t3.a2a_task_id != t2.a2a_task_id and t3.context_id == t2.context_id
    assert t3.reference_task_ids == [t2.a2a_task_id]

    models.hears(act("new_question", text="Is LC-4471 valid? Draft a client note for Acme with the answer."))
    models.plan(
        step("s1", "trade-finance", "Is letter of credit LC-4471 behind payment P-881 valid?", ["T3"]),
        step(
            "s2", "client-briefing", "Draft a client note for Acme about LC-4471.", ["s1", "T1"], ["client"]
        ),
    )
    models.will("writer", merged)
    four = await hub.say("is the letter of credit behind it valid, and draft a client note")
    ledger = await hub.ledger()
    t4, t5 = ledger.tasks["T4"], ledger.tasks["T5"]
    assert t5.depends_on == ["T4", "T1"] and t4.finished_at <= t5.started_at
    assert "2027-01-31" in t4.result and "2027-01-31" in t5.result
    assert t5.context_id == t1.context_id and t5.reference_task_ids == [t1.a2a_task_id]
    assert "Trade Finance" in four.text and "Client Briefing" in four.text
