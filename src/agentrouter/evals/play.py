"""Play one case through a real router and real A2A agents. The model may be live or ideal."""

import tempfile
import time
from pathlib import Path

from agentrouter.evals.catalogue import apply_catalogue
from agentrouter.evals.checks import Observed, check
from agentrouter.evals.schema import Case, Turn
from agentrouter.llm import Models
from agentrouter.testing import Harness, SimulatedCrash

BASE_DELAY = 0.03  # agents take a moment, so that running in parallel can be observed


async def _prepare(hub: Harness, turn: Turn) -> None:
    before = turn.before
    for agent_id in before.disable:
        hub.edit_agent(agent_id, status="disabled")
    for agent_id in before.enable:
        hub.edit_agent(agent_id, status="active")
    for agent_id, fault in before.faults.items():
        if fault is None:
            hub.faults.clear(agent_id)
        else:
            hub.faults.set(agent_id, fault.mode, fault.times, fault.seconds)
    if before.restart:
        await hub.restart()
    hub.router.router.settings.question_ttl_s = 0 if before.expire_questions else 24 * 3600


async def play(
    case: Case, models: Models, evals_dir: Path, *, judge=None, without: list[str] = (), on_turn=None
) -> dict:
    """One run. Returns what happened and every expectation that was missed."""
    turns: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="agentrouter-eval-") as tmp:
        hub = Harness(Path(tmp), models)
        apply_catalogue(hub, case, evals_dir / "agents", without)
        hub.faults.delay = BASE_DELAY
        for agent_id, fault in case.faults.items():
            hub.faults.set(agent_id, fault.mode, fault.times, fault.seconds)
        async with hub:
            ledger = None
            for n, turn in enumerate(case.turns, 1):
                if on_turn:
                    on_turn(turn)
                await _prepare(hub, turn)
                seen_calls = {a: len(c) for a, c in hub.faults.calls.items()}
                started = time.monotonic()
                message = {"client_message_id": f"m{n}"}
                if turn.before.crash_before:
                    hub.crash_before(turn.before.crash_before)
                    try:
                        await hub.say(turn.user, **message)
                        crashed = False
                    except SimulatedCrash:
                        crashed = True
                        await hub.restart()
                result = await hub.say(turn.user, **message)
                seconds = time.monotonic() - started
                after = await hub.ledger()
                events = [e for e in await hub.events() if e["turn"] == after.turn]
                received = {
                    a: [c["text"] for c in calls[seen_calls.get(a, 0) :] if "text" in c]
                    for a, calls in hub.faults.calls.items()
                }
                seen = Observed(ledger, after, result, events, received)
                failures = check(turn.expect, seen)
                if turn.before.crash_before and not crashed:
                    failures.append(
                        f"{turn.before.crash_before} was never called, so the crash did not happen"
                    )
                verdicts = {}
                if judge and turn.judge:
                    verdicts = await judge(turn, seen)
                    failures += [f"judge, {k}: {v['reason']}" for k, v in verdicts.items() if not v["passes"]]
                turns.append(
                    {
                        "user": turn.user,
                        "reply": result.text,
                        "called": [t.agent_id for t in seen.ran()],
                        "requests": [{"agent": t.agent_id, "request": t.request} for t in seen.ran()],
                        "interpreted": [a for e in events if e["type"] == "interpreted" for a in e["detail"]],
                        "plan_errors": [e["errors"] for e in events if e["type"] == "plan_rejected"],
                        "seconds": round(seconds, 3),
                        "failures": failures,
                        "judge": verdicts,
                    }
                )
                ledger = after
    return {"passed": not any(t["failures"] for t in turns), "turns": turns}
