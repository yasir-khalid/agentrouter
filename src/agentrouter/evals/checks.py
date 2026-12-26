"""Structural checks. Everything here is code; no model is asked."""

from dataclasses import dataclass, field

from agentrouter.evals.schema import Expect
from agentrouter.models import Ledger, Task, TaskState, TurnResult, norm


@dataclass
class Observed:
    """What really happened in one turn."""

    before: Ledger | None
    after: Ledger
    result: TurnResult
    events: list[dict]
    received: dict[str, list[str]] = field(default_factory=dict)  # agent -> message texts

    def ran(self) -> list[Task]:
        ids = dict.fromkeys(e["task_id"] for e in self.events if e["type"] == "task_started")
        return [self.after.tasks[i] for i in ids]

    def changed_to(self, state: TaskState) -> list[str]:
        out = []
        for task in self.after.ordered():
            old = self.before.tasks.get(task.id) if self.before else None
            if task.state == state and (old is None or old.state != state):
                out.append(task.agent_id)
        return out


def _reaches(ledger: Ledger, task: Task, target: str) -> bool:
    return any(d == target or _reaches(ledger, ledger.tasks[d], target) for d in task.depends_on)


def check(want: Expect, seen: Observed) -> list[str]:
    """Every expectation that was not met."""
    bad: list[str] = []
    ran = seen.ran()
    agents = [t.agent_id for t in ran]
    if want.called is not None and set(agents) != set(want.called):
        bad.append(
            f"called {sorted(set(agents)) or 'nobody'}, expected {sorted(set(want.called)) or 'nobody'}"
        )
    bad += [f"called {a}, which was not expected" for a in want.not_called if a in agents]
    for agent, count in want.calls.items():
        if agents.count(agent) != count:
            bad.append(f"{agent} ran {agents.count(agent)} tasks, expected {count}")
    new = [t for t in seen.after.ordered() if not seen.before or t.id not in seen.before.tasks]
    if want.max_tasks is not None and len(new) > want.max_tasks:
        bad.append(f"{len(new)} tasks were created, at most {want.max_tasks} expected")

    def of(agent: str) -> list[Task]:
        return [t for t in ran if t.agent_id == agent]

    for first, second in want.order:
        pairs = [(a, b) for a in seen.after.ordered() if a.agent_id == first for b in of(second)]
        if not any(_reaches(seen.after, b, a.id) and a.finished_at <= b.started_at for a, b in pairs):
            bad.append(f"{second} did not run after {first} with its result")
    for left, right in want.parallel:
        pairs = [(a, b) for a in of(left) for b in of(right)]
        if not any(a.started_at < b.finished_at and b.started_at < a.finished_at for a, b in pairs):
            bad.append(f"{left} and {right} did not run in parallel")
    for agent in want.resumed:
        old = [
            t
            for t in (seen.before.tasks.values() if seen.before else [])
            if t.agent_id == agent and t.is_open
        ]
        same = [t for t in old if t in _same(old, seen.after) and t.id in {r.id for r in ran}]
        if not same:
            bad.append(f"the paused {agent} task was not resumed with the same A2A ids")
    from_stored = want.follow_up is not None and not ran
    if want.follow_up and ran and set(agents) != {want.follow_up}:
        bad.append(
            f"called {sorted(set(agents))}, expected {want.follow_up} or an answer from stored results"
        )
    for agent in [*want.references, *([want.follow_up] if want.follow_up and ran else [])]:
        earlier = {t.a2a_task_id: t.context_id for t in (seen.before.tasks.values() if seen.before else [])}
        good = [
            t
            for t in of(agent)
            if t.reference_task_ids and all(earlier.get(r) == t.context_id for r in t.reference_task_ids)
        ]
        if not good:
            bad.append(f"{agent} got no new task that references its earlier one in the same context")

    stale = seen.changed_to(TaskState.stale)
    if want.stale is not None and sorted(set(stale)) != sorted(set(want.stale)):
        bad.append(f"stale: {sorted(set(stale)) or 'none'}, expected {sorted(set(want.stale)) or 'none'}")
    for state in ("canceled", "failed", "skipped"):
        got = seen.changed_to(TaskState(state))
        bad += [f"no {a} task was {state}" for a in getattr(want, state) if a not in got]

    waiting = seen.after.open_tasks()
    if want.question is not None and bool(waiting) != want.question:
        bad.append(
            "no question was open"
            if want.question
            else f"a question was left open: {waiting[0].question.text}"
        )
    bad += [
        f"{a} is not waiting for an answer"
        for a in want.question_from
        if a not in {t.agent_id for t in waiting}
    ]
    if want.question_count is not None and len(seen.result.questions) != want.question_count:
        bad.append(f"{len(seen.result.questions)} questions were shown, expected {want.question_count}")

    text = seen.result.text
    if want.not_covered is not None and ("Not covered by any available agent" in text) != want.not_covered:
        bad.append(
            "the reply did not say what is not covered"
            if want.not_covered
            else "the reply says something is not covered"
        )
    values = {norm(f.value) for f in seen.after.facts.values()}
    bad += [f"{v!r} is not an agreed fact" for v in want.facts if norm(v) not in values]
    bad += _text("the reply", text, want.includes, want.excludes)
    for options in want.includes_any:
        if not any(norm(o) in norm(text) for o in options):
            bad.append(f"the reply has none of {options}")
    for agent, rule in want.requests.items():
        if from_stored:
            continue
        sent = "\n".join(seen.received.get(agent, []))
        bad += _text(f"what {agent} received", sent, rule.includes, rule.excludes)
    return bad


def _same(old: list[Task], after: Ledger) -> list[Task]:
    return [
        t
        for t in old
        if (now := after.tasks[t.id]).a2a_task_id == t.a2a_task_id and now.context_id == t.context_id
    ]


def _text(where: str, text: str, includes: list[str], excludes: list[str]) -> list[str]:
    flat = norm(text)
    return [f"{where} lacks {s!r}" for s in includes if norm(s) not in flat] + [
        f"{where} contains {s!r}" for s in excludes if norm(s) in flat
    ]
