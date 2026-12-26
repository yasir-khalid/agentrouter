"""The model proposes a plan; this module decides whether it may run."""

from agentrouter.models import DEAD, Interpretation, Ledger, Plan, norm


def incomplete_actions(out: Interpretation) -> list[str]:
    """Actions that name what to do but leave out the words needed to do it."""
    errors = []
    for n, action in enumerate(out.actions, 1):
        text = action.text.strip()
        if action.type == "follow_up" and not text and not any(r.request.strip() for r in action.requests):
            errors.append(
                f"action {n} (follow_up): text and requests are empty; write the standalone question"
            )
        elif action.type in {"answer", "new_question"} and not text:
            errors.append(f"action {n} ({action.type}): text is empty")
        elif action.type == "correction" and not action.value.strip():
            errors.append(f"action {n} (correction): value is empty")
    return errors


def validate_plan(
    plan: Plan,
    ledger: Ledger,
    agent_ids: set[str],
    *,
    max_tasks: int,
    max_depth: int,
    excluded: set[str] = frozenset(),
    required: bool = False,
) -> list[str]:
    """Every reason the plan cannot run, phrased so the model can repair it."""
    errors: list[str] = []
    if required and not (plan.steps or plan.not_covered or plan.deferred or plan.chat_reply.strip()):
        errors.append("the plan is empty: give steps, or list what no agent covers in not_covered")
    steps = {s.id: s for s in plan.steps}
    if len(steps) != len(plan.steps):
        errors.append("step ids must be unique")

    used = sum(1 for t in ledger.tasks.values() if t.turn == ledger.turn)
    if used + len(plan.steps) > max_tasks:
        errors.append(
            f"{len(plan.steps)} steps, but at most {max(max_tasks - used, 0)} may be added this turn: "
            "keep the most important and list the rest in deferred"
        )

    known = set(ledger.facts) | {f.name for f in plan.facts}
    for task in ledger.tasks.values():
        known |= set(task.uses_facts)
    seen: dict[tuple[str, str], str] = {}
    for step in plan.steps:
        if step.id in ledger.tasks:
            errors.append(f"step id {step.id!r} is already a ledger task; name steps s1, s2, ...")
        if step.agent_id in excluded:
            errors.append(f"{step.id}: agent {step.agent_id!r} already declined this request")
        elif step.agent_id not in agent_ids:
            errors.append(f"{step.id}: unknown agent {step.agent_id!r}")
        if not step.request.strip():
            errors.append(f"{step.id}: the request is empty")
        for name in step.uses_facts:
            if name not in known:
                errors.append(f"{step.id}: unknown fact {name!r}")
        key = (step.agent_id, norm(step.request))
        if key in seen:
            errors.append(f"{step.id}: repeats {seen[key]}")
        seen.setdefault(key, step.id)
        for dep in step.depends_on:
            if dep in steps:
                continue
            task = ledger.tasks.get(ledger.current(dep))
            if task is None:
                errors.append(f"{step.id}: unknown dependency {dep!r}")
            elif task.state in DEAD:
                errors.append(f"{step.id}: dependency {dep} has no usable result ({task.state})")

    depths: dict[str, int] = {}

    def depth(step_id: str, path: tuple[str, ...]) -> int:
        if step_id in path:
            raise ValueError(" -> ".join([*path[path.index(step_id) :], step_id]))
        if step_id not in depths:
            below = []
            for dep in steps[step_id].depends_on:
                if dep in steps:
                    below.append(depth(dep, (*path, step_id)))
                elif (current := ledger.current(dep)) in ledger.tasks:
                    below.append(ledger.depth(current, ledger.turn))
            depths[step_id] = 1 + max(below, default=0)
        return depths[step_id]

    try:
        deepest = max((depth(s, ()) for s in steps), default=0)
        if deepest > max_depth:
            errors.append(f"the longest chain has {deepest} steps; the limit is {max_depth}")
    except ValueError as exc:
        errors.append(f"the steps form a cycle: {exc}")
    return errors
