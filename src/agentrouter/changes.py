"""What a user's message does to the ledger. Pure code: no model and no network.

Every task id and fact name proposed by the model is checked here before it is used.
Remote cancellations are collected in `to_cancel` for the caller to send.
"""

import re
import time

from pydantic import BaseModel, Field

from agentrouter.models import Action, Fact, Ledger, Task, TaskState, norm

RERUNNABLE = {TaskState.completed, TaskState.failed, TaskState.input_required, TaskState.pending}


class Scratch(BaseModel):
    """Working notes for the current turn. Reset by the next one."""

    message: str = ""
    client_message_id: str = ""
    actions: list[Action] = Field(default_factory=list)
    asks: list[str] = Field(default_factory=list)
    plan_mode: str = ""  # new | rejected | need
    touched: list[str] = Field(default_factory=list)
    stored: list[str] = Field(default_factory=list)
    replies: list[str] = Field(default_factory=list)
    clarifies: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    not_covered: list[str] = Field(default_factory=list)
    deferred: list[str] = Field(default_factory=list)
    replanned: list[str] = Field(default_factory=list)
    need_replan_done: bool = False


def contains(text: str, part: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(norm(part))}(?!\w)", norm(text)) is not None


def substitute(text: str, old: str, new: str) -> str:
    """Replace whole-word `old` with `new`, leaving existing mentions of `new` alone."""
    if not old:
        return text
    pattern = rf"(?<!\w)(?:(?P<keep>{re.escape(new)})|{re.escape(old)})(?!\w)"
    return re.sub(pattern, lambda m: m.group("keep") or new, text, flags=re.IGNORECASE)


class Changes:
    def __init__(self, ledger: Ledger, scratch: Scratch, names: dict[str, str], max_tasks: int):
        self.ledger = ledger
        self.scratch = scratch
        self.names = names
        self.max_tasks = max_tasks
        self.to_cancel: list[Task] = []

    # --- helpers ---------------------------------------------------------------------

    def budget(self) -> int:
        return self.max_tasks - sum(1 for t in self.ledger.tasks.values() if t.turn == self.ledger.turn)

    def name(self, task: Task) -> str:
        return self.names.get(task.agent_id, task.agent_id)

    def add(self, **fields) -> Task:
        task = Task(id=self.ledger.next_id(), turn=self.ledger.turn, **fields)
        self.ledger.tasks[task.id] = task
        self.scratch.touched.append(task.id)
        return task

    def ask(self, text: str, choices: list[str] = ()) -> None:
        tail = f" ({' / '.join(choices)})" if choices else ""
        self.scratch.clarifies.append(text.strip() + tail)

    def close(self, task: Task, error: str) -> None:
        """Cancel a task that has not finished, here and (via the caller) at the agent."""
        if task.is_open or task.pending_answer is not None:
            self.to_cancel.append(task.model_copy(deep=True))
        task.state = TaskState.canceled
        task.pending_answer = None
        task.error = error

    def _recent_choices(self) -> list[str]:
        done = [t for t in self.ledger.ordered() if t.state == TaskState.completed and t.is_live]
        return [f"{self.name(t)}: {t.request[:80]}" for t in done[-4:]]

    # --- start of turn ---------------------------------------------------------------

    def expire(self, ttl: float) -> None:
        for task in self.ledger.open_tasks():
            if task.asked_at is not None and time.time() - task.asked_at > ttl:
                self.close(task, "the question expired before it was answered")
                task.expired = True
                self.scratch.notes.append(
                    f"{self.name(task)}'s earlier question expired: {task.question.text}"
                )

    # --- actions ---------------------------------------------------------------------

    def answer(self, action: Action, explicit: set[str] = frozenset()) -> None:
        tasks = [self.ledger.tasks[i] for i in action.task_ids if i in self.ledger.tasks]
        targets = [t for t in tasks if t.is_open]
        expired = [t for t in tasks if t.expired and not t.replaced_by]
        waiting = self.ledger.open_tasks()
        if not targets and not expired and len(waiting) == 1:
            targets = waiting
        if not targets and not expired:
            if waiting:
                self.ask("Which question does that answer?", [t.question.text for t in waiting])
            else:
                self.ask("I have no open question that this answers. What would you like to know?")
            return
        if not action.text.strip():
            self.ask("What is your answer to this? " + (targets or expired)[0].question.text)
            return
        for task in targets:
            if task.is_open:  # may already be answered through an identical question
                self.deliver(task, action.text, explicit)
        for task in expired:
            self._revive(task, action.text)

    def deliver(self, task: Task, text: str, explicit: set[str] = frozenset()) -> None:
        question = task.question
        match = question.match(text)
        value = match or text.strip()
        same = [
            t
            for t in self.ledger.open_tasks()
            if t.id != task.id and t.id not in explicit and t.question.key() == question.key()
        ]
        agreed = question.fact if question.fact and (match or not question.options) else None
        for target in [task, *same]:
            target.pending_answer = value
            target.state = TaskState.pending
            if agreed:
                target.uses_facts[agreed] = value
            if target.id not in self.scratch.touched:
                self.scratch.touched.append(target.id)
        if agreed:
            self.ledger.facts[agreed] = Fact(
                value=value, turn=self.ledger.turn, source=f"answer to {task.id}"
            )
            self._contradictions(task, agreed, value)

    def _contradictions(self, asker: Task, fact: str, value: str) -> None:
        """Finished tasks that assumed something else are rerun.

        The old value must be one of the options offered: an answer about one client says
        nothing about a task that was about another.
        """
        options = {norm(o) for o in asker.question.options}
        wrong: dict[str, set[str]] = {}
        for task in self.ledger.tasks.values():
            used = task.uses_facts.get(fact)
            if used is None or norm(used) == norm(value) or not task.is_live:
                continue
            if task.state == TaskState.completed and (
                norm(used) in options or (not options and task.turn == asker.turn)
            ):
                wrong.setdefault(used, set()).add(task.id)
        for old, ids in wrong.items():
            self.rerun(ids, fact, old, value)

    def _revive(self, task: Task, text: str) -> None:
        """The user answered after the question expired: start again with the answer known."""
        if self.budget() <= 0:
            self.scratch.deferred.append(task.request)
            return
        question = task.question
        match = question.match(text)
        facts = dict(task.uses_facts)
        request = task.request
        if question.fact and (match or not question.options):
            facts[question.fact] = match or text.strip()
            self.ledger.facts[question.fact] = Fact(value=facts[question.fact], turn=self.ledger.turn)
        else:
            request += f"\n{question.text} {text.strip()}"
        clone = self.add(
            agent_id=task.agent_id,
            request=request,
            depends_on=[self.ledger.current(d) for d in task.depends_on],
            uses_facts=facts,
            follow_up_to=task.follow_up_to,
        )
        task.replaced_by = clone.id
        self._repoint(task.id, [clone.id])

    def _repoint(self, old_id: str, new_ids: list[str]) -> None:
        for other in self.ledger.tasks.values():
            if other.state == TaskState.pending and old_id in other.depends_on:
                at = other.depends_on.index(old_id)
                merged = [*other.depends_on[:at], *new_ids, *other.depends_on[at + 1 :]]
                other.depends_on = list(dict.fromkeys(merged))

    def correct(self, action: Action) -> None:
        ledger = self.ledger
        new = action.value.strip()
        live = [t for t in ledger.ordered() if t.is_live and t.state in RERUNNABLE]
        known = {n: f.value for n, f in ledger.facts.items()}
        used = {(n, v) for t in live for n, v in t.uses_facts.items()}
        name = action.fact.strip()

        # "I meant Acme HK" while the entity question is open is really an answer.
        for task in ledger.open_tasks():
            q = task.question
            unused = not any(n == q.fact for n, _ in used) and q.fact not in known
            if new and q.fact and unused and (option := q.match(new)):
                self.deliver(task, option)
                return
            if new and q.fact == name and unused and not q.options:
                self.deliver(task, new)  # a second try at an answer the agent did not accept
                return

        if name not in known and name not in {n for n, _ in used}:
            pairs = {(n, v) for n, v in {*known.items(), *used} if norm(v) == norm(action.old_value)}
            found = {n for n, _ in pairs}
            if len(found) != 1:
                self.ask(
                    "What would you like to change?",
                    [f"{n.replace('_', ' ')}: {v}" for n, v in known.items()],
                )
                return
            name = found.pop()
        if not new:
            self.ask(f"What should {name.replace('_', ' ')} be?")
            return

        old = action.old_value.strip()
        if not any(n == name and norm(v) == norm(old) for n, v in used):
            old = known.get(name) or next(v for n, v in used if n == name)
        label = name.replace("_", " ")
        if norm(old) == norm(new):
            self.scratch.notes.append(f"I was already using {new} as the {label}.")
            return
        # A refinement of the old value ("Acme UK" of "Acme") goes with it.
        refined = {n: v for n, v in known.items() if n != name and norm(v) != norm(old) and contains(v, old)}
        ids = {t.id for t in live if norm(t.uses_facts.get(name, "")) == norm(old)}
        for gone in refined:
            del ledger.facts[gone]
        ledger.facts[name] = Fact(value=new, turn=ledger.turn, source="correction")
        if ids:
            self.scratch.notes.append(f"Changed {label} from {old} to {new} and checked again.")
            self.rerun(ids, name, old, new, refined)
        else:
            self.scratch.notes.append(f"Noted: {label} is {new}. No earlier answer used {old}.")

    def rerun(
        self, ids: set[str], fact: str, old: str, new: str, refined: dict[str, str] | None = None
    ) -> None:
        """Replace these tasks and everything built on them, with one fact changed."""
        refined = refined or {}
        ledger = self.ledger
        mapping: dict[str, str] = {}
        dropped = []
        chosen = [t for t in ledger.ordered() if t.id in ledger.downstream(ids) and t.state in RERUNNABLE]
        for task in chosen:
            if task.state in {TaskState.completed, TaskState.failed}:
                task.state = TaskState.stale
            else:
                self.close(task, f"replaced after {fact.replace('_', ' ')} changed to {new}")
            if self.budget() <= 0:
                dropped.append(task)
                continue
            request = task.request
            for value in refined.values():
                request = substitute(request, value, new)
            facts = {k: v for k, v in task.uses_facts.items() if k not in refined}
            if norm(facts.get(fact, "")) == norm(old):
                facts[fact] = new
            depends = [mapping.get(d, d) for d in task.depends_on]
            parent = mapping.get(task.follow_up_to or "", task.follow_up_to)
            if task.follow_up_to in mapping:  # its context comes from the parent's new run
                depends = list(dict.fromkeys([*depends, parent]))
            clone = self.add(
                agent_id=task.agent_id,
                request=substitute(request, old, new),
                depends_on=depends,
                uses_facts=facts,
                follow_up_to=parent,
            )
            task.replaced_by = mapping[task.id] = clone.id
        if dropped:
            listed = "; ".join(f"{self.name(t)}: {t.request[:80]}" for t in dropped)
            self.scratch.notes.append(f"Out of date and not checked again (task limit reached): {listed}")

    def cancel(self, action: Action) -> None:
        live = {
            t.id: t for t in self.ledger.ordered() if t.state in {TaskState.input_required, TaskState.pending}
        }
        targets = [live[i] for i in action.task_ids if i in live]
        waiting = self.ledger.open_tasks()
        if not targets and len(waiting) == 1 and not any(i in self.ledger.tasks for i in action.task_ids):
            targets = waiting
        if not targets:
            if len(waiting) > 1:
                self.ask("Which one should I stop?", [f"{self.name(t)}: {t.question.text}" for t in waiting])
            else:
                self.scratch.notes.append("There is nothing running to cancel.")
            return
        for task in targets:
            self.close(task, "canceled by the user")
            self.scratch.notes.append(f"Stopped: {self.name(task)} ({task.request[:100]}).")

    def follow_up(self, action: Action) -> None:
        """One new task per owning agent. A finished A2A task cannot be reopened."""
        ledger = self.ledger
        wanted: dict[str, str] = {}
        for item in action.requests:
            current = ledger.current(item.task_id)
            if current in ledger.tasks and item.request.strip():
                wanted[current] = item.request.strip()
        for raw in action.task_ids:
            current = ledger.current(raw)
            if current in ledger.tasks:
                wanted.setdefault(current, action.text.strip())
        wanted = {k: v for k, v in wanted.items() if v}
        if not wanted:
            self.ask("Which result do you mean?", self._recent_choices())
            return
        made: dict[tuple[str, str], Task] = {}
        for parent_id, request in wanted.items():
            parent = ledger.tasks[parent_id]
            key = (parent.agent_id, norm(request))
            if key in made:  # same agent, same question: one task that refers to both results
                if parent.a2a_task_id:
                    made[key].reference_task_ids.append(parent.a2a_task_id)
                continue
            if self.budget() <= 0:
                self.scratch.deferred.append(request)
                continue
            made[key] = self.add(
                agent_id=parent.agent_id,
                request=request,
                # A standalone request names what it is about. A fact it does not mention may contradict
                # it ("and the other one?"). If the agent does need it, the ledger still has it.
                uses_facts={k: v for k, v in parent.uses_facts.items() if contains(request, v)},
                follow_up_to=parent_id,
            )
