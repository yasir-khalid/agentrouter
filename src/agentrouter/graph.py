"""The state machine: interpret, plan, run, settle, respond.

One user message is one graph run on the conversation's thread. The model proposes; the code in
`changes`, `validate` and `settle` decides. Clarifications do not use `interrupt()`: a paused task
is a row in the ledger, and every message starts a normal run.
"""

import asyncio
import logging
import operator
import re
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from agentrouter import prompts
from agentrouter.a2a_client import AgentClient, DeliveryError, Reply, TaskGone, message_id
from agentrouter.changes import Changes, Scratch
from agentrouter.config import Settings
from agentrouter.llm import ModelError, Models
from agentrouter.models import (
    DEAD,
    Entry,
    Fact,
    Interpretation,
    Ledger,
    Plan,
    StoredAnswer,
    Task,
    TaskState,
    TurnResult,
    norm,
)
from agentrouter.policy import AccessPolicy
from agentrouter.registry import Manifest, Registry
from agentrouter.respond import altered, compose, sections
from agentrouter.sanitize import fence, shorten
from agentrouter.shortlist import Shortlister, named_in
from agentrouter.validate import incomplete_actions, loose_drafts, validate_plan

log = logging.getLogger(__name__)
KEEP_ANSWERS = 100


def merge_tasks(left: dict, right: dict) -> dict:
    return {**left, **right}


class State(TypedDict, total=False):
    # Input of a run
    message: str
    client_message_id: str
    # Ledger, as plain JSON types so checkpoints never need custom classes
    conversation_id: str
    user_id: str
    registry_version: str
    turn: int
    facts: dict[str, Any]
    tasks: Annotated[dict[str, Any], merge_tasks]
    transcript: list[dict]
    # Per turn, and bookkeeping
    scratch: dict[str, Any]
    events: Annotated[list[dict], operator.add]
    answers: dict[str, Any]


def ledger_of(state: State) -> Ledger:
    return Ledger.model_validate({k: state[k] for k in Ledger.model_fields if k in state})


def saved(ledger: Ledger, scratch: Scratch, events: list[dict] | None = None) -> dict:
    out = ledger.model_dump(mode="json", exclude={"conversation_id", "user_id", "registry_version"})
    out["scratch"] = scratch.model_dump(mode="json")
    if events:
        out["events"] = events
    return out


class RouterGraph:
    def __init__(
        self,
        models: Models,
        registry: Registry,
        client: AgentClient,
        settings: Settings,
        policy: AccessPolicy | None = None,
    ):
        self.models = models
        self.registry = registry
        self.client = client
        self.settings = settings
        self.policy = policy or AccessPolicy()
        self.shortlister = Shortlister(models, settings)
        #: Called before each delivery. Tests and evals use it to simulate a crash.
        self.before_send: Callable[[Task], Any] | None = None

    def build(self, checkpointer):
        graph = StateGraph(State)
        graph.add_node("begin", self.begin)
        graph.add_node("interpret", self.interpret)
        graph.add_node("apply", self.apply)
        graph.add_node("plan", self.plan)
        graph.add_node("run_task", self.run_task)
        graph.add_node("settle", self.settle)
        graph.add_node("respond", self.respond)
        graph.add_edge(START, "begin")
        graph.add_edge("run_task", "settle")
        graph.add_edge("respond", END)
        return graph.compile(checkpointer=checkpointer)

    # --- shared helpers --------------------------------------------------------------

    def names(self, ledger: Ledger) -> dict[str, str]:
        return {a.id: a.name for a in self.registry.snapshot(ledger.registry_version).agents}

    def agents(self, ledger: Ledger) -> list[Manifest]:
        return self.policy.allowed(ledger.user_id, self.registry.usable(ledger.registry_version))

    def event(self, turn: int, kind: str, **data) -> dict:
        row = {"turn": turn, "type": kind, "at": time.time(), **data}
        get_stream_writer()(row)
        return row

    async def _cancel_remote(self, ledger: Ledger, tasks: list[Task]) -> None:
        snapshot = self.registry.snapshot(ledger.registry_version)
        calls = [
            self.client.cancel(agent, t.a2a_task_id)
            for t in tasks
            if t.a2a_task_id and (agent := snapshot.get(t.agent_id))
        ]
        await asyncio.gather(*calls)

    def _next(self, ledger: Ledger, scratch: Scratch, events: list[dict]) -> Command:
        """Skip what can no longer run, start what is ready, or answer."""
        names = self.names(ledger)
        changed = True
        while changed:
            changed = False
            for task in ledger.ordered():
                if task.state != TaskState.pending or task.pending_answer is not None:
                    continue
                dead = next((ledger.tasks[d] for d in task.depends_on if ledger.tasks[d].state in DEAD), None)
                if dead:
                    who = names.get(dead.agent_id, dead.agent_id)
                    task.state = TaskState.skipped
                    task.error = f"it needed {who}'s answer first"
                    if task.id not in scratch.touched:
                        scratch.touched.append(task.id)
                    events.append(
                        self.event(ledger.turn, "task_skipped", task_id=task.id, agent_id=task.agent_id)
                    )
                    changed = True
        sends = []
        for task in ledger.ready():
            if task.id not in scratch.touched:
                scratch.touched.append(task.id)
            self._address(ledger, task)
            sends.append(
                Send(
                    "run_task",
                    {
                        "conversation_id": ledger.conversation_id,
                        "user_id": ledger.user_id,
                        "registry_version": ledger.registry_version,
                        "turn": ledger.turn,
                        "task": task.model_dump(mode="json"),
                        # Only the results this task depends on. Never the transcript.
                        "results": [
                            {
                                "from": names.get(d.agent_id, d.agent_id),
                                "text": d.result or "",
                                "data": d.data,
                            }
                            for d in (ledger.tasks[i] for i in task.depends_on)
                        ],
                    },
                )
            )
        return Command(update=saved(ledger, scratch, events), goto=sends or "respond")

    @staticmethod
    def _address(ledger: Ledger, task: Task) -> None:
        """Continue the agent's own context when the task builds on one of its results."""
        if task.a2a_task_id:
            return
        own = [i for i in [task.follow_up_to, *task.depends_on] if i and i in ledger.tasks]
        parents = [p for p in (ledger.tasks[i] for i in own) if p.agent_id == task.agent_id and p.context_id]
        if not parents:
            return
        task.context_id = parents[0].context_id
        refs = [p.a2a_task_id for p in parents if p.a2a_task_id and p.context_id == task.context_id]
        task.reference_task_ids = list(dict.fromkeys([*refs, *task.reference_task_ids]))

    # --- nodes -----------------------------------------------------------------------

    async def begin(self, state: State) -> Command[Literal["interpret", "plan"]]:
        ledger = ledger_of(state)
        first = not ledger.transcript
        ledger.turn += 1
        scratch = Scratch(message=state["message"], client_message_id=state.get("client_message_id", ""))
        events = [self.event(ledger.turn, "turn_started", text=shorten(scratch.message, 200))]
        changes = Changes(ledger, scratch, self.names(ledger), self.settings.max_tasks)
        changes.expire(self.settings.question_ttl_s)
        await self._cancel_remote(ledger, changes.to_cancel)
        if first:
            scratch.asks, scratch.plan_mode = [scratch.message], "new"
        update = saved(ledger, scratch, events)
        return Command(update=update, goto="plan" if first else "interpret")

    async def interpret(self, state: State) -> Command[Literal["apply", "respond"]]:
        ledger, scratch = ledger_of(state), Scratch.model_validate(state["scratch"])
        owners = {t.agent_id for t in ledger.tasks.values()}
        agents = [a for a in self.agents(ledger) if a.id in owners]
        user = prompts.interpreter_user(ledger, self.names(ledger), agents, scratch.message)
        try:
            out = await self.models.structured("interpreter", prompts.INTERPRETER, user, Interpretation)
            if errors := incomplete_actions(out):
                listed = "\n".join(f"- {e}" for e in errors)
                again = f"{user}\n\nYour actions\n{out.model_dump_json(exclude_defaults=True)}\n\nFix these problems\n{listed}"
                out = await self.models.structured("interpreter", prompts.INTERPRETER, again, Interpretation)
        except ModelError as exc:
            log.warning("interpreter: %s", exc)
            scratch.notes.append(
                "I could not process that message just now. Nothing was changed; please try again."
            )
            return Command(update=saved(ledger, scratch), goto="respond")
        scratch.actions = out.actions[:8]
        kinds = [a.type for a in scratch.actions]
        detail = [a.model_dump(mode="json", exclude_defaults=True) for a in scratch.actions]
        return Command(
            update=saved(
                ledger, scratch, [self.event(ledger.turn, "interpreted", actions=kinds, detail=detail)]
            ),
            goto="apply",
        )

    async def apply(self, state: State) -> Command[Literal["plan", "run_task", "respond"]]:
        ledger, scratch = ledger_of(state), Scratch.model_validate(state["scratch"])
        changes = Changes(ledger, scratch, self.names(ledger), self.settings.max_tasks)
        by_type: dict[str, list] = {}
        for action in scratch.actions:
            by_type.setdefault(action.type, []).append(action)
        # A fixed order: settle what is known first, then ask for more.
        for action in by_type.get("correction", []):
            changes.correct(action)
        for action in by_type.get("cancel", []):
            changes.cancel(action)
        answers = by_type.get("answer", [])
        explicit = {i for a in answers for i in a.task_ids}
        for action in answers:
            changes.answer(action, explicit)
        for action in by_type.get("follow_up", []):
            if action.from_stored and await self._from_stored(ledger, scratch, action):
                continue
            changes.follow_up(action)
        for action in by_type.get("unclear", []):
            changes.ask(action.text or "Could you say which one you mean?", action.choices)
        scratch.replies += [a.text for a in by_type.get("chat", []) if a.text.strip()]
        scratch.asks = [a.text.strip() or scratch.message for a in by_type.get("new_question", [])]
        if not scratch.actions:
            changes.ask("I did not understand that. Could you put it another way?")
        await self._cancel_remote(ledger, changes.to_cancel)
        events = [
            self.event(
                ledger.turn, "task_stale", task_id=t.id, agent_id=t.agent_id, replaced_by=t.replaced_by
            )
            for t in ledger.ordered()
            if t.state == TaskState.stale and state["tasks"][t.id]["state"] != "stale"
        ]
        if scratch.asks:
            scratch.plan_mode = "new"
            return Command(update=saved(ledger, scratch, events), goto="plan")
        return self._next(ledger, scratch, events)

    async def _from_stored(self, ledger: Ledger, scratch: Scratch, action) -> bool:
        """Answer from stored results if they really cover the question."""
        names = self.names(ledger)
        ids = dict.fromkeys(ledger.current(i) for i in action.task_ids)
        tasks = [ledger.tasks[i] for i in ids if i in ledger.tasks]
        if not tasks or any(t.state != TaskState.completed for t in tasks):
            return False
        pieces = [(names.get(t.agent_id, t.agent_id), t.result or "") for t in tasks]
        question = action.text or scratch.message
        try:
            out = await self.models.structured(
                "writer", prompts.STORED, prompts.results_user(question, pieces), StoredAnswer
            )
        except ModelError:
            return False
        if not out.covered or not out.text.strip():
            return False
        checked = [question, *(text for piece in pieces for text in piece)]
        scratch.stored.append(out.text.strip() if not altered(out.text, checked) else sections(pieces))
        return True

    async def plan(self, state: State) -> Command[Literal["plan", "run_task", "respond"]]:
        ledger, scratch = ledger_of(state), Scratch.model_validate(state["scratch"])
        mode, scratch.plan_mode = scratch.plan_mode, ""
        events: list[dict] = []
        if mode == "rejected":
            for task in [t for t in ledger.ordered() if self._declined(ledger, scratch, t)]:
                scratch.replanned.append(task.id)
                ask = (
                    f"User message\n{scratch.message}\n\n"
                    f"One agent ({task.agent_id}) declined this request:\n{task.request}\n"
                    f"{fence(task.error or 'no reason given', 'reason')}\n\n"
                    "Plan only this request again, with a different agent. If none covers it, list it in not_covered."
                )
                made = await self._make_plan(
                    ledger, scratch, ask, events, topic=task.request, excluded={task.agent_id}
                )
                if made:
                    scratch.replanned += made
                    task.replaced_by = made[-1]
                    changes = Changes(ledger, scratch, {}, 0)
                    changes._repoint(task.id, made)
        elif mode == "need":
            scratch.need_replan_done = True
            asking = [t for t in ledger.ordered() if self._needs_more(ledger, scratch, t)]
            wanted = "\n".join(n for t in asking for n in t.needs)
            needs = "\n".join(fence("\n".join(t.needs), f"{t.id} says it also needs") for t in asking)
            ask = (
                f"User message\n{scratch.message}\n\n{needs}\n\n"
                "The steps for this message have run; their results are in the ledger. Add a step only if the user's "
                "question cannot be answered without it. Otherwise return no steps."
            )
            for made in await self._make_plan(ledger, scratch, ask, events, topic=wanted, optional=True):
                if not ledger.tasks[made].depends_on:  # it exists because of that result, so pass it on
                    ledger.tasks[made].depends_on = [t.id for t in asking]
        else:
            asks = "\n".join(f"- {a}" for a in scratch.asks)
            ask = f"User message\n{scratch.message}\n\nPlan this\n{asks}"
            if scratch.touched:
                running = "\n".join(
                    f"- {i}: {ledger.tasks[i].request}" for i in dict.fromkeys(scratch.touched)
                )
                ask += f"\n\nThe rest of the message is already being handled. Do not plan these again\n{running}"
            await self._make_plan(ledger, scratch, ask, events, topic="\n".join(scratch.asks))
        if mode == "rejected" and not ledger.ready() and self._wants_need_plan(ledger, scratch):
            scratch.plan_mode = "need"
            return Command(update=saved(ledger, scratch, events), goto="plan")
        return self._next(ledger, scratch, events)

    async def _make_plan(
        self,
        ledger: Ledger,
        scratch: Scratch,
        ask: str,
        events: list[dict],
        *,
        topic: str,
        excluded: set[str] = frozenset(),
        optional: bool = False,
    ) -> list[str]:
        """Ask for a plan, check it, allow one repair, and add its tasks to the ledger.

        `topic` is what the new steps are about. In a large catalogue it decides which agents are shown.
        """
        limits = {"max_tasks": self.settings.max_tasks, "max_depth": self.settings.max_depth}
        agents = [a for a in self.agents(ledger) if a.id not in excluded]
        recent = {t.agent_id for t in ledger.ordered()[-5:]}
        agents = await self.shortlister.pick(topic, agents, named_in(scratch.message, agents) | recent)
        system = prompts.PLANNER.format(**limits)
        user = prompts.planner_user(ledger, agents, self.names(ledger), ask)
        check = {
            "agent_ids": {a.id for a in agents},
            "excluded": excluded,
            "required": not optional,
            **limits,
        }
        try:
            plan = await self.models.structured("planner", system, user, Plan)
            if plan.is_empty and not optional:  # no reply rather than a bad one: ask again, then judge
                plan = await self.models.structured("planner", system, user, Plan)
            errors = validate_plan(plan, ledger, **check)
            if errors:
                events.append(self.event(ledger.turn, "plan_rejected", errors=errors))
                listed = "\n".join(f"- {e}" for e in errors)
                repair = f"{user}\n\nYour plan\n{plan.model_dump_json()}\n\nIt cannot run. Fix these problems:\n{listed}"
                plan = await self.models.structured("planner", system, repair, Plan)
                errors = validate_plan(plan, ledger, **check)
            elif doubts := loose_drafts(plan, ledger):
                plan = await self._reconsider(plan, doubts, ledger, system, user, check, events)
        except ModelError as exc:
            log.warning("planner: %s", exc)
            if not optional:
                scratch.notes.append(
                    "I could not plan that request just now. No agent was asked; please try again."
                )
            return []
        if errors:
            events.append(self.event(ledger.turn, "plan_rejected", errors=errors))
            if not optional:
                scratch.notes.append(
                    "I could not turn that into a workable plan, so no agent was asked for it. "
                    "Try asking for fewer things at once."
                )
            return []
        return self._accept(ledger, scratch, plan, events, optional)

    async def _reconsider(
        self,
        plan: Plan,
        doubts: list[str],
        ledger: Ledger,
        system: str,
        user: str,
        check: dict,
        events: list[dict],
    ) -> Plan:
        """The plan can run, but looks odd. Ask once; keep the original unless the new one can run too."""
        listed = "\n".join(f"- {d}" for d in doubts)
        ask = f"{user}\n\nYour plan\n{plan.model_dump_json()}\n\nCheck this, then return the whole plan again\n{listed}"
        try:
            revised = await self.models.structured("planner", system, ask, Plan)
        except ModelError:
            return plan
        usable = revised.steps and not validate_plan(revised, ledger, **check)
        events.append(self.event(ledger.turn, "plan_reconsidered", doubts=doubts, changed=revised != plan))
        return revised if usable else plan

    def _accept(
        self, ledger: Ledger, scratch: Scratch, plan: Plan, events: list[dict], optional: bool
    ) -> list[str]:
        stated: dict[str, set[str]] = {}
        for fact in plan.facts:
            name = re.sub(r"\W+", "_", fact.name.strip().lower()).strip("_")
            if name and fact.value.strip():
                stated.setdefault(name, set()).add(fact.value.strip())
        # "Acme UK, Globex DE and Initech": one name, several values. None of them is *the* agreed one,
        # and passing the last on would narrow every request to it. The requests spell them out.
        several = {name for name, found in stated.items() if len({norm(v) for v in found}) > 1}
        for name in stated.keys() - several:
            ledger.facts[name] = Fact(value=stated[name].pop(), turn=ledger.turn)
        values = {n: v for t in ledger.ordered() for n, v in t.uses_facts.items()}
        values |= {n: f.value for n, f in ledger.facts.items()}
        ids: dict[str, str] = {}
        made: list[Task] = []
        for step in plan.steps:
            task = Task(
                id=ledger.next_id(),
                turn=ledger.turn,
                agent_id=step.agent_id,
                request=step.request.strip(),
                uses_facts={n: values[n] for n in step.uses_facts if n in values and n not in several},
            )
            ledger.tasks[task.id] = task
            ids[step.id] = task.id
            made.append(task)
        for task, step in zip(made, plan.steps, strict=True):
            task.depends_on = list(dict.fromkeys(ids.get(d) or ledger.current(d) for d in step.depends_on))
        scratch.touched += [t.id for t in made]
        scratch.not_covered += [p for p in plan.not_covered if p.strip()]
        scratch.deferred += [p for p in plan.deferred if p.strip()]
        if not made and not optional:
            if plan.chat_reply.strip() and not plan.not_covered and not plan.deferred:
                scratch.replies.append(plan.chat_reply.strip())
            elif not plan.not_covered and not plan.deferred:
                scratch.not_covered.append(shorten("; ".join(scratch.asks) or scratch.message, 200))
        if made:
            tasks = [
                {"task_id": t.id, "agent_id": t.agent_id, "depends_on": t.depends_on, "request": t.request}
                for t in made
            ]
            events.append(self.event(ledger.turn, "planned", tasks=tasks))
        return [t.id for t in made]

    async def run_task(self, state: dict) -> dict:
        """One delivery to one agent. Its write is saved on its own, so siblings are never repeated."""
        task = Task.model_validate(state["task"])
        where = {"task_id": task.id, "agent_id": task.agent_id}
        events = [self.event(state["turn"], "task_started", resumed=task.pending_answer is not None, **where)]
        task.started_at = time.time()
        ledger = Ledger(
            conversation_id=state["conversation_id"],
            user_id=state["user_id"],
            registry_version=state["registry_version"],
        )
        # Checked again on every start, resume and follow-up, so the kill switch acts at once.
        agent = next((a for a in self.agents(ledger) if a.id == task.agent_id), None)
        if self.before_send:
            self.before_send(task)
        if agent is None:
            task.state, task.error = TaskState.failed, "the agent is not available right now"
            task.pending_answer = task.question = None
        else:
            await self._deliver(agent, task, state)
        task.finished_at = time.time()
        events.append(self.event(state["turn"], "task_finished", state=task.state.value, **where))
        return {"tasks": {task.id: task.model_dump(mode="json")}, "events": events}

    async def _deliver(self, agent: Manifest, task: Task, state: dict) -> None:
        resume = task.pending_answer is not None and task.a2a_task_id is not None
        fact = task.question.fact if task.question else None
        reply, error = None, "the agent returned an error"
        tries = 2 if agent.read_only else 1
        for attempt in range(tries):
            if attempt:
                await asyncio.sleep(self.settings.retry_backoff_s * 2 ** (attempt - 1))
            task.attempts += 1
            text, payload = self._message(task, state["results"], resume, fact)
            try:
                reply = await self.client.send(
                    agent,
                    text,
                    payload,
                    msg_id=message_id(state["conversation_id"], task.id, task.deliveries),
                    context_id=task.context_id,
                    task_id=task.a2a_task_id if resume else None,
                    reference_task_ids=None if resume else task.reference_task_ids,
                )
                break
            except TaskGone:
                # The agent forgot the paused task. Start over with everything we know.
                if not resume:
                    break
                resume, task.a2a_task_id, task.context_id = False, None, None
                task.deliveries += 1
                try:
                    text, payload = self._message(task, state["results"], False, fact)
                    reply = await self.client.send(
                        agent,
                        text,
                        payload,
                        msg_id=message_id(state["conversation_id"], task.id, task.deliveries),
                    )
                except DeliveryError as exc:
                    error = str(exc)
                break
            except DeliveryError as exc:
                error = str(exc)
        task.deliveries += 1
        task.pending_answer = None
        task.question = task.asked_at = None
        if reply is None:
            task.state, task.error = TaskState.failed, error
            return
        self._record(task, reply)

    @staticmethod
    def _message(task: Task, results: list[dict], resume: bool, fact: str | None) -> tuple[str, dict]:
        """Readable text for any agent, plus the same content as data for those that parse it."""
        if resume:
            answer = task.pending_answer or ""
            return answer, {"answer": answer, "facts": {fact: answer} if fact in task.uses_facts else {}}
        text = task.request
        if task.uses_facts:
            text += "\n\nKnown facts:\n" + "\n".join(
                f"- {k}: {v}" for k, v in sorted(task.uses_facts.items())
            )
        if results:
            text += "\n\nResults this request builds on:\n" + "\n".join(
                f"[{r['from']}] {r['text']}" for r in results
            )
        if task.pending_answer and not (fact and fact in task.uses_facts):
            text += f"\n\nAdditional information: {task.pending_answer}"
        return text, {"request": task.request, "facts": dict(task.uses_facts), "results": results}

    def _record(self, task: Task, reply: Reply) -> None:
        task.a2a_task_id = reply.task_id or task.a2a_task_id
        task.context_id = reply.context_id or task.context_id
        limit = self.settings.max_result_chars
        text = reply.text.strip()
        if len(text) > limit:
            text = text[:limit].rstrip() + f"\n\n(Answer cut at {limit} characters.)"
        task.error = None
        if reply.state == "input_required":
            task.state, task.question, task.result = TaskState.input_required, reply.question, text or None
        elif reply.state == "completed" and not text:
            task.state, task.error = TaskState.failed, "it returned an empty answer"
        elif reply.state == "completed":
            task.state, task.result, task.data = TaskState.completed, text, reply.data
            task.coverage, task.needs = reply.coverage, reply.needs
            task.uses_facts = {**reply.assumed, **task.uses_facts}
        else:
            task.state = TaskState(reply.state)
            task.error = shorten(text or "no reason given", 300).rstrip(".")

    def _declined(self, ledger: Ledger, scratch: Scratch, task: Task) -> bool:
        return (
            task.state == TaskState.rejected
            and task.id in scratch.touched
            and task.replaced_by is None
            and task.id not in scratch.replanned
        )

    def _needs_more(self, ledger: Ledger, scratch: Scratch, task: Task) -> bool:
        return (
            task.state == TaskState.completed
            and task.is_live
            and bool(task.needs)
            and task.id in scratch.touched
        )

    def _wants_need_plan(self, ledger: Ledger, scratch: Scratch) -> bool:
        """One replan per turn for something an agent says is also needed."""
        return not scratch.need_replan_done and any(
            self._needs_more(ledger, scratch, t) for t in ledger.tasks.values()
        )

    async def settle(self, state: State) -> Command[Literal["plan", "run_task", "respond"]]:
        """Look at what came back and decide, in code, what happens next."""
        ledger, scratch = ledger_of(state), Scratch.model_validate(state["scratch"])
        events: list[dict] = []
        gave_up: list[Task] = []
        for task in ledger.open_tasks():
            if task.asked_at is not None:
                continue  # asked in an earlier turn and still waiting
            self._withdraw(ledger, task)
            if (known := self._known_answer(ledger, task)) is not None:
                task.auto_answered.append(task.question.fact)
                task.uses_facts[task.question.fact] = known
                task.pending_answer, task.state = known, TaskState.pending
                events.append(self.event(ledger.turn, "answered_from_facts", task_id=task.id, value=known))
            elif task.rounds >= self.settings.max_rounds:
                gave_up.append(task.model_copy(deep=True))
                task.state = TaskState.failed
                task.error = f"it still needs to know: {task.question.text.rstrip('.')}"
            else:
                task.rounds += 1
                task.asked_at, task.asked_turn = time.time(), ledger.turn
                events.append(
                    self.event(
                        ledger.turn,
                        "question",
                        task_id=task.id,
                        agent_id=task.agent_id,
                        text=task.question.text,
                        options=task.question.options,
                    )
                )
        await self._cancel_remote(ledger, gave_up)
        if any(self._declined(ledger, scratch, t) for t in ledger.tasks.values()):
            scratch.plan_mode = "rejected"
        elif self._wants_need_plan(ledger, scratch):
            scratch.plan_mode = "need"
        if scratch.plan_mode:
            return Command(update=saved(ledger, scratch, events), goto="plan")
        return self._next(ledger, scratch, events)

    @staticmethod
    def _withdraw(ledger: Ledger, task: Task) -> None:
        """Asking again for the same fact means the last answer was no good, so it is not agreed."""
        name = task.question.fact
        agreed = ledger.facts.get(name) if name else None
        if agreed and agreed.source == f"answer to {task.id}":
            del ledger.facts[name]
            task.uses_facts.pop(name, None)

    @staticmethod
    def _known_answer(ledger: Ledger, task: Task) -> str | None:
        """An agreed fact that answers the question exactly. Tried once per fact."""
        q = task.question
        if not q.fact or q.fact in task.auto_answered:
            return None
        agreed = ledger.facts.get(q.fact)
        value = task.uses_facts.get(q.fact) or (agreed.value if agreed else None)
        if value is None:
            return None
        if q.options:
            return next((o for o in q.options if norm(o) == norm(value)), None)
        # Without options we cannot tell what the question is about, so only trust this turn's facts.
        return value if agreed and agreed.turn == ledger.turn else None

    async def respond(self, state: State) -> dict:
        ledger, scratch = ledger_of(state), Scratch.model_validate(state["scratch"])
        text, asked = await compose(ledger, scratch, self.names(ledger), self.models)
        result = TurnResult(
            conversation_id=ledger.conversation_id,
            turn=ledger.turn,
            text=text,
            questions=asked,
            task_ids=list(dict.fromkeys(scratch.touched)),
        )
        return self.finish(state, ledger, scratch, result)

    def finish(
        self, state: State, ledger: Ledger, scratch: Scratch, result: TurnResult, *, emit: bool = True
    ) -> dict:
        ledger.transcript.append(Entry(turn=ledger.turn, role="user", text=scratch.message))
        ledger.transcript.append(Entry(turn=ledger.turn, role="assistant", text=result.text))
        answers = dict(state.get("answers") or {})
        if scratch.client_message_id:
            answers[scratch.client_message_id] = result.model_dump(mode="json")
            answers = dict(list(answers.items())[-KEEP_ANSWERS:])
        events = [self.event(ledger.turn, "answer", text=result.text)] if emit else []
        return {
            **saved(ledger, scratch, events),
            "answers": answers,
        }
