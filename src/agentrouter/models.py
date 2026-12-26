"""The ledger, and the shapes the models are allowed to propose."""

import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskState(StrEnum):
    pending = "pending"
    input_required = "input_required"
    completed = "completed"
    failed = "failed"
    rejected = "rejected"
    canceled = "canceled"
    skipped = "skipped"
    stale = "stale"


#: A dependent of a task in one of these states can never run.
DEAD = {TaskState.failed, TaskState.rejected, TaskState.canceled, TaskState.skipped, TaskState.stale}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


#: Words that carry no meaning in a short answer such as "the UK one, please".
_FILLER = set(
    "the a an one it its it's is i i'd we mean meant want please entity for option go with yes".split()
)


class Question(BaseModel):
    text: str
    fact: str | None = None
    options: list[str] = Field(default_factory=list)

    def key(self) -> tuple:
        """Two questions with the same key are asked once."""
        if self.fact and self.options:
            return (norm(self.fact), tuple(sorted(norm(o) for o in self.options)))
        return (norm(self.text),)

    def match(self, value: str) -> str | None:
        """The option this value names, if it names exactly one."""
        wanted = norm(value)
        for option in self.options:
            if norm(option) == wanted:
                return option
        # Any word that is neither filler nor part of an option ("not", "France") means no match.
        words = set(re.findall(r"[\w']+", wanted)) - _FILLER
        hits = [o for o in self.options if words and words <= set(re.findall(r"\w+", norm(o)))]
        return hits[0] if len(hits) == 1 else None


class Fact(BaseModel):
    value: str
    turn: int
    source: str = "user"


class Task(BaseModel):
    id: str
    turn: int
    agent_id: str
    request: str
    depends_on: list[str] = Field(default_factory=list)
    uses_facts: dict[str, str] = Field(default_factory=dict)
    follow_up_to: str | None = None
    replaced_by: str | None = None
    state: TaskState = TaskState.pending

    # A2A identity
    context_id: str | None = None
    a2a_task_id: str | None = None
    reference_task_ids: list[str] = Field(default_factory=list)

    # Outcome
    result: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    coverage: str | None = None
    needs: list[str] = Field(default_factory=list)
    error: str | None = None

    # Clarification
    question: Question | None = None
    asked_at: float | None = None
    asked_turn: int | None = None
    rounds: int = 0
    pending_answer: str | None = None
    auto_answered: list[str] = Field(default_factory=list)
    expired: bool = False

    # Delivery
    deliveries: int = 0
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def is_open(self) -> bool:
        return self.state == TaskState.input_required

    @property
    def is_live(self) -> bool:
        return self.state != TaskState.stale and self.replaced_by is None


class Entry(BaseModel):
    turn: int
    role: Literal["user", "assistant"]
    text: str


class Ledger(BaseModel):
    """Everything the orchestrator knows about one conversation."""

    conversation_id: str
    user_id: str = "anonymous"
    registry_version: str = ""
    turn: int = 0
    facts: dict[str, Fact] = Field(default_factory=dict)
    tasks: dict[str, Task] = Field(default_factory=dict)
    transcript: list[Entry] = Field(default_factory=list)

    def next_id(self) -> str:
        return f"T{max((int(t[1:]) for t in self.tasks), default=0) + 1}"

    def ordered(self) -> list[Task]:
        return sorted(self.tasks.values(), key=lambda t: int(t.id[1:]))

    def open_tasks(self) -> list[Task]:
        return [t for t in self.ordered() if t.is_open]

    def current(self, task_id: str) -> str:
        """Follow `replaced_by` to the version of a task that counts now."""
        seen = set()
        while (task := self.tasks.get(task_id)) and task.replaced_by and task_id not in seen:
            seen.add(task_id)
            task_id = task.replaced_by
        return task_id

    def ready(self) -> list[Task]:
        """Code, not the model, decides what may run now."""
        out = []
        for task in self.ordered():
            if task.state != TaskState.pending:
                continue
            deps = [self.tasks[d].state for d in task.depends_on if d in self.tasks]
            if task.pending_answer is not None or all(s == TaskState.completed for s in deps):
                out.append(task)
        return out

    def depth(self, task_id: str, turn: int) -> int:
        """Length of the longest chain ending here, counting only this turn's tasks."""
        task = self.tasks[task_id]
        if task.turn != turn:
            return 0
        return 1 + max((self.depth(d, turn) for d in task.depends_on if d in self.tasks), default=0)

    def downstream(self, roots: set[str]) -> set[str]:
        """Roots plus every live task that was built on one of them."""
        found = set(roots)
        while True:
            more = {
                t.id
                for t in self.tasks.values()
                if t.id not in found and t.is_live and (found & {*t.depends_on, t.follow_up_to or ""})
            }
            if not more:
                return found
            found |= more


# --- What the interpreter may propose -------------------------------------------------


class OwnerRequest(BaseModel):
    task_id: str = Field(description="Ledger task whose agent should receive this request")
    request: str = Field(description="Complete standalone request, with names, ids and dates spelled out")


class Action(BaseModel):
    type: Literal["answer", "follow_up", "correction", "new_question", "cancel", "unclear", "chat"]
    task_ids: list[str] = Field(
        default_factory=list,
        description="answer: the task that asked. follow_up: every result it concerns. cancel: tasks to stop.",
    )
    text: str = Field(
        default="",
        description="answer: the user's answer, as one of the offered options if it matches one. "
        "follow_up and new_question: the question rewritten so it stands alone. "
        "unclear: the question to put to the user. chat: the short reply.",
    )
    requests: list[OwnerRequest] = Field(
        default_factory=list, description="follow_up: one standalone request per owning task"
    )
    from_stored: bool = Field(
        default=False, description="follow_up: true if the stored results already contain the full answer"
    )
    fact: str = Field(default="", description="correction: name of the fact being corrected")
    old_value: str = Field(default="", description="correction: the value the user no longer means")
    value: str = Field(default="", description="correction: the new value")
    choices: list[str] = Field(default_factory=list, description="unclear: the likely meanings")


class Interpretation(BaseModel):
    """Everything the user's message does, in order."""

    actions: list[Action]


# --- What the planner may propose -----------------------------------------------------


class StatedFact(BaseModel):
    name: str
    value: str


class Step(BaseModel):
    id: str = Field(description="s1, s2, ...")
    agent_id: str
    request: str = Field(description="Complete standalone request for this agent")
    depends_on: list[str] = Field(
        default_factory=list, description="Step ids (s1) or ledger task ids (T2) whose result this step needs"
    )
    uses_facts: list[str] = Field(default_factory=list, description="Names of the facts this step relies on")


class Plan(BaseModel):
    steps: list[Step] = Field(default_factory=list)
    facts: list[StatedFact] = Field(default_factory=list, description="Facts the user stated in this message")
    not_covered: list[str] = Field(default_factory=list, description="Parts of the question no agent covers")
    deferred: list[str] = Field(default_factory=list, description="Parts left out because of the task limit")
    chat_reply: str = Field(
        default="", description="Only when the message is small talk and needs no agent: a short reply"
    )

    @property
    def is_empty(self) -> bool:
        return not (self.steps or self.not_covered or self.deferred or self.chat_reply.strip())


class Parts(BaseModel):
    """The independent parts of a question, each standing alone."""

    parts: list[str]


class StoredAnswer(BaseModel):
    covered: bool = Field(description="False if the stored results do not fully answer the question")
    text: str = ""


class TurnResult(BaseModel):
    conversation_id: str
    turn: int
    text: str
    questions: list[dict[str, Any]] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    recovered: list[str] = Field(
        default_factory=list, description="Answers to earlier turns that a crash had interrupted"
    )
