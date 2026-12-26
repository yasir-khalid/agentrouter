"""The eval file format."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentrouter.models import Action, OwnerRequest, Plan, StatedFact, Step


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequestCheck(Strict):
    includes: list[str] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)


class Expect(Strict):
    """Checked in code, against the ledger and the calls the agents really received."""

    called: list[str] | None = None  # exactly these agents were called this turn
    not_called: list[str] = Field(default_factory=list)
    calls: dict[str, int] = Field(default_factory=dict)  # tasks run per agent this turn
    max_tasks: int | None = None
    order: list[tuple[str, str]] = Field(default_factory=list)  # first finished before second, and fed it
    parallel: list[tuple[str, str]] = Field(default_factory=list)  # ran at the same time
    resumed: list[str] = Field(default_factory=list)  # paused A2A task continued, same task and context id
    references: list[str] = Field(default_factory=list)  # new task, same context, referenceTaskIds set
    # The owner got a new task that references its earlier one, or nobody was called because the stored
    # results already held the answer. Pair it with `includes`, which proves the answer is right.
    follow_up: str | None = None
    stale: list[str] | None = None  # exactly these agents had a task marked stale this turn
    canceled: list[str] = Field(default_factory=list)
    failed: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    question: bool | None = None  # an agent's question is open after this turn
    question_from: list[str] = Field(default_factory=list)
    question_count: int | None = None
    not_covered: bool | None = None
    facts: list[str] = Field(default_factory=list)  # values that must be agreed facts
    includes: list[str] = Field(default_factory=list)
    includes_any: list[list[str]] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)
    requests: dict[str, RequestCheck] = Field(default_factory=dict)  # text the agent received this turn


class Fault(Strict):
    mode: str
    times: int | None = None
    seconds: float = 0.3


class Before(Strict):
    """What happens to the system just before the user's message."""

    disable: list[str] = Field(default_factory=list)
    enable: list[str] = Field(default_factory=list)
    faults: dict[str, Fault | None] = Field(default_factory=dict)  # null clears
    expire_questions: bool = False
    restart: bool = False
    crash_before: str | None = None  # die as this agent is about to be called, restart, resend


class IdealAction(Strict):
    """One action, written short. Exactly one of the first seven is set."""

    answer: str | None = None
    follow_up: list[str] | str | None = None
    correct: str | None = None
    new: str | None = None
    cancel: str | None = None
    unclear: str | None = None
    chat: str | None = None
    text: str = ""
    requests: dict[str, str] = Field(default_factory=dict)
    stored: bool = False
    old: str = ""
    to: str = ""
    choices: list[str] = Field(default_factory=list)

    def build(self) -> Action:
        if self.answer is not None:
            return Action(type="answer", task_ids=[self.answer], text=self.text)
        if self.follow_up is not None:
            ids = [self.follow_up] if isinstance(self.follow_up, str) else self.follow_up
            owners = [OwnerRequest(task_id=k, request=v) for k, v in self.requests.items()]
            return Action(
                type="follow_up", task_ids=ids, text=self.text, requests=owners, from_stored=self.stored
            )
        if self.correct is not None:
            return Action(type="correction", fact=self.correct, old_value=self.old, value=self.to)
        if self.new is not None:
            return Action(type="new_question", text=self.new)
        if self.cancel is not None:
            return Action(type="cancel", task_ids=[self.cancel])
        if self.unclear is not None:
            return Action(type="unclear", text=self.unclear, choices=self.choices)
        return Action(type="chat", text=self.chat or "")


class IdealPlan(Strict):
    """Steps are [agent, request, [depends on], [facts used]]; the last two are optional."""

    steps: list[list] = Field(default_factory=list)
    facts: dict[str, str] = Field(default_factory=dict)
    not_covered: list[str] = Field(default_factory=list)
    deferred: list[str] = Field(default_factory=list)
    chat: str = ""

    def build(self) -> Plan:
        steps = [
            Step(
                id=f"s{n}",
                agent_id=row[0],
                request=row[1],
                depends_on=row[2] if len(row) > 2 else [],
                uses_facts=row[3] if len(row) > 3 else [],
            )
            for n, row in enumerate(self.steps, 1)
        ]
        return Plan(
            steps=steps,
            facts=[StatedFact(name=k, value=v) for k, v in self.facts.items()],
            not_covered=self.not_covered,
            deferred=self.deferred,
            chat_reply=self.chat,
        )


class Ideal(Strict):
    """What a perfect model would output on this turn. Used only to prove the case can pass."""

    interpret: list[IdealAction] | None = None
    plans: list[IdealPlan] = Field(default_factory=list)


class Turn(Strict):
    user: str = Field(min_length=1)
    before: Before = Field(default_factory=Before)
    expect: Expect
    judge: list[Literal["faithfulness", "completeness", "standalone"]] = Field(default_factory=list)
    ideal: Ideal


class Catalogue(Strict):
    remove: list[str] = Field(default_factory=list)
    add: list[str] = Field(default_factory=list)  # files in evals/agents
    distractors: int = Field(default=0, ge=0, le=100)


class Case(Strict):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    guards: str = Field(min_length=10)  # the failure this case guards against
    source: str = Field(min_length=3)
    covers: list[str] = Field(min_length=1)  # ids in evals/requirements.yaml
    mast: list[str] = Field(default_factory=list)  # failure modes of arXiv 2503.13657
    tags: list[str] = Field(default_factory=list)
    agents: Catalogue = Field(default_factory=Catalogue)
    faults: dict[str, Fault] = Field(default_factory=dict)
    timeout_s: float | None = None  # shorter agent timeout, for timeout cases
    turns: list[Turn] = Field(min_length=1)


class Requirement(Strict):
    id: str
    text: str
    min: int = 1


class FailureMode(Strict):
    name: str
    here: str  # what it looks like in this router


class Requirements(Strict):
    groups: dict[str, list[Requirement]]
    mast: dict[str, FailureMode]


def load_requirements(path: Path) -> Requirements:
    return Requirements.model_validate(yaml.safe_load(path.read_text("utf-8")))


def load_cases(directory: Path) -> tuple[list[tuple[str, Case]], list[str]]:
    """All cases with the file they came from, and every problem found while reading."""
    cases, errors = [], []
    for path in sorted(directory.glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text("utf-8")) or {}
        except yaml.YAMLError as exc:
            errors.append(f"{path.name}: not readable YAML: {exc}")
            continue
        for n, item in enumerate(raw.get("cases", [])):
            label = item.get("id", f"case {n + 1}") if isinstance(item, dict) else f"case {n + 1}"
            try:
                cases.append((path.stem, Case.model_validate(item)))
            except ValidationError as exc:
                errors += [
                    f"{path.name}: {label}: {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
                ]
    if not cases and not errors:
        errors.append(f"no cases in {directory}")
    return cases, errors
