import inspect
from collections import deque

import pytest

from agentrouter.llm import ModelError
from agentrouter.models import Action, Interpretation, OwnerRequest, Plan, StatedFact, Step
from agentrouter.testing import Harness


class FakeModels:
    """Plays back scripted model output, in order, per role. Records every prompt."""

    def __init__(self):
        self.script = {"planner": deque(), "interpreter": deque(), "writer": deque()}
        self.prompts: list[tuple[str, str, str]] = []
        self.vectors = None

    def will(self, role: str, *outputs) -> "FakeModels":
        self.script[role].extend(outputs)
        return self

    def plan(self, *steps: Step, **fields) -> "FakeModels":
        facts = [StatedFact(name=k, value=v) for k, v in fields.pop("facts", {}).items()]
        return self.will("planner", Plan(steps=list(steps), facts=facts, **fields))

    def hears(self, *actions: Action) -> "FakeModels":
        return self.will("interpreter", Interpretation(actions=list(actions)))

    async def _next(self, role, system, user):
        self.prompts.append((role, system, user))
        assert self.script[role], f"unexpected {role} call:\n{user[-600:]}"
        out = self.script[role].popleft()
        if callable(out):
            out = out(user)
            if inspect.isawaitable(out):
                out = await out
        if isinstance(out, BaseException):
            raise out
        return out

    async def structured(self, role, system, user, schema):
        out = await self._next(role, system, user)
        assert isinstance(out, schema), (
            f"{role} was scripted with {type(out).__name__}, not {schema.__name__}"
        )
        return out

    async def text(self, role, system, user):
        return await self._next(role, system, user)

    @property
    def can_embed(self):
        return self.vectors is not None

    async def embed(self, texts):
        return [self.vectors(t) for t in texts]

    def used_up(self) -> bool:
        return not any(self.script.values())


def step(id_, agent, request, depends_on=(), facts=()):
    return Step(id=id_, agent_id=agent, request=request, depends_on=list(depends_on), uses_facts=list(facts))


def act(type_, *task_ids, text="", requests=None, **fields):
    owners = [OwnerRequest(task_id=k, request=v) for k, v in (requests or {}).items()]
    return Action(type=type_, task_ids=list(task_ids), text=text, requests=owners, **fields)


def merged(user: str) -> str:
    """A well-behaved writer: names every agent and copies every answer."""
    body = user.split("Agent answers\n", 1)[1]
    keep = [line for line in body.splitlines() if not line.startswith(("<untrusted", "</untrusted"))]
    return "Merged.\n" + "\n".join(line.replace("agent name: ", "From ") for line in keep)


BROKEN = ModelError("scripted outage")


@pytest.fixture
def models():
    return FakeModels()


@pytest.fixture
async def hub(tmp_path, models):
    async with Harness(tmp_path, models) as harness:
        yield harness
    assert models.used_up(), f"scripted output was never used: {models.script}"
