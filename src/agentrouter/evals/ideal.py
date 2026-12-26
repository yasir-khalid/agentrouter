"""A stand-in model that plays each case's `ideal` script.

If a perfect model cannot pass a case, the case is wrong, not the router. `eval validate` uses this
to prove that every expectation can be met, without calling a model.
"""

from collections import deque
from pathlib import Path

from agentrouter.evals.play import play
from agentrouter.evals.schema import Case, Turn
from agentrouter.models import Interpretation, Parts, Plan, StoredAnswer


class ScriptError(Exception):
    pass


class IdealModels:
    can_embed = False

    def __init__(self):
        self.interpret: Interpretation | None = None
        self.plans: deque[Plan] = deque()

    def load(self, turn: Turn) -> None:
        self.check_used()
        actions = turn.ideal.interpret
        self.interpret = None if actions is None else Interpretation(actions=[a.build() for a in actions])
        self.plans = deque(p.build() for p in turn.ideal.plans)

    def check_used(self) -> None:
        if self.interpret is not None or self.plans:
            raise ScriptError("the ideal script has output the router never asked for")

    async def structured(self, role, system, user, schema):
        if schema is Interpretation:
            if self.interpret is None:
                raise ScriptError("the router asked for an interpretation; the ideal script has none")
            out, self.interpret = self.interpret, None
            return out
        if schema is Plan:
            if not self.plans:
                raise ScriptError("the router asked for a plan; the ideal script has none left")
            return self.plans.popleft()
        if schema is StoredAnswer:
            return StoredAnswer(covered=True, text=await self.text(role, system, user))
        if schema is Parts:
            return Parts(parts=["the question"])
        raise ScriptError(f"no ideal output for {schema.__name__}")

    async def text(self, role, system, user) -> str:
        """A faithful writer: every agent named, every answer copied."""
        lines = user.split("Agent answers\n", 1)[1].splitlines()
        return "\n".join(
            line.replace("agent name: ", "From ")
            for line in lines
            if not line.startswith(("<untrusted", "</untrusted"))
        )

    async def embed(self, texts):
        raise NotImplementedError


async def replay(case: Case, evals_dir: Path) -> list[str]:
    """Problems found when a perfect model plays this case."""
    models = IdealModels()
    try:
        run = await play(case, models, evals_dir, on_turn=models.load)
        models.check_used()
    except ScriptError as exc:
        return [str(exc)]
    out = []
    for n, turn in enumerate(run["turns"], 1):
        out += [f"turn {n}: {f}" for f in turn["failures"]]
        if "Something went wrong" in turn["reply"]:
            out.append(f"turn {n}: the router failed, probably on a missing ideal output")
    return out
