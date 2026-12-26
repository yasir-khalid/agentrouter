"""A complete router over in-memory A2A agents. Shared by the offline tests and the eval runner."""

import shutil
from contextlib import AsyncExitStack
from pathlib import Path

import yaml

from agentrouter.config import Settings
from agentrouter.demo.agents import AGENTS
from agentrouter.demo.base import FaultBoard
from agentrouter.demo.server import app_for, in_memory_client, url_of
from agentrouter.engine import Orchestrator, open_orchestrator
from agentrouter.llm import Models
from agentrouter.models import Ledger, Task, TurnResult


class SimulatedCrash(BaseException):
    """Stands in for the process being killed. Not an Exception, so nothing handles it."""


class Harness:
    """Real demo agents and a real database file; only the model may be fake."""

    def __init__(self, root: Path, models: Models, *, registry: Path = Path("registry"), **settings):
        self.root = Path(root)
        self.models = models
        self.registry_dir = self.root / "registry"
        shutil.copytree(registry, self.registry_dir, dirs_exist_ok=True)
        defaults = {
            "database_url": f"sqlite:///{self.root / 'state.db'}",
            "registry_dir": self.registry_dir,
            "snapshot_dir": self.root / "snapshots",
            "retry_backoff_s": 0.01,
        }
        self.settings = Settings(_env_file=None, **{**defaults, **settings})
        self.faults = FaultBoard()
        self.apps = {url_of(a): app_for(a, self.faults) for a in AGENTS}
        self._every_app: set = set()
        self.router: Orchestrator | None = None
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> "Harness":
        self._stack = AsyncExitStack()
        self._every_app |= set(self.apps.values())
        self.http = await self._stack.enter_async_context(in_memory_client(self.apps))
        self.router = await self._stack.enter_async_context(
            open_orchestrator(self.settings, models=self.models, http=self.http)
        )
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()
        for app in self._every_app:
            await app.aclose()

    async def restart(self) -> None:
        """Throw the router away and start a new one from what is on disk. The agents keep running."""
        await self._stack.aclose()
        await self.__aenter__()

    def restart_agent(self, agent_id: str) -> None:
        """The agent process restarts and forgets every task."""
        self.apps[url_of(agent_id)] = app_for(agent_id, self.faults)

    def edit_agent(self, agent_id: str, **changes) -> None:
        path = self.registry_dir / f"{agent_id}.yaml"
        body = yaml.safe_load(path.read_text()) if path.exists() else {"id": agent_id}
        path.write_text(yaml.safe_dump({**body, **changes}))

    def crash_before(self, agent_id: str) -> None:
        """Kill the process the next time this agent is about to be called."""

        def hook(task: Task) -> None:
            if task.agent_id == agent_id:
                self.router.router.before_send = None
                raise SimulatedCrash(agent_id)

        self.router.router.before_send = hook

    async def say(self, text: str, conversation: str = "c1", **kwargs) -> TurnResult:
        return await self.router.send(conversation, text, **kwargs)

    async def ledger(self, conversation: str = "c1") -> Ledger:
        return (await self.router.ledger(conversation))[0]

    async def events(self, conversation: str = "c1") -> list[dict]:
        return (await self.router.ledger(conversation))[1]

    def calls(self, agent_id: str) -> list[dict]:
        return self.faults.calls[agent_id]
