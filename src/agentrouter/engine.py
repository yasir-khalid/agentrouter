"""The front door to the graph: one writer per conversation, resends, and crash recovery."""

import asyncio
import fcntl
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

import httpx
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agentrouter.a2a_client import AgentClient
from agentrouter.changes import Scratch
from agentrouter.config import Settings
from agentrouter.graph import RouterGraph, ledger_of
from agentrouter.llm import LangChainModels, Models
from agentrouter.models import Ledger, TaskState, TurnResult
from agentrouter.policy import AccessPolicy
from agentrouter.registry import Registry

log = logging.getLogger(__name__)
OnEvent = Callable[[dict], None]


@asynccontextmanager
async def open_checkpointer(url: str):
    # The state holds plain JSON types only, so nothing else may be deserialized.
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    if url.startswith("sqlite:///"):
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        path = Path(url.removeprefix("sqlite:///"))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Conversation locks live in this process, so only one process may own the file.
        with open(f"{path}.lock", "w") as lock:  # noqa: ASYNC230
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"{path} is in use by another agentrouter process") from exc
            async with aiosqlite.connect(path) as conn:
                saver = AsyncSqliteSaver(conn, serde=serde)
                await saver.setup()
                yield saver
    elif url.startswith(("postgresql://", "postgres://")):
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        except ImportError as exc:
            raise RuntimeError("Postgres needs: uv sync --extra postgres") from exc
        async with AsyncPostgresSaver.from_conn_string(url, serde=serde) as saver:
            await saver.setup()
            yield saver
    else:
        raise ValueError(f"unsupported database url: {url.split(':', 1)[0]}")


class Orchestrator:
    def __init__(self, router: RouterGraph, checkpointer):
        self.router = router
        self.registry = router.registry
        self.graph = router.build(checkpointer)
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def _config(self, conversation_id: str) -> dict:
        return {"configurable": {"thread_id": conversation_id}, "recursion_limit": 60}

    async def ledger(self, conversation_id: str) -> tuple[Ledger, list[dict]] | None:
        state = (await self.graph.aget_state(self._config(conversation_id))).values
        return (ledger_of(state), state.get("events", [])) if state else None

    async def send(
        self,
        conversation_id: str,
        message: str,
        *,
        client_message_id: str | None = None,
        user_id: str = "anonymous",
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        """Handle one user message. Messages of one conversation are handled one at a time."""
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            config = self._config(conversation_id)
            recovered = await self._finish_interrupted(config, on_event)
            state = (await self.graph.aget_state(config)).values
            if client_message_id and (stored := state.get("answers", {}).get(client_message_id)):
                return TurnResult.model_validate(stored)
            result = await self._run(
                {
                    "conversation_id": conversation_id,
                    "user_id": state.get("user_id", user_id),
                    # New conversations take the latest snapshot; existing ones stay pinned.
                    "registry_version": state.get("registry_version") or self.registry.current.version,
                    "message": message,
                    "client_message_id": client_message_id or str(uuid.uuid4()),
                },
                config,
                on_event,
            )
            result.recovered = [r.text for r in recovered]
            return result

    async def _finish_interrupted(self, config: dict, on_event: OnEvent | None) -> list[TurnResult]:
        """If a crash stopped the last turn, finish it before starting another."""
        snapshot = await self.graph.aget_state(config)
        if not snapshot.next:
            return []
        log.info("finishing an interrupted turn at %s", snapshot.next)
        return [await self._run(None, config, on_event)]

    async def _run(self, value: dict | None, config: dict, on_event: OnEvent | None) -> TurnResult:
        try:
            # "sync": the state is on disk before each step starts, so a restart resumes.
            async for event in self.graph.astream(value, config, stream_mode="custom", durability="sync"):
                if on_event:
                    on_event(event)
        except Exception:
            # A bug, not a crash. Close the turn, or it would block the conversation for good.
            log.exception("turn failed")
            return await self._abandon(config)
        state = (await self.graph.aget_state(config)).values
        return TurnResult.model_validate(state["answers"][state["client_message_id"]])

    async def _abandon(self, config: dict) -> TurnResult:
        state = (await self.graph.aget_state(config)).values
        ledger = ledger_of(state)
        scratch = Scratch.model_validate(state.get("scratch") or {})
        if scratch.client_message_id != state["client_message_id"]:  # failed before the turn opened
            scratch = Scratch(message=state["message"], client_message_id=state["client_message_id"])
            ledger.turn += 1
        for task in ledger.tasks.values():
            if task.state == TaskState.pending and task.id in scratch.touched:
                task.state, task.error = TaskState.failed, "the turn stopped because of an internal error"
        result = TurnResult(
            conversation_id=ledger.conversation_id,
            turn=ledger.turn,
            text="Something went wrong on my side and I could not finish that. Please try again.",
        )
        update = self.router.finish(state, ledger, scratch, result, emit=False)
        await self.graph.aupdate_state(config, update, as_node="respond")
        return result


@asynccontextmanager
async def open_orchestrator(
    settings: Settings,
    *,
    models: Models | None = None,
    http: httpx.AsyncClient | None = None,
    registry: Registry | None = None,
    policy: AccessPolicy | None = None,
) -> AsyncIterator[Orchestrator]:
    registry = registry or Registry(settings.registry_dir, settings.snapshot_dir)
    client = AgentClient(http)
    try:
        async with open_checkpointer(settings.database_url) as saver:
            router = RouterGraph(models or LangChainModels(settings), registry, client, settings, policy)
            yield Orchestrator(router, saver)
    finally:
        if http is None:
            await client.close()
