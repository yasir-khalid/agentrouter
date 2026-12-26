"""HTTP front door."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from agentrouter.config import Settings, load_settings
from agentrouter.engine import Orchestrator, open_orchestrator
from agentrouter.models import TurnResult
from agentrouter.registry import RegistryError

PAGE = FilePath(__file__).parent / "web" / "index.html"
ConversationId = Annotated[str, Path(pattern=r"^[\w.:-]{1,100}$")]


class MessageIn(BaseModel):
    message: str = Field(min_length=1)
    client_message_id: str | None = Field(default=None, max_length=100)
    user_id: str = Field(default="anonymous", max_length=100)


def create_app(settings: Settings | None = None, orchestrator: Orchestrator | None = None) -> FastAPI:
    settings = settings or (orchestrator.router.settings if orchestrator else load_settings())
    running: set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if orchestrator:
            app.state.router = orchestrator
            yield
            return
        async with open_orchestrator(settings) as opened:
            app.state.router = opened
            yield
            if running:  # let turns that have started reach a saved state
                await asyncio.wait(running, timeout=10)

    app = FastAPI(title="agentrouter", lifespan=lifespan)

    def router() -> Orchestrator:
        return app.state.router

    def start(conversation_id: str, body: MessageIn, on_event=None) -> asyncio.Task[TurnResult]:
        """The turn runs on its own, so a client that disconnects does not stop it."""
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "The message is empty")
        if len(text) > settings.max_message_chars:
            raise HTTPException(422, f"Messages are limited to {settings.max_message_chars} characters")
        call = router().send(
            conversation_id,
            text,
            client_message_id=body.client_message_id,
            user_id=body.user_id,
            on_event=on_event,
        )
        task = asyncio.create_task(call)
        running.add(task)
        task.add_done_callback(running.discard)
        return task

    @app.get("/", include_in_schema=False)
    async def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @app.post("/conversations/{conversation_id}/messages")
    async def post_message(conversation_id: ConversationId, body: MessageIn) -> TurnResult:
        return await asyncio.shield(start(conversation_id, body))

    @app.post("/conversations/{conversation_id}/messages/stream")
    async def stream_message(conversation_id: ConversationId, body: MessageIn) -> EventSourceResponse:
        """Server-sent events while the turn runs, then `done` with the full result."""
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        task = start(conversation_id, body, queue.put_nowait)
        task.add_done_callback(lambda _: queue.put_nowait(None))

        async def events() -> AsyncIterator[dict]:
            while (event := await queue.get()) is not None:
                yield {"event": event["type"], "data": json.dumps(event)}
            if task.cancelled() or task.exception():
                yield {"event": "error", "data": json.dumps({"message": "The turn could not be finished."})}
            else:
                yield {"event": "done", "data": task.result().model_dump_json()}

        return EventSourceResponse(events())

    @app.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: ConversationId) -> dict:
        found = await router().ledger(conversation_id)
        if not found:
            raise HTTPException(404, "No such conversation")
        ledger, events = found
        names = {a.id: a.name for a in router().registry.snapshot(ledger.registry_version).agents}
        return {**ledger.model_dump(mode="json"), "agent_names": names, "events": events}

    @app.get("/agents")
    async def get_agents() -> dict:
        registry = router().registry
        off = registry.disabled_ids()
        agents = [
            {**a.model_dump(mode="json"), "status": "disabled" if a.id in off else a.status}
            for a in registry.current.agents
        ]
        return {"version": registry.current.version, "agents": agents}

    @app.post("/registry/reload")
    async def reload_registry() -> dict:
        registry = router().registry
        before = registry.current
        try:
            after = registry.reload()
        except RegistryError as exc:
            raise HTTPException(
                422, {"message": "Nothing was changed", "version": before.version, "errors": exc.errors}
            ) from exc
        old, new = {a.id: a for a in before.agents}, {a.id: a for a in after.agents}
        return {
            "version": after.version,
            "previous": before.version,
            "added": sorted(new.keys() - old.keys()),
            "removed": sorted(old.keys() - new.keys()),
            "changed": sorted(i for i in new.keys() & old.keys() if new[i] != old[i]),
        }

    return app
