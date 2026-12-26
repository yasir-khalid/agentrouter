"""Run the demo agents: five real servers on their own ports, or in memory for tests and evals."""

import asyncio

import httpx
import uvicorn

from agentrouter.demo.agents import AGENTS
from agentrouter.demo.base import FaultBoard, build_app


def url_of(agent_id: str) -> str:
    return f"http://localhost:{AGENTS[agent_id][1]}"


def app_for(agent_id: str, faults: FaultBoard):
    name, _, description, handler = AGENTS[agent_id]
    return build_app(agent_id, name, description, url_of(agent_id), handler, faults)


def in_memory_client(apps: dict[str, object]) -> httpx.AsyncClient:
    """An HTTP client that reaches these apps by base URL without opening a socket."""
    mounts = {url: httpx.ASGITransport(app=app, raise_app_exceptions=False) for url, app in apps.items()}
    return httpx.AsyncClient(mounts=mounts, timeout=None, trust_env=False)


async def serve(host: str = "127.0.0.1", log_level: str = "warning") -> None:
    faults = FaultBoard()
    servers = [
        uvicorn.Server(uvicorn.Config(app_for(a, faults), host=host, port=AGENTS[a][1], log_level=log_level))
        for a in AGENTS
    ]
    await asyncio.gather(*(s.serve() for s in servers))
