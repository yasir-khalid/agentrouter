"""The LangChain layer against a stand-in OpenAI-compatible server. No key, no network."""

import asyncio
import json
import socket

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from agentrouter.config import Settings
from agentrouter.llm import LangChainModels, ModelError
from agentrouter.models import Plan


@pytest.fixture
async def endpoint():
    seen = []

    async def chat(request):
        body = await request.json()
        seen.append(body)
        message = {"role": "assistant", "content": "merged"}
        if body.get("tools"):
            args = {"steps": [{"id": "s1", "agent_id": "a", "request": "x"}]}
            if body["model"] == "broken":
                args = {"steps": "nonsense"}
            call = {"name": body["tools"][0]["function"]["name"], "arguments": json.dumps(args)}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "type": "function", "function": call}],
            }
        return JSONResponse(
            {
                "id": "1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
        )

    async def embed(request):
        body = await request.json()
        seen.append(body)
        rows = [
            {"object": "embedding", "index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(body["input"])
        ]
        return JSONResponse(
            {
                "object": "list",
                "data": rows,
                "model": body["model"],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        )

    app = Starlette(
        routes=[
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/embeddings", embed, methods=["POST"]),
        ]
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    task = asyncio.create_task(server.serve([sock]))
    while not server.started:  # noqa: ASYNC110 - uvicorn offers only a flag
        await asyncio.sleep(0.01)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/v1", seen
    server.should_exit = True
    await task


def settings(url, **extra):
    return Settings(_env_file=None, base_url=url, api_key="none", **{"model": "openai:main", **extra})


async def test_structured_text_roles_and_usage(endpoint):
    url, seen = endpoint
    models = LangChainModels(settings(url, writer_model="openai:small"))
    plan = await models.structured("planner", "system", "user", Plan)
    assert plan.steps[0].agent_id == "a"
    assert await models.text("writer", "system", "user") == "merged"
    assert [b["model"] for b in seen] == ["main", "small"]
    assert models.usage["planner"]["input_tokens"] == 7 and models.usage["writer"]["output_tokens"] == 3


async def test_output_that_does_not_fit_is_a_model_error(endpoint):
    models = LangChainModels(settings(endpoint[0], model="openai:broken"))
    with pytest.raises(ModelError):
        await models.structured("planner", "system", "user", Plan)


async def test_unreachable_model_is_a_model_error():
    models = LangChainModels(settings("http://127.0.0.1:9/v1", model_timeout_s=1))
    with pytest.raises(ModelError):
        await models.text("writer", "s", "u")


async def test_embeddings(endpoint):
    models = LangChainModels(settings(endpoint[0], embedding_model="openai:e"))
    assert models.can_embed and await models.embed(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert endpoint[1][0]["input"] == ["a", "b"]  # text, not token ids


def test_no_model_configured_is_explained(monkeypatch):
    monkeypatch.delenv("AGENTROUTER_MODEL", raising=False)
    with pytest.raises(ModelError, match="AGENTROUTER_MODEL"):
        LangChainModels(Settings(_env_file=None))
