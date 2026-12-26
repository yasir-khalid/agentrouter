"""Talking to agents over A2A 1.0.

The agent contract beyond plain A2A is small and optional. An agent may put one JSON data part
next to its text:

    result:   {"data": {...}, "coverage": "...", "assumed": {"fact": "value"}, "needs": ["..."]}
    question: {"question": {"text": "...", "fact": "...", "options": ["..."]}}
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
from a2a.client import A2ACardResolver, Client, ClientConfig, ClientFactory
from a2a.types.a2a_pb2 import (
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    TaskState,
)
from a2a.utils.errors import A2AError, TaskNotFoundError
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value

from agentrouter.models import Question
from agentrouter.registry import Manifest

log = logging.getLogger(__name__)

STATES = {
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input_required",
    TaskState.TASK_STATE_AUTH_REQUIRED: "failed",
}


class DeliveryError(Exception):
    """The agent could not be reached, or broke. Safe to retry with the same message id."""


class TaskGone(DeliveryError):
    """The agent no longer knows the task we tried to resume."""


@dataclass
class Reply:
    state: str
    text: str = ""
    task_id: str | None = None
    context_id: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    coverage: str | None = None
    assumed: dict[str, str] = field(default_factory=dict)
    needs: list[str] = field(default_factory=list)
    question: Question | None = None


def message_id(*parts: object) -> str:
    """Stable per delivery, so an agent can recognise a retry."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "agentrouter/" + "/".join(map(str, parts))))


def data_part(payload: dict) -> Part:
    return Part(data=ParseDict(payload, Value()), media_type="application/json")


def read_parts(parts) -> tuple[str, dict[str, Any]]:
    text = "\n".join(p.text for p in parts if p.HasField("text") and p.text.strip())
    data: dict[str, Any] = {}
    for part in parts:
        if part.HasField("data"):
            value = MessageToDict(part.data)
            if isinstance(value, dict):
                data.update(value)
    return text.strip(), data


def _strings(value: Any, limit: int = 10) -> list[str]:
    return [str(v)[:300] for v in value[:limit]] if isinstance(value, list) else []


def _pairs(value: Any) -> dict[str, str]:
    return {str(k)[:60]: str(v)[:300] for k, v in list(value.items())[:10]} if isinstance(value, dict) else {}


def _question(text: str, data: dict[str, Any]) -> Question:
    raw = data.get("question")
    raw = raw if isinstance(raw, dict) else {}
    fact = raw.get("fact")
    return Question(
        text=str(raw.get("text") or text or "The agent needs more information.")[:600],
        fact=str(fact)[:60] if fact else None,
        options=_strings(raw.get("options")),
    )


class AgentClient:
    def __init__(self, http: httpx.AsyncClient | None = None):
        self._http = http or httpx.AsyncClient(timeout=None)
        self._clients: dict[str, Client] = {}

    async def _client(self, agent: Manifest) -> Client:
        if agent.url not in self._clients:
            card = await A2ACardResolver(self._http, agent.url).get_agent_card()
            # The registry was reviewed; the live card was not. It may not send traffic elsewhere.
            home = urlsplit(agent.url).netloc
            if any(urlsplit(i.url).netloc != home for i in card.supported_interfaces):
                raise DeliveryError("the agent card points to a different host than the registry")
            factory = ClientFactory(ClientConfig(streaming=False, httpx_client=self._http))
            self._clients[agent.url] = factory.create(card)
        return self._clients[agent.url]

    async def send(
        self,
        agent: Manifest,
        text: str,
        payload: dict[str, Any],
        *,
        msg_id: str,
        context_id: str | None = None,
        task_id: str | None = None,
        reference_task_ids: list[str] | None = None,
    ) -> Reply:
        message = Message(
            message_id=msg_id,
            role=Role.ROLE_USER,
            parts=[Part(text=text), data_part(payload)],
            context_id=context_id,
            task_id=task_id,
            reference_task_ids=reference_task_ids or [],
        )
        try:
            async with asyncio.timeout(agent.timeout_s):
                client = await self._client(agent)
                response = None
                async for event in client.send_message(SendMessageRequest(message=message)):
                    response = event
                if response is None:
                    raise DeliveryError("the agent sent no reply")
                if response.HasField("message"):
                    body, data = read_parts(response.message.parts)
                    return self._result("completed", body, data, None, response.message.context_id or None)
                task = response.task
                while task.status.state not in STATES:  # the agent answered early and is still working
                    await asyncio.sleep(0.2)
                    task = await client.get_task(GetTaskRequest(id=task.id))
        except TimeoutError as exc:
            raise DeliveryError(f"no reply within {agent.timeout_s:g} seconds") from exc
        except DeliveryError:
            raise
        except TaskNotFoundError as exc:
            raise TaskGone("the agent no longer has this task") from exc
        except (A2AError, httpx.HTTPError) as exc:
            log.info("agent %s: %s: %s", agent.id, type(exc).__name__, exc)
            raise DeliveryError("the agent could not be reached or returned an error") from exc
        except Exception as exc:  # a malformed reply must not sink the other agents
            log.warning("agent %s: %s: %s", agent.id, type(exc).__name__, exc)
            raise DeliveryError("the agent returned an error") from exc
        return self._from_task(task)

    def _from_task(self, task) -> Reply:
        state = STATES[task.status.state]
        body, data = read_parts([p for artifact in task.artifacts for p in artifact.parts])
        note, note_data = read_parts(task.status.message.parts)
        if state != "completed":
            # A question or a refusal lives in the status message; artifacts may hold a partial result.
            reply = self._result(state, note, {**data, **note_data}, task.id, task.context_id)
            if state == "input_required":
                reply.question = _question(note, note_data)
                reply.text = body
            return reply
        return self._result(state, body or note, {**note_data, **data}, task.id, task.context_id)

    @staticmethod
    def _result(state: str, text: str, data: dict, task_id: str | None, context_id: str | None) -> Reply:
        extra = data.get("data")
        coverage = data.get("coverage")
        return Reply(
            state=state,
            text=text,
            task_id=task_id,
            context_id=context_id,
            data=extra if isinstance(extra, dict) else {},
            coverage=str(coverage)[:300] if coverage else None,
            assumed=_pairs(data.get("assumed")),
            needs=_strings(data.get("needs"), 3),
        )

    async def cancel(self, agent: Manifest, task_id: str) -> bool:
        """Best effort: the ledger is already correct if the agent cannot be told."""
        try:
            async with asyncio.timeout(min(agent.timeout_s, 5)):
                client = await self._client(agent)
                await client.cancel_task(CancelTaskRequest(id=task_id))
            return True
        except Exception as exc:
            log.info("cancel of %s at %s not confirmed: %s", task_id, agent.id, type(exc).__name__)
            return False

    async def close(self) -> None:
        await self._http.aclose()
