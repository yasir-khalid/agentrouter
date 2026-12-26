"""Model access. The orchestrator only needs structured output, text and embeddings."""

import time
from collections import defaultdict
from typing import Protocol

from pydantic import BaseModel

from agentrouter.config import Settings


class ModelError(Exception):
    """The model could not be reached or did not return what was asked for."""


class Models(Protocol):
    """`role` is one of interpreter, planner, writer, judge."""

    async def structured[T: BaseModel](self, role: str, system: str, user: str, schema: type[T]) -> T: ...

    async def text(self, role: str, system: str, user: str) -> str: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def can_embed(self) -> bool: ...


class LangChainModels:
    def __init__(self, settings: Settings):
        if not settings.model and not all(
            settings.model_for(r) for r in ("interpreter", "planner", "writer")
        ):
            raise ModelError(
                "Set AGENTROUTER_MODEL, for example anthropic:claude-sonnet-5-6. See .env.example."
            )
        self.settings = settings
        self._chat: dict[str, object] = {}
        self._embedder = None
        self.usage: dict[str, dict[str, float]] = defaultdict(
            lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        )

    def _model(self, role: str):
        if role not in self._chat:
            from langchain.chat_models import init_chat_model

            extra: dict = {"timeout": self.settings.model_timeout_s, "max_retries": 2}
            if self.settings.base_url:
                extra["base_url"] = self.settings.base_url
            if self.settings.api_key:
                extra["api_key"] = self.settings.api_key
            try:
                self._chat[role] = init_chat_model(self.settings.model_for(role), **extra)
            except Exception as exc:
                raise ModelError(f"cannot set up the {role} model: {exc}") from exc
        return self._chat[role]

    def _record(self, role: str, message, started: float) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        row = self.usage[role]
        row["calls"] += 1
        row["input_tokens"] += usage.get("input_tokens", 0)
        row["output_tokens"] += usage.get("output_tokens", 0)
        row["seconds"] += time.monotonic() - started

    async def structured[T: BaseModel](self, role: str, system: str, user: str, schema: type[T]) -> T:
        started = time.monotonic()
        try:
            model = self._model(role).with_structured_output(
                schema, method=self.settings.structured_method, include_raw=True
            )
            out = await model.ainvoke([("system", system), ("human", user)])
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"{role} call failed: {exc.__class__.__name__}") from exc
        self._record(role, out.get("raw"), started)
        parsed = out.get("parsed")
        if parsed is None:
            raise ModelError(f"{role} returned output that does not match {schema.__name__}")
        return parsed if isinstance(parsed, schema) else schema.model_validate(parsed)

    async def text(self, role: str, system: str, user: str) -> str:
        started = time.monotonic()
        try:
            message = await self._model(role).ainvoke([("system", system), ("human", user)])
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"{role} call failed: {exc.__class__.__name__}") from exc
        self._record(role, message, started)
        text = message.text if isinstance(message.text, str) else message.text()
        if not text.strip():
            raise ModelError(f"{role} returned no text")
        return text.strip()

    @property
    def can_embed(self) -> bool:
        return bool(self.settings.embedding_model)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self._embedder is None:
            from langchain.embeddings import init_embeddings

            extra: dict = {}
            url = self.settings.embedding_base_url or (
                self.settings.base_url if self.settings.embedding_model.startswith("openai:") else ""
            )
            if url:
                extra["base_url"] = url
            if self.settings.api_key:
                extra["api_key"] = self.settings.api_key
            if self.settings.embedding_model.startswith("openai:"):
                # Send text, not token ids: compatible servers often accept only text, and
                # counting tokens would download a tokenizer.
                extra["check_embedding_ctx_length"] = False
            try:
                self._embedder = init_embeddings(self.settings.embedding_model, **extra)
            except Exception as exc:
                raise ModelError(f"cannot set up the embedding model: {exc}") from exc
        try:
            return await self._embedder.aembed_documents(texts)
        except Exception as exc:
            raise ModelError(f"embedding call failed: {exc.__class__.__name__}") from exc
