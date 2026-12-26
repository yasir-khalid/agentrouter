"""Large catalogues: split the question first, then shortlist agents per part.

Matching the whole question at once can find one clear winner and hide the second agent,
so every part gets its own shortlist. Embeddings only; there is no keyword search.
"""

import logging
import re

import numpy as np

from agentrouter import prompts
from agentrouter.config import Settings
from agentrouter.llm import ModelError, Models
from agentrouter.models import Parts
from agentrouter.registry import Manifest

log = logging.getLogger(__name__)


class Shortlister:
    def __init__(self, models: Models, settings: Settings):
        self.models = models
        self.settings = settings
        self._vectors: dict[str, np.ndarray] = {}

    @staticmethod
    def _agent_texts(agent: Manifest) -> list[str]:
        # Each example is its own vector: an average would blur an agent's edges.
        return [f"{agent.name}. {agent.use_when}", *agent.examples]

    async def _embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._vectors]
        if missing:
            for text, vector in zip(missing, await self.models.embed(missing), strict=True):
                array = np.asarray(vector, dtype=float)
                self._vectors[text] = array / (np.linalg.norm(array) or 1.0)
        return np.stack([self._vectors[t] for t in texts])

    async def pick(self, question: str, agents: list[Manifest], keep: set[str]) -> list[Manifest]:
        """Agents worth showing the planner. `keep` are always shown."""
        if len(agents) <= self.settings.shortlist_above:
            return agents
        if not self.models.can_embed:
            log.warning("%d agents but no embedding model; showing the planner all of them", len(agents))
            return agents
        try:
            split = await self.models.structured("planner", prompts.SPLITTER, question, Parts)
            parts = [p for p in split.parts if p.strip()][:10] or [question]
        except ModelError:
            parts = [question]
        try:
            index = [(agent.id, text) for agent in agents for text in self._agent_texts(agent)]
            matrix = await self._embed([text for _, text in index])
            queries = np.stack([np.asarray(v, dtype=float) for v in await self.models.embed(parts)])
        except ModelError as exc:
            log.warning("shortlist unavailable (%s); showing the planner every agent", exc)
            return agents
        chosen = set(keep)
        for query in queries:
            scores = matrix @ (query / (np.linalg.norm(query) or 1.0))
            best: dict[str, float] = {}
            for (agent_id, _), score in zip(index, scores, strict=True):
                best[agent_id] = max(best.get(agent_id, -1.0), float(score))
            chosen |= set(sorted(best, key=lambda a: (-best[a], a))[: self.settings.shortlist_k])
        return [a for a in agents if a.id in chosen]


def named_in(message: str, agents: list[Manifest]) -> set[str]:
    """Agents the user explicitly named, by id or full name."""
    text = f" {re.sub(r'[^a-z0-9]+', ' ', message.casefold())} "
    names = {
        a.id: {a.id.replace("-", " "), re.sub(r"[^a-z0-9]+", " ", a.name.casefold()).strip()} for a in agents
    }
    return {agent_id for agent_id, forms in names.items() if any(f" {form} " in text for form in forms)}
