"""The one seam left for permissions. Today every user may use every agent."""

from agentrouter.registry import Manifest


class AccessPolicy:
    def allowed(self, user_id: str, agents: list[Manifest]) -> list[Manifest]:
        return agents
