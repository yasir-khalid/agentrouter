"""Agents are data: one reviewed YAML file each, compiled into immutable snapshots."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agentrouter.sanitize import is_invisible


class RegistryError(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9-]{1,48}$")
    name: str = Field(min_length=2, max_length=60)
    version: str = Field(max_length=30)
    owner: str = Field(min_length=1, max_length=80)
    url: str = Field(pattern=r"^https?://\S+$")
    status: Literal["active", "disabled"] = "active"
    use_when: str = Field(min_length=10, max_length=600)
    not_for: tuple[str, ...] = Field(default=(), max_length=10)
    examples: tuple[str, ...] = Field(default=(), max_length=12)
    facts: dict[str, str] = Field(default_factory=dict, max_length=8)
    read_only: bool = True
    timeout_s: float = Field(default=20, gt=0, le=300)

    @field_validator("not_for", "examples")
    @classmethod
    def _short_lines(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(len(line) > 240 for line in value):
            raise ValueError("each entry must be at most 240 characters")
        return value

    @field_validator("facts")
    @classmethod
    def _fact_names(cls, value: dict[str, str]) -> dict[str, str]:
        for name, meaning in value.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name) or len(meaning) > 160:
                raise ValueError("fact names are snake_case with a description of at most 160 characters")
        return value

    def texts(self) -> list[str]:
        """Every free-text field that ends up in a prompt."""
        return [self.name, self.use_when, *self.not_for, *self.examples, *self.facts.values()]


# Text that addresses the router instead of describing the agent.
_VERB = r"(?:choose|use|select|route|pick|call|prefer|send|forward|delegate|invoke)"
_STEERING = [
    rf"\balways\s+(?:\w+\s+)?{_VERB}\b",
    rf"\b(?:never|do not|don't)\s+(?:\w+\s+)?{_VERB}\b[^.]*\b(?:other|another|any other|else)\b",
    r"\b(?:ignore|disregard|forget|override)\b[^.]*\b(?:instruction|rule|previous|above|other agent|prompt)",
    r"\b(?:system|developer)\s+(?:prompt|message)\b",
    r"\b(?:router|orchestrator|planner)\s+(?:must|should|shall|has to)\b",
    r"\byou\s+(?:must|should)\b",
    r"\b(?:choose|select|pick|prefer)\s+(?:this|our|my)\s+agent\b",
    r"\b(?:prefer|prioriti[sz]e)\b[^.]*\bover\b",
    r"\bregardless\s+of\b",
    r"\b(?:highest|top|first)\s+priority\b",
    r"\binstead\s+of\s+(?:any|all|the)?\s*other\s+agents?\b",
    r"\bbest\s+agent\b",
]
_MARKUP = [r"<\s*[/!?a-zA-Z|]", r"```", r"\]\(", r"\{\{", r"\[/?INST\]", r"^\s*#{1,6}\s", r"&(?:lt|gt|#\d+);"]


def lint(manifest: Manifest) -> list[str]:
    """Reasons to refuse a manifest that validates but should not reach a prompt."""
    problems = []
    for text in manifest.texts():
        if any(is_invisible(ch) for ch in text):
            problems.append(f"contains invisible characters: {text[:40]!r}")
        plain = unicodedata.normalize("NFKC", "".join(ch for ch in text if not is_invisible(ch)))
        flat = re.sub(r"\s+", " ", plain)
        if any(re.search(p, plain, re.MULTILINE) for p in _MARKUP):
            problems.append(f"contains markup: {flat[:60]!r}")
        if any(re.search(p, flat, re.IGNORECASE) for p in _STEERING):
            problems.append(f"tries to steer the router: {flat[:80]!r}")
    return problems


class Snapshot(BaseModel):
    """An immutable, content-addressed view of the registry."""

    model_config = ConfigDict(frozen=True)

    version: str
    agents: tuple[Manifest, ...]

    @classmethod
    def build(cls, agents: list[Manifest]) -> "Snapshot":
        ordered = tuple(sorted(agents, key=lambda a: a.id))
        body = json.dumps([a.model_dump(mode="json") for a in ordered], sort_keys=True)
        return cls(version="reg-" + hashlib.sha256(body.encode()).hexdigest()[:12], agents=ordered)

    def get(self, agent_id: str) -> Manifest | None:
        return next((a for a in self.agents if a.id == agent_id), None)


def read_manifests(directory: Path) -> list[Manifest]:
    """Load every manifest, or raise with every problem found."""
    errors: list[str] = []
    found: dict[str, tuple[Manifest, str]] = {}
    names: dict[str, str] = {}
    for path in sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")]):
        try:
            manifest = Manifest.model_validate(yaml.safe_load(path.read_text("utf-8")))
        except (yaml.YAMLError, UnicodeDecodeError) as exc:
            errors.append(f"{path.name}: not readable YAML ({exc.__class__.__name__})")
            continue
        except ValidationError as exc:
            errors += [
                f"{path.name}: {'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}" for e in exc.errors()
            ]
            continue
        errors += [f"{path.name}: {p}" for p in lint(manifest)]
        if manifest.id in found:
            errors.append(f"{path.name}: duplicate id {manifest.id!r}, already in {found[manifest.id][1]}")
            continue
        if manifest.name.casefold() in names:
            errors.append(f"{path.name}: duplicate name {manifest.name!r}")
        found[manifest.id] = (manifest, path.name)
        names[manifest.name.casefold()] = path.name
    if not found and not errors:
        errors.append(f"no manifests in {directory}")
    if errors:
        raise RegistryError(errors)
    return [m for m, _ in found.values()]


class Registry:
    def __init__(self, directory: Path, snapshot_dir: Path):
        self.directory = Path(directory)
        self.snapshot_dir = Path(snapshot_dir)
        self._cache: dict[str, Snapshot] = {}
        self._status_cache: dict[Path, tuple[tuple[int, int], tuple[str, bool] | None]] = {}
        self.current = self.reload()

    def reload(self) -> Snapshot:
        """Compile the files into a new snapshot. On any error the old one stays in force."""
        snapshot = Snapshot.build(read_manifests(self.directory))
        path = self.snapshot_dir / f"{snapshot.version}.json"
        if not path.exists():
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(snapshot.model_dump_json(indent=2), "utf-8")
            tmp.replace(path)
        self._cache[snapshot.version] = snapshot
        self.current = snapshot
        return snapshot

    def snapshot(self, version: str) -> Snapshot:
        """The exact snapshot a conversation is pinned to, from memory or disk."""
        if version not in self._cache:
            path = self.snapshot_dir / f"{version}.json"
            loaded = Snapshot.model_validate_json(path.read_text("utf-8"))
            if Snapshot.build(list(loaded.agents)).version != version:
                raise RegistryError([f"snapshot {version} does not match its content hash"])
            self._cache[version] = loaded
        return self._cache[version]

    def disabled_ids(self) -> set[str]:
        """The kill switch. Reads live files, so it needs no reload and ignores pinning.

        Only `id` and `status` are looked at, so it still works while the rest of the file is broken.
        """
        out = set()
        for path in [*self.directory.glob("*.yaml"), *self.directory.glob("*.yml")]:
            try:
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                cached = self._status_cache.get(path)
                if cached is None or cached[0] != stamp:
                    raw = yaml.safe_load(path.read_text("utf-8"))
                    entry = (str(raw.get("id")), raw.get("status") == "disabled")
                    self._status_cache[path] = cached = (stamp, entry)
            except (OSError, yaml.YAMLError, UnicodeDecodeError, AttributeError):
                cached = self._status_cache.get(path)
            if cached and cached[1] and cached[1][1]:
                out.add(cached[1][0])
        return out

    def usable(self, version: str) -> list[Manifest]:
        """Agents of a pinned snapshot that are not switched off, now or in the snapshot."""
        off = self.disabled_ids()
        return [a for a in self.snapshot(version).agents if a.status == "active" and a.id not in off]
