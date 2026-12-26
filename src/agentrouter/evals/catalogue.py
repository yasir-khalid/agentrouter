"""Extra agents for evals: distractors, and hand-written ones in evals/agents."""

from pathlib import Path

import yaml

from agentrouter.demo.base import Done, build_app
from agentrouter.evals.schema import Case
from agentrouter.testing import Harness

FIRST_PORT = 8200


def distractors(folder: Path, count: int) -> list[dict]:
    """The first `count` lines of distractors.txt: name | use when | example."""
    rows = []
    for line in (folder / "distractors.txt").read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, use_when, example = (part.strip() for part in line.split("|"))
            rows.append(
                {
                    "id": name.lower().replace(" ", "-"),
                    "name": name,
                    "version": "1.0.0",
                    "owner": "eval",
                    "use_when": use_when,
                    "examples": [example],
                }
            )
    return rows[:count]


def apply_catalogue(hub: Harness, case: Case, folder: Path, without: list[str] = ()) -> None:
    """Shape the harness's own copy of the registry for this case."""
    for agent_id in {*case.agents.remove, *without}:
        (hub.registry_dir / f"{agent_id}.yaml").unlink(missing_ok=True)
    extra = [yaml.safe_load((folder / f"{name}.yaml").read_text("utf-8")) for name in case.agents.add]
    for n, body in enumerate([*extra, *distractors(folder, case.agents.distractors)]):
        url = f"http://127.0.0.1:{FIRST_PORT + n}"
        text = f"{body['name']} has no records about that."
        hub.apps[url] = build_app(
            body["id"], body["name"], body["use_when"], url, lambda _, text=text: Done(text), hub.faults
        )
        (hub.registry_dir / f"{body['id']}.yaml").write_text(yaml.safe_dump({**body, "url": url}))
    if case.timeout_s:
        for path in hub.registry_dir.glob("*.yaml"):
            hub.edit_agent(path.stem, timeout_s=case.timeout_s)
