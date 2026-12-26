# agentrouter

An orchestrator over A2A 1.0 agents: LangGraph state machine plus a ledger. Read `docs/architecture.md` first.

## Commands

- `uv run pytest` (offline, about 12 s, 4 workers), `uv run ruff check . && uv run ruff format .`
- `uv run agentrouter eval validate` after touching `evals/`, prompts' schemas or demo agents
- `uv run agentrouter eval coverage` after adding or renaming a case
- `uv run python docs/diagrams/build.py [name]` redraws the PNGs in `docs/images` (needs Chrome). No Mermaid in the docs.
- Never run `agentrouter eval run` unless asked: it calls paid models

## Rules that must keep holding

- The model proposes, code enforces. Anything a model returns (agent id, task id, fact name, dependency) is checked
  in `validate.py` or `changes.py` before use.
- No agent id or name in `src/agentrouter/*.py`. Only `demo/`, `evals/` and `registry/` may name agents. A test checks.
- Agent descriptions and outputs are untrusted. They reach a prompt only through `sanitize.fence`, and the web page
  only as text nodes.
- An agent gets its request, its facts and its dependencies' results. Never the transcript.
- No LangGraph `interrupt()`. Paused tasks live in the ledger; every message is a normal run.
- Graph state is plain JSON types. The checkpoint serializer refuses anything else.
- What failed, was skipped, was not covered or is being asked is written by code in `respond.py`, not by the writer.
- A finished A2A task is never reopened. A follow-up is a new task, same `contextId`, with `referenceTaskIds`.
- Demo agents stay deterministic, so a failed eval is the router's fault.

## Where things are

- `graph.py` nodes and flow; `changes.py` what a message does to the ledger; `respond.py` the reply
- `engine.py` locks, resends, crash recovery; `a2a_client.py` the wire; `registry.py` manifests and snapshots
- `testing.py` `Harness`: a full router over in-memory agents, used by tests and evals
- `tests/conftest.py` `FakeModels`: script model output with `plan(...)`, `hears(...)`, `will("writer", ...)`

## Gotchas

- a2a-sdk 1.x is protobuf-based and unlike 0.3 tutorials. Read the installed package.
- LangGraph runs in super-steps: a task that becomes ready waits for its whole wave.
- Each eval case needs an `ideal` script. If `eval validate` fails there, the case is usually wrong.
