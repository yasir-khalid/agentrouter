# agentrouter

One front door to many agents owned by different teams. You ask in plain words; it plans which agents are
needed, runs them in parallel or in order, passes their questions back to you, and remembers who said what,
so follow-ups and corrections go to the right place.

It is a durable state machine around a **ledger**, not a chat loop. The model proposes, code enforces.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is fetched for you.

```sh
uv sync
cp .env.example .env          # set AGENTROUTER_MODEL and a provider key
uv run agentrouter agents     # terminal 1: five demo A2A agents on 127.0.0.1:8101-8105
uv run agentrouter serve      # terminal 2: API and web page on http://127.0.0.1:8080
```

Then open <http://127.0.0.1:8080>, or run `uv run agentrouter chat`. Try this conversation:

1. Brief me on Acme and why is its payment stuck?
2. the UK one
3. when was it put on hold?
4. is the letter of credit behind it valid, and draft a client note

All data is made up.

## Models

Any model LangChain's `init_chat_model` supports, set in `.env`. Interpreter, planner, writer and judge can each
have their own (`AGENTROUTER_PLANNER_MODEL` and so on). For an OpenAI-compatible server, set
`AGENTROUTER_BASE_URL` and use an `openai:<name>` model id. If it has no tool calling, try
`AGENTROUTER_STRUCTURED_METHOD=json_schema`.

With more than 30 agents, set `AGENTROUTER_EMBEDDING_MODEL`. `openai:text-embedding-3-small` worked well. Without it the planner sees the whole catalogue.

## Add an agent

Add one YAML file to `registry/`, then:

```sh
uv run agentrouter registry check     # refuses bad manifests, with reasons
uv run agentrouter registry reload    # or POST /registry/reload
```

New conversations use it; existing ones keep the snapshot they started with. `status: disabled` takes effect at
once everywhere, without a reload. Deleting a file only affects new conversations. What an agent has to speak is
described in [docs/architecture.md](docs/architecture.md#what-an-agent-has-to-do).

## API

| Call | Does |
|---|---|
| `POST /conversations/{id}/messages` | `{"message", "client_message_id"?, "user_id"?}`. Resending an id returns the stored answer |
| `POST /conversations/{id}/messages/stream` | The same, as server-sent events: `planned`, `task_started`, `task_finished`, `question`, `answer`, `done` |
| `GET /conversations/{id}` | The ledger and its events |
| `GET /agents` | Current catalogue and status |
| `POST /registry/reload` | Load the manifests again. On any error nothing changes |

There is no login. It listens on localhost by default; do not expose it as it is.

## Tests

```sh
uv run pytest            # offline: scripted model, real A2A agents over in-memory HTTP
uv run ruff check . && uv run ruff format --check .
```

## Evals

```sh
uv run agentrouter eval validate                      # free: checks files, replays each case with a perfect model
uv run agentrouter eval run                           # live models, 3 runs per case, costs money
uv run agentrouter eval run --only ask- --repeat 1    # by case id, file name or tag
uv run agentrouter eval compare evals/reports/a.json evals/reports/b.json
```

`eval run` starts its own agents in memory, so nothing else needs to be running. To see whose questions move when an
agent joins, run once with `--without trade-finance --name before`, once with `--name after`, and compare. Reports go
to `evals/reports/`. `--pad 100` adds 100 unrelated agents to every case. Coverage is listed in [docs/eval-coverage.md](docs/eval-coverage.md).

## More

[Architecture](docs/architecture.md) · [Decisions and known gaps](docs/decisions.md) · [Eval coverage](docs/eval-coverage.md)
