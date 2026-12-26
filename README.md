# agentrouter

One front door to many agents owned by different teams. You ask in plain words; it plans which agents are
needed, runs them in parallel or in order, passes their questions back to you, and remembers who said what,
so follow-ups and corrections go to the right place.

It is a durable state machine around a **ledger**, not a chat loop. The model proposes, code enforces.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="You send a message to agentrouter, which interprets, plans, validates, runs, settles and responds around a ledger, and calls five agents over A2A 1.0. Agents come from YAML files in the registry." src="docs/images/overview-light.png">
</picture>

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

## How it works

### One message

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/turn-dark.png">
  <img alt="One message goes through interpret, plan, validate, run, settle and respond. Code can send a plan back for one repair, start the next tasks, or plan once more when an agent declines or needs something else." src="docs/images/turn-light.png">
</picture>

A message can do several things at once: answer a question, follow up, correct something and ask something new. The
first message of a conversation goes straight to planning.

### A whole conversation

This is the conversation above. It is also an automated test, with the router restarted after the first turn.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/conversation-dark.png">
  <img alt="A four-message conversation across three agents. The paused payments task is resumed by the answer, a follow-up refers to it, and the client note waits for the letter of credit check." src="docs/images/conversation-light.png">
</picture>

### A correction

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/correction-dark.png">
  <img alt="Before and after a correction from Acme UK to Acme HK. The briefing and liquidity tasks are kept; the payments task and the note built on it become stale and are replaced." src="docs/images/correction-light.png">
</picture>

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

## How it is tested

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/testing-dark.png">
  <img alt="Three layers of testing with the same real router and agents: scripted models in offline tests, a perfect model in case validation, and DeepSeek V4.1 Flash in live evals." src="docs/images/testing-light.png">
</picture>

```sh
uv run pytest            # offline: scripted model, real A2A agents over in-memory HTTP
uv run ruff check . && uv run ruff format --check .
```

The offline tests cover every kind of message, parallel timing, dependency order, plan checks, retries, a crash in the
middle of a turn, pinned registry snapshots, the kill switch and messages that arrive at the same time.

## Evals

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/evals-dark.png">
  <img alt="92 eval cases in eight groups: routing 37, clarification 13, failure 11, multi-agent 10, follow-up 9, correction 5, answer quality 4, long conversations 3. 88 passed every run at first, 92 on the final version." src="docs/images/evals-light.png">
</picture>

Results are from 26 and 27 December 2026. "First full run" came after an earlier round of tuning on a sample of these cases, and
part of the gain came from correcting the evals themselves. [Decisions](docs/decisions.md) has the details.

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
