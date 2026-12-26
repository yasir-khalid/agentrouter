# Architecture

## One message, one run

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/turn-dark.png">
  <img alt="One message goes through interpret, plan, validate, run, settle and respond. Code can send a plan back for one repair, start the next tasks, or plan once more when an agent declines or needs something else." src="images/turn-light.png">
</picture>

Each conversation is a LangGraph thread. State is written to disk before each step starts (`durability="sync"`).

| Module | Owns |
|---|---|
| `models.py` | Ledger, tasks, facts, and the shapes a model may return |
| `graph.py` | The nodes above |
| `changes.py` | What each action does to the ledger. No model, no network |
| `validate.py` | Whether a plan may run |
| `respond.py` | The reply, and checks on the writer |
| `engine.py` | One writer per conversation, resends, crash recovery, storage |
| `registry.py` | Manifests, checks, snapshots, kill switch |
| `shortlist.py` | Splitting and embeddings for large catalogues |
| `a2a_client.py` | A2A 1.0 calls, timeouts, reading replies |
| `prompts.py`, `sanitize.py` | Fixed templates, and fencing of untrusted text |
| `api.py`, `web/`, `cli.py` | Interfaces |

## The ledger

A task's state decides what may happen to it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/states-dark.png">
  <img alt="Task states: pending leads to completed, input required, or failed, rejected and skipped. An answered question returns the same task to pending. Completed tasks can become stale, paused ones canceled." src="images/states-light.png">
</picture>

`replaced_by` points from an outdated task to its replacement, so an old id always leads to the current result.

**Facts** are names with values, such as `client = Acme` and `client_entity = Acme UK`. Tasks record the values they
used. That is how a correction finds exactly the tasks to rerun: those with the old value, and everything built on them.

## How a message reaches the right task

| Message | Ledger | A2A |
|---|---|---|
| Answer | Same task goes on | Same `taskId` and `contextId` |
| Follow-up on one result | New task for the owner | Same `contextId`, `referenceTaskIds` |
| Follow-up on several | Stored results if they cover it, otherwise one task per owner | None, or as above |
| Correction | Old tasks stale, paused ones canceled, replacements added | New tasks in a new context; `tasks/cancel` for paused ones |
| New question | Planned; may depend on earlier tasks | New task. Same context if it builds on that agent's own result |
| Cancel | Canceled, dependents skipped | `tasks/cancel` |
| Unclear, chat | Unchanged | None |

One message can do several of these. They are applied in a fixed order: corrections, cancels, answers, follow-ups,
new questions.

## When things go wrong

- **An agent is slow, broken or empty.** One retry for read-only agents, with the same message id. Then the task fails,
  its dependents are skipped, and the rest of the answer is still given.
- **"Not mine".** That request is planned once more without that agent.
- **The router dies.** The next message on that conversation first finishes the interrupted turn. Tasks that had already
  finished are not repeated. A call that was in flight is sent again with the same message id.
- **An agent dies and forgets a paused task.** The request is sent afresh with the answer included.
- **A bug.** The turn is closed with an apology, so the conversation is not blocked.
- **The writer fails, invents a figure or forgets an agent.** Its text is dropped and labelled sections are shown.

## What an agent has to do

Serve an A2A 1.0 agent card and JSON-RPC endpoint on the host in its manifest. A plain text agent works. To do more,
put one JSON data part next to the text. All keys are optional:

```jsonc
// completed, in an artifact
{"data": {}, "coverage": "covers UK only", "assumed": {"client_entity": "Acme UK"}, "needs": ["the discrepancy on LC-4471"]}
// input-required, in the status message
{"question": {"text": "Acme UK or Acme HK?", "fact": "client_entity", "options": ["Acme UK", "Acme HK"]}}
```

| Situation | A2A state |
|---|---|
| Answer | `completed` with an artifact |
| Needs something from the user | `input-required` |
| Not its area | `rejected`, with a reason |
| Its area, but it cannot answer | `failed`, with a reason |

It receives readable text (request, facts, results it builds on) and the same as data:
`{"request", "facts", "results"}`, or `{"answer", "facts"}` on a resumed task. It should treat a repeated
`messageId` as the same request.

## Manifest

```yaml
id: payments              # kebab-case, unique
name: Payments            # shown to users, unique
version: 1.0.0
owner: payments-operations
url: http://127.0.0.1:8102
status: active            # or disabled: takes effect at once
use_when: >-              # what it covers
  A client's individual payments...
not_for: [Letters of credit]
examples: [When was P-881 put on hold?]
facts: {client_entity: One legal entity of a client}   # optional; keeps fact names aligned across agents
read_only: true           # false: never retried
timeout_s: 20
```
