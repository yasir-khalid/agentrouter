# Decisions

Calls made while building, with the reason. Newest thinking wins; change them here when you change the code.

## Flow

- **Runs go in waves.** LangGraph finishes every task it started in a step before the next step begins. A task that
  becomes ready early waits for its wave. The alternative was our own scheduler inside one node, which would lose
  per-task saving.
- **Actions are applied in a fixed order**, not the model's: corrections, cancels, answers, follow-ups, new questions.
- **A follow-up may be answered from stored results even when it concerns one result**, if the interpreter says they
  contain the full answer and the writer agrees. Otherwise the owner gets a new task.
- **A planned step that builds on an earlier result of the same agent reuses that A2A context** and references the task.
  Other new questions start a new context, so unrelated topics do not mix.
- **Reruns after a correction use a new context.** The old one holds the wrong value.
- **Reruns count towards the 5 tasks per turn.** If more were affected, the rest are marked stale and the user is told.
- **Needs reported by an agent go back to the planner**, which may decide nothing is needed. One such replan per turn.

## Facts and questions

- **A known fact answers a question only if it equals one of the options offered.** Without options, only a fact stated
  in the same turn counts, because the question may be about another client.
- **An answer marks a finished task stale only if that task used another of the offered options.** Otherwise an answer
  about Globex would undo work on Acme.
- **Agents can report assumptions** (`assumed`), which count as facts used. Without this, nothing could show that a
  finished answer had assumed the wrong entity.
- **If an agent asks for the same fact again, the last answer is withdrawn as a fact.**
- **Correcting a group drops the entity inside it**: Acme to Globex also removes Acme UK.
- **A correction that fits an open question's options is treated as its answer** if nothing used that fact yet.
- **An expired question can still be answered.** The task starts again with the answer known.
- **Requests are corrected by replacing the old value in the text**, and the new value is also passed as a fact.
- **`facts` was added to the manifest** as an optional field, so agents and planner use the same fact names.

## Registry

- **A reload is all or nothing.** One bad file changes nothing and every error is listed. This is safer than silently
  dropping an agent over a typo, but one team's bad file does hold up others; run `registry check` in CI.
- **The kill switch reads the files on every dispatch**, needs no reload, and works even if the rest of the file is broken.
- **Deleting a manifest does not stop pinned conversations.** Use `status: disabled`.
- **The steering check is a list of patterns.** It stops the obvious. Review and the greedy-agent evals cover the rest.
- **An agent card may not point to another host** than the reviewed manifest.

## Replies

- **The writer is checked in code.** A figure that no source contains, or a missing agent name, means its text is
  replaced by labelled sections. This can reject a harmless rewording such as `2.45m`; that is intended.
- **One result is passed through as it is**, including anything odd the agent wrote. Only length is limited.

## Storage and running

- **One process per database.** Conversation locks are in memory, so SQLite files are locked against a second process.
- **Checkpoints hold plain JSON types** and the serializer refuses other classes.
- **A bug closes the turn; a crash resumes it.** Otherwise one bad message could block a conversation for good.
- **Demo agents use 127.0.0.1:8101-8105.** `localhost` can resolve to IPv6, where another program may be listening.

## Evals

- **Every case carries an `ideal` script.** `eval validate` plays it through the real router and agents. This proves that
  the expectations can be met before money is spent. A test also sends the first step of each case to the wrong agent
  and requires a failure.
- **Before and after an agent joins** is covered twice: by paired cases, and by `eval run --without <agent>` with `compare`.

## First calibration, 2026-12-26

DeepSeek V4.1 Flash through OpenRouter, for every role including the judge. What the live runs changed:

- **A follow-up inherits no facts.** "And the other one?" was rewritten correctly to Acme HK, but inherited
  `client_entity = Acme UK`. Corrections still reach follow-ups through their parent.
- **One fact name with several values is not a fact.** The last value used to win and narrowed every request to it.
- **An empty plan is asked for again, then gets the repair attempt**, instead of being read as "not covered". This model
  returns one now and then.
- **An action without its words gets one repair attempt**, as plans do.
- **A second try at a refused answer goes to the agent that asked**, even if the model calls it a correction.
- **The interpreter sees what the owners of earlier results cover**, so it can tell a follow-up from a new question.
- **The planner asks only for what the user asked**, is told what is already being handled, and makes a note depend on a
  question about the same subject.
- **A step that writes a text but takes nothing from a step on the same subject is questioned once.** The planner may stand
  by it, and an invalid revision is ignored. Writing is recognised by English verbs.
- **An amount must keep its currency code directly in front**, or the merged reply is replaced by sections.
- **A step added for a reported need depends on the result that raised it.** Code adds the link if the planner did not.
- **A replan shortlists on the new need**, not on the user's question, which would hide the agent that is needed.
- **Evals:** a follow-up may be answered by its owner or from stored results; the judge sees task states and judges only
  new requests.

## Shortlisting, 2026-12-27

105 agents, 67 opening questions from the evals, split into parts by the planner model. "Found" means every expected agent
was on the list. Measured with a one-off script, which is not in the repository.

| Agents kept per part | text-embedding-3-small | qwen3-embedding-8b |
|---|---|---|
| 1 | 51 | 43 |
| 3 | 66 | 58 |
| 6 (default) | 66, about 8 agents shown | 65 |
| 8 | 67, about 11 agents shown | 66 |

The default stays at 6. The one miss is an agent that is only needed after another has answered, and the replan now looks for
it separately.

# Known gaps

- **Live results come from one small model**, DeepSeek V4.1 Flash, which was also the judge.
- **The first question after a start is slow in a large catalogue** (7 to 9 seconds measured), because every agent is embedded then.
- **Postgres has not been run.** The code path exists (`uv sync --extra postgres`). Several router processes on one
  Postgres would also need a shared lock per conversation; today that is not enforced.
- **Large catalogues need an embedding model.** Without one the planner sees every agent and a warning is logged.
- **Expiry happens on the next message**, not on a timer, so an agent may hold a paused task longer than needed.
- **An interrupted turn is finished by the next message**, not at start-up.
- **Checkpoints are never pruned**, so the database grows with every step.
- **A call in flight during a crash is sent again.** Only agents that recognise a repeated message id avoid double work,
  which will matter once write actions are allowed.
- **No authentication.** `AccessPolicy.allowed` is the seam, and `user_id` is taken from the request as it is.
