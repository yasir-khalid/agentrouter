"""Turning results into one reply. Code, not the model, reports what is missing."""

import re

from agentrouter import prompts
from agentrouter.changes import Scratch
from agentrouter.llm import ModelError, Models
from agentrouter.models import Ledger, Task, TaskState, norm

EARLIER = "Earlier results"
_TOKEN = re.compile(r"[A-Za-z]*[-/]?\d[\w.,:/%-]*")


def figures(text: str) -> set[str]:
    """Every token that carries a digit: amounts, dates and ids. List numbering is ignored."""
    text = re.sub(r"(?m)^\s*\d+[.)]\s", "", text)
    return {t.strip(".,:;/-") for t in _TOKEN.findall(text)} - {""}


def invented(text: str, sources: list[str]) -> set[str]:
    """Figures in the reply that no source contains."""
    allowed = set().union(*(figures(s) for s in sources)) if sources else set()
    return figures(text) - allowed


_MONEY = re.compile(r"\b([A-Z]{3}) (\d[\d,]*(?:\.\d+)?)")


def without_currency(text: str, sources: list[str]) -> set[str]:
    """Amounts that lost the currency code every source writes directly before them."""
    joined = "\n".join(sources)
    codes: dict[str, set[str]] = {}
    for code, number in _MONEY.findall(joined):
        codes.setdefault(number, set()).add(code)
    out = set()
    for number, allowed in codes.items():
        exact = re.compile(rf"(?s)(.{{0,4}})(?<![\d.,]){re.escape(number)}(?!\d|[.,]\d)")

        def bare(where: str, exact=exact, allowed=allowed) -> bool:
            return any(b[-1:] != " " or b[-4:-1] not in allowed for b in exact.findall(where))

        # If the sources themselves also write it without a code, the reply may too.
        if bare(text) and not bare(joined):
            out.add(number)
    return out


def altered(text: str, sources: list[str]) -> set[str]:
    """Figures that were not copied exactly."""
    return invented(text, sources) | without_currency(text, sources)


def sections(pieces: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"**{name}**\n{text}" for name, text in pieces)


async def merge(models: Models, question: str, pieces: list[tuple[str, str]]) -> tuple[str, bool]:
    """Merged text, and whether the writer's version was used."""
    try:
        text = await models.text("writer", prompts.WRITER, prompts.results_user(question, pieces))
    except ModelError:
        return sections(pieces), False
    unnamed = [name for name, _ in pieces if name != EARLIER and norm(name) not in norm(text)]
    if unnamed or altered(text, [question, *(t for p in pieces for t in p)]):
        return sections(pieces), False
    return text, True


def notes(ledger: Ledger, scratch: Scratch, names: dict[str, str], body: str) -> list[str]:
    out: list[str] = []

    def name(task: Task) -> str:
        return names.get(task.agent_id, task.agent_id)

    mine = [ledger.tasks[i] for i in dict.fromkeys(scratch.touched)]
    for task in mine:
        if task.state == TaskState.completed and task.is_live and task.coverage:
            if norm(task.coverage) not in norm(body):
                out.append(f"{name(task)} covers only part of this: {task.coverage}")
        elif task.state == TaskState.failed:
            out.append(f"{name(task)} could not answer: {task.error}.")
            if task.result:
                out.append(f"What {name(task)} could say so far: {task.result}")
        elif task.state == TaskState.rejected and not task.replaced_by:
            out.append(f"{name(task)} said this is outside its area: {task.error}")
        elif task.state == TaskState.skipped:
            out.append(f"{name(task)} was not asked, because {task.error}.")
        elif task.state == TaskState.pending:
            waits = {name(ledger.tasks[d]) for d in task.depends_on if ledger.tasks[d].is_open}
            if waits:
                out.append(f"{name(task)} is waiting for {' and '.join(sorted(waits))}.")
    out += scratch.notes
    if scratch.not_covered:
        out.append("Not covered by any available agent: " + "; ".join(scratch.not_covered))
    if scratch.deferred:
        out.append("Left out because of the limit on tasks per message: " + "; ".join(scratch.deferred))
    return list(dict.fromkeys(out))


def questions(ledger: Ledger, names: dict[str, str]) -> list[dict]:
    """Open questions, with identical ones merged."""
    grouped: dict[tuple, dict] = {}
    for task in ledger.open_tasks():
        name = names.get(task.agent_id, task.agent_id)
        row = grouped.setdefault(
            task.question.key(),
            {
                "task_ids": [],
                "agents": [],
                "text": task.question.text,
                "options": task.question.options,
                "new": False,
            },
        )
        row["task_ids"].append(task.id)
        if name not in row["agents"]:
            row["agents"].append(name)
        row["new"] = row["new"] or task.asked_turn == ledger.turn
    return list(grouped.values())


def question_text(row: dict) -> str:
    who = " and ".join(row["agents"])
    text = row["text"]
    options = [o for o in row["options"] if norm(o) not in norm(text)]
    tail = f" ({' / '.join(row['options'])})" if options else ""
    if row["new"]:
        return f"**{who} {'asks' if len(row['agents']) == 1 else 'ask'}:** {text}{tail}"
    return f"Still open, {who}: {text}{tail}"


async def compose(
    ledger: Ledger, scratch: Scratch, names: dict[str, str], models: Models
) -> tuple[str, list[dict]]:
    done = [
        t
        for i in dict.fromkeys(scratch.touched)
        if (t := ledger.tasks[i]).state == TaskState.completed and t.is_live
    ]
    pieces = [(EARLIER, text) for text in scratch.stored]
    pieces += [(names.get(t.agent_id, t.agent_id), t.result or "") for t in done]
    if not pieces:
        body = ""
    elif len(pieces) == 1:
        body = pieces[0][1]  # word for word, no model call
    else:
        body, _ = await merge(models, scratch.message, pieces)
    asked = questions(ledger, names)
    extra = notes(ledger, scratch, names, body)
    blocks = [body, *scratch.replies]
    if extra:
        blocks.append("\n".join(f"- {n}" for n in extra) if len(extra) > 1 else extra[0])
    blocks += scratch.clarifies
    blocks += [question_text(q) for q in sorted(asked, key=lambda q: not q["new"])]
    text = "\n\n".join(b for b in blocks if b.strip())
    return text or "I have nothing to report on that. Could you put it another way?", asked
