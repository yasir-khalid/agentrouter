"""Check the eval files without calling a model."""

import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentrouter.demo import base, data
from agentrouter.demo.agents import AGENTS
from agentrouter.evals.catalogue import distractors
from agentrouter.evals.ideal import replay
from agentrouter.evals.schema import Case, load_cases, load_requirements
from agentrouter.registry import Manifest, lint
from agentrouter.respond import figures


@dataclass
class SuiteReport:
    cases: int = 0
    turns: int = 0
    errors: list[str] = field(default_factory=list)
    summary: str = ""


def _known_figures() -> set[str]:
    """Every id, amount and date the demo agents can say."""
    rows = [data.BRIEFINGS, data.PAYMENTS, data.LETTERS_OF_CREDIT, data.LIQUIDITY, data.COMPLIANCE]
    return figures(json.dumps(rows)) | figures(data.LIQUIDITY_AS_OF)


def _agent_names(case: Case) -> set[str]:
    want = [t.expect for t in case.turns]
    out = set(case.faults)
    for turn, e in zip(case.turns, want, strict=True):
        out |= {
            *(e.called or []),
            *e.not_called,
            *e.calls,
            *e.resumed,
            *e.references,
            *(e.stale or []),
            *filter(None, [e.follow_up]),
        }
        out |= {*e.canceled, *e.failed, *e.skipped, *e.question_from, *e.requests}
        out |= {a for pair in [*e.order, *e.parallel] for a in pair}
        out |= {*turn.before.disable, *turn.before.enable, *turn.before.faults}
        out |= {turn.before.crash_before} - {None}
    return out


def validate_suite(directory: Path, *, play_ideal: bool = True) -> SuiteReport:
    evals_dir = directory.parent
    loaded, errors = load_cases(directory)
    needs = load_requirements(evals_dir / "requirements.yaml")
    report = SuiteReport(len(loaded), sum(len(c.turns) for _, c in loaded), errors)

    extra = {p.stem: yaml.safe_load(p.read_text("utf-8")) for p in (evals_dir / "agents").glob("*.yaml")}
    pool = distractors(evals_dir / "agents", 100)
    if len(pool) < 100:
        errors.append(f"distractors.txt has {len(pool)} agents, 100 are needed")
    for body in [*extra.values(), *pool]:
        for problem in lint(Manifest.model_validate({**body, "url": "http://127.0.0.1:1"})):
            errors.append(f"extra agent {body['id']}: {problem}")

    for case_id, count in Counter(c.id for _, c in loaded).items():
        if count > 1:
            errors.append(f"{case_id}: the id is used {count} times")
    rows = {r.id: r for group in needs.groups.values() for r in group}
    covered: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    known = _known_figures()
    for file, case in loaded:
        where = f"{file}: {case.id}"
        covered.update(set(case.covers))
        modes.update(set(case.mast))
        errors += [f"{where}: unknown requirement {r!r}" for r in case.covers if r not in rows]
        errors += [f"{where}: unknown failure mode {m!r}" for m in case.mast if m not in needs.mast]
        errors += [f"{where}: no file evals/agents/{a}.yaml" for a in case.agents.add if a not in extra]
        present = {
            *AGENTS,
            *(extra[a]["id"] for a in case.agents.add if a in extra),
            *(d["id"] for d in pool[: case.agents.distractors]),
        }
        errors += [f"{where}: unknown agent {a!r}" for a in sorted(_agent_names(case) - present)]
        for n, turn in enumerate(case.turns, 1):
            modes_used = [
                f.mode for f in [*case.faults.values(), *(f for f in turn.before.faults.values() if f)]
            ]
            errors += [f"{where}: unknown fault {m!r}" for m in modes_used if m not in base.FAULTS]
            if not turn.expect.model_dump(exclude_defaults=True):
                errors.append(f"{where}: turn {n} expects nothing")
            wanted = [*turn.expect.includes, *(o for options in turn.expect.includes_any for o in options)]
            stray = {f for text in wanted for f in figures(text)} - known
            if stray:
                errors.append(f"{where}: turn {n} expects {sorted(stray)}, which no demo agent can say")
    for need in rows.values():
        if covered[need.id] < need.min:
            errors.append(f"requirement {need.id} has {covered[need.id]} of {need.min} cases: {need.text}")
    errors += [f"failure mode {m} has no case: {mode.name}" for m, mode in needs.mast.items() if not modes[m]]

    if play_ideal and not errors:
        errors += asyncio.run(_replay_all(loaded, evals_dir))
    report.summary = (
        f"All {len(rows)} requirements and {len(needs.mast)} failure modes have cases, "
        "and a perfect model would pass every case."
    )
    return report


async def _replay_all(loaded: list[tuple[str, Case]], evals_dir: Path) -> list[str]:
    gate = asyncio.Semaphore(8)
    logging.disable(logging.ERROR)  # injected faults are noisy on purpose

    async def one(file: str, case: Case) -> list[str]:
        async with gate:
            return [f"{file}: {case.id}: {p}" for p in await replay(case, evals_dir)]

    try:
        found = await asyncio.gather(*(one(f, c) for f, c in loaded))
    finally:
        logging.disable(logging.NOTSET)
    return [p for problems in found for p in problems]


GUARDS = """## What the code enforces, whatever the model says

| Mode | Guard in code |
|---|---|
| FM-1.1, FM-1.2 | Plans naming unknown, disabled or excluded agents are rejected (`validate.py`) |
| FM-1.3 | Repeated steps are rejected; finished siblings are saved one by one; message ids are stable per delivery |
| FM-1.4, FM-2.1 | The ledger, not the chat, holds facts, owners and open questions, and is saved before every step |
| FM-1.5 | At most 5 tasks, depth 3, 2 clarification rounds, 1 replan per refusal and 1 per turn for needs |
| FM-2.2 | Unknown task ids and fact names lead to a question to the user, never to a guess |
| FM-2.4, FM-2.5 | Results travel along `depends_on`; contradicted assumptions are marked stale and rerun |
| FM-2.6, FM-3.1 | Failures, skipped steps, uncovered parts and open questions are written by code, not by the writer |
| FM-3.2, FM-3.3 | Empty answers fail; a merged reply that has a figure no source has, or leaves out an agent's name, is discarded |
"""


def coverage_markdown(directory: Path) -> str:
    """docs/eval-coverage.md, generated so that it always matches the files."""
    needs = load_requirements(directory.parent / "requirements.yaml")
    loaded, _ = load_cases(directory)
    by_need: dict[str, list[str]] = {}
    by_mode: dict[str, list[Case]] = {}
    for _, case in loaded:
        for need in case.covers:
            by_need.setdefault(need, []).append(case.id)
        for mode in case.mast:
            by_mode.setdefault(mode, []).append(case)
    out = [
        "# Eval coverage",
        "",
        "Generated by `agentrouter eval coverage`; a test keeps it in step with `evals/`. "
        f"{len(loaded)} cases, {sum(len(c.turns) for _, c in loaded)} turns.",
        "",
        "## The 14 failure modes",
        "",
        'From "Why Do Multi-Agent LLM Systems Fail?" ([arXiv 2503.13657v3](https://arxiv.org/abs/2503.13657)), '
        "sections FC1 system design, FC2 inter-agent misalignment and FC3 task verification.",
        "",
        "| Mode | What it looks like here | Cases |",
        "|---|---|---|",
    ]
    for code, mode in needs.mast.items():
        ids = ", ".join(f"`{c.id}`" for c in by_mode.get(code, []))
        out.append(f"| **{code}** {mode.name} | {mode.here} | {ids} |")
    out += ["", GUARDS]
    for group, rows in needs.groups.items():
        out += [f"## {group}", "", "| Requirement | Cases |", "|---|---|"]
        out += [f"| {r.text} | {', '.join(f'`{i}`' for i in by_need.get(r.id, []))} |" for r in rows]
        out.append("")
    return "\n".join(out)
