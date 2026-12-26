"""Run the suite against live models and write JSON and Markdown reports."""

import asyncio
import json
import statistics
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from agentrouter.config import Settings
from agentrouter.evals.judge import make_judge
from agentrouter.evals.play import play
from agentrouter.evals.schema import Case, load_cases
from agentrouter.llm import LangChainModels, ModelError


async def run_suite(
    settings: Settings,
    directory: Path,
    only: str,
    repeat: int,
    parallel: int,
    reports: Path,
    name: str,
    without: list[str],
    pad: int = 0,
    say: Callable[[str], None] = print,
    make_models: Callable[[], object] | None = None,
) -> tuple[Path, int, int]:
    loaded, errors = load_cases(directory)
    if errors:
        raise ModelError("The eval files have errors; run `agentrouter eval validate` first.")
    wanted = [w.strip() for w in only.split(",") if w.strip()]
    chosen = [
        (f, c) for f, c in loaded if not wanted or any(w in c.id or w in f or w in c.tags for w in wanted)
    ]
    for _, case in chosen:
        case.agents.distractors = max(case.agents.distractors, pad)
    if not chosen:
        raise ModelError(f"No case matches {only!r}.")
    make_models = make_models or (lambda: LangChainModels(settings))
    make_models()  # fail before starting if nothing is configured
    gate = asyncio.Semaphore(parallel)

    async def once(case: Case) -> dict:
        async with gate:
            models = make_models()
            started = time.monotonic()
            try:
                run = await play(case, models, directory.parent, judge=make_judge(models), without=without)
            except Exception as exc:  # one broken run must not lose the rest of a paid suite
                run = {"passed": False, "turns": [], "error": f"{type(exc).__name__}: {exc}"}
            usage = getattr(models, "usage", {})
            return {
                **run,
                "seconds": round(time.monotonic() - started, 3),
                "usage": {k: dict(v) for k, v in usage.items()},
            }

    async def one(file: str, case: Case) -> dict:
        runs = await asyncio.gather(*(once(case) for _ in range(repeat)))
        passed = sum(r["passed"] for r in runs)
        say(f"{'pass' if passed == repeat else 'FAIL'}  {passed}/{repeat}  {case.id}")
        return {
            "id": case.id,
            "file": file,
            "guards": case.guards,
            "mast": case.mast,
            "passed": passed,
            "of": repeat,
            "runs": runs,
        }

    rows = await asyncio.gather(*(one(f, c) for f, c in chosen))
    report = {
        "name": name or datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {r: settings.model_for(r) for r in ("interpreter", "planner", "writer", "judge")},
        "embedding_model": settings.embedding_model,
        "without": without,
        "pad": pad,
        "cases": sorted(rows, key=lambda r: (r["file"], r["id"])),
    }
    reports.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    path = reports / f"{report['name']}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    path.with_suffix(".md").write_text(markdown(report), "utf-8")
    return path, sum(r["passed"] == r["of"] for r in rows), len(rows)


def markdown(report: dict) -> str:
    cases = report["cases"]
    runs = [r for c in cases for r in c["runs"]]
    turns = sorted(t["seconds"] for r in runs for t in r["turns"]) or [0]
    tokens: Counter[str] = Counter()
    for run in runs:
        for role, row in run["usage"].items():
            tokens[f"{role} in"] += int(row["input_tokens"])
            tokens[f"{role} out"] += int(row["output_tokens"])
    good = sum(c["passed"] == c["of"] for c in cases)
    out = [
        f"# Eval report {report['name']}",
        "",
        f"{good} of {len(cases)} cases passed every run. Models: "
        + ", ".join(f"{k} `{v}`" for k, v in report["models"].items())
        + (f". Left out: {', '.join(report['without'])}" if report["without"] else "")
        + (f". At least {report['pad']} extra agents" if report["pad"] else "")
        + ".",
        "",
        f"Latency per turn: median {statistics.median(turns):.1f} s, "
        f"95th percentile {turns[int(0.95 * (len(turns) - 1))]:.1f} s. "
        "Tokens: " + (", ".join(f"{k} {v:,}" for k, v in sorted(tokens.items())) or "not reported") + ".",
        "",
        "| File | Passed | Cases |",
        "|---|---|---|",
    ]
    for file in dict.fromkeys(c["file"] for c in cases):
        group = [c for c in cases if c["file"] == file]
        out.append(f"| {file} | {sum(c['passed'] == c['of'] for c in group)} | {len(group)} |")
    bad = [c for c in cases if c["passed"] < c["of"]]
    if bad:
        out += ["", "## Failures"]
    for case in bad:
        out += [
            "",
            f"### {case['id']} ({case['passed']}/{case['of']})",
            "",
            f"Guards against: {case['guards']}",
            "",
        ]
        found: Counter[str] = Counter()
        for run in case["runs"]:
            if run.get("error"):
                found[run["error"]] += 1
            for n, turn in enumerate(run["turns"], 1):
                found.update(f"turn {n}: {f}" for f in turn["failures"])
        out += [f"- {count}x {text}" for text, count in found.most_common()]
    return "\n".join(out) + "\n"
