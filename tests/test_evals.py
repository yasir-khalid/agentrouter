"""The eval suite itself: files are sound, checks catch mistakes, reports work. No live model."""

import asyncio
import json
from pathlib import Path

from agentrouter.config import Settings
from agentrouter.evals.compare import compare
from agentrouter.evals.ideal import IdealModels, replay
from agentrouter.evals.judge import Verdict
from agentrouter.evals.runner import run_suite
from agentrouter.evals.schema import load_cases
from agentrouter.evals.validate import coverage_markdown, validate_suite

EVALS = Path("evals")
CASES = EVALS / "cases"


def cases():
    return [c for _, c in load_cases(CASES)[0]]


def case(case_id):
    return next(c for c in cases() if c.id == case_id).model_copy(deep=True)


def test_suite_is_valid_and_covers_everything():
    report = validate_suite(CASES, play_ideal=False)  # the replay below covers the rest
    assert report.errors == [] and report.cases >= 90


def test_the_coverage_document_is_up_to_date():
    assert Path("docs/eval-coverage.md").read_text() == coverage_markdown(CASES), (
        "run: agentrouter eval coverage"
    )


async def gather(problems_of, items):
    gate = asyncio.Semaphore(8)

    async def one(item):
        async with gate:
            return item.id, await problems_of(item)

    return dict(await asyncio.gather(*(one(i) for i in items)))


async def test_a_perfect_model_passes_every_case():
    found = await gather(lambda c: replay(c, EVALS), cases())
    assert {k: v for k, v in found.items() if v} == {}


async def test_sending_the_first_step_to_the_wrong_agent_is_always_caught():
    broken = []
    for original in cases():
        copy = original.model_copy(deep=True)
        planned = next((p for t in copy.turns for p in t.ideal.plans if p.steps), None)
        if planned:
            planned.steps[0][0] = "liquidity" if planned.steps[0][0] != "liquidity" else "compliance"
            broken.append(copy)
    found = await gather(lambda c: replay(c, EVALS), broken)
    assert len(broken) > 80 and [k for k, v in found.items() if not v] == []


async def problems(case_id, change):
    copy = case(case_id)
    change(copy)
    return " ".join(await replay(copy, EVALS))


async def test_each_kind_of_mistake_is_caught():
    def no_dependency(c):
        c.turns[0].ideal.plans[0].steps[1][2] = []

    def needless_dependency(c):
        c.turns[0].ideal.plans[0].steps[1].append(["s1"])

    def drops_a_part(c):
        c.turns[0].ideal.plans[0].steps.pop()

    def replans_instead_of_resuming(c):
        from agentrouter.evals.schema import IdealAction, IdealPlan

        c.turns[1].ideal.interpret = [IdealAction(new="Why is Acme HK's payment stuck?")]
        c.turns[1].ideal.plans = [IdealPlan(steps=[["payments", "Why is Acme HK's payment stuck?"]])]

    def guesses(c):
        c.turns[0].ideal.plans[0].steps[0][1] = "Why is Acme UK's payment stuck?"

    def forgets_the_fact(c):
        c.turns[0].ideal.plans[0].steps[0][3] = []

    assert "did not run after" in await problems("multi-sequence-note", no_dependency)
    assert "parallel" in await problems("multi-parallel-two", needless_dependency)
    assert "called ['payments']" in await problems("route-dominant-payment-then-cash", drops_a_part)
    assert "not resumed" in await problems("ask-first-not-guess", replans_instead_of_resuming)
    assert "no question was open" in await problems("ask-first-not-guess", guesses)
    assert "stale" in await problems("fix-back-again", forgets_the_fact)


async def test_a_follow_up_may_be_answered_from_the_ledger_but_not_by_someone_else():
    def from_stored(c):
        c.turns[1].ideal.interpret[0].stored = True

    def wrong_owner(c):
        c.turns[1].ideal.interpret[0].follow_up = "T1"
        c.turns[1].ideal.interpret[0].requests = {"T1": "Since when has P-944 been on hold?"}

    # The first answer has no date, so answering from it is caught by the text check, not by the route.
    found = await problems("follow-one-of-two", from_stored)
    assert "2026-11-23" in found and "called" not in found
    assert "expected payments or an answer from stored results" in await problems(
        "follow-one-of-two", wrong_owner
    )


def test_validation_reports_what_is_wrong(tmp_path):
    import shutil

    shutil.copytree(EVALS, tmp_path / "evals")
    target = tmp_path / "evals" / "cases" / "07-answer-quality.yaml"
    text = target.read_text()
    text = text.replace('"GBP 310,250.75"', '"GBP 310,250.99"').replace(
        "covers: [answer-coverage]", "covers: [nope]"
    )
    target.write_text(text.replace("id: answer-says-who", "id: answer-exact-figures"))
    joined = "\n".join(validate_suite(tmp_path / "evals" / "cases").errors)
    for part in (
        "310,250.99",
        "unknown requirement 'nope'",
        "used 2 times",
        "requirement answer-coverage has 0",
    ):
        assert part in joined


class Scripted(IdealModels):
    """Plays one single-turn case, and can judge."""

    def __init__(self, case_id, verdict=True):
        super().__init__()
        self.load(case(case_id).turns[0])
        self.verdict = verdict
        self.usage = {"planner": {"calls": 1, "input_tokens": 100, "output_tokens": 20, "seconds": 0.1}}

    async def structured(self, role, system, user, schema):
        if schema is Verdict:
            assert role == "judge"
            return Verdict(passes=self.verdict, reason="scripted")
        return await super().structured(role, system, user, schema)


async def run(tmp_path, name, case_id="multi-parallel-two", verdict=True, without=()):
    settings = Settings(_env_file=None, model="fake:model")
    path, passed, total = await run_suite(
        settings,
        CASES,
        case_id,
        2,
        2,
        tmp_path,
        name,
        list(without),
        0,
        lambda _: None,
        lambda: Scripted(case_id, verdict),
    )
    return json.loads(path.read_text()), path.with_suffix(".md").read_text(), passed, total


async def test_runner_reports_and_compare(tmp_path):
    good, text, passed, total = await run(tmp_path, "good")
    assert (passed, total) == (1, 1) and "1 of 1 cases passed every run" in text
    assert good["cases"][0]["of"] == 2 and "planner in 200" in text and "Latency per turn" in text
    bad, text, passed, _ = await run(tmp_path, "bad", verdict=False)
    assert passed == 0 and "2x turn 1: judge, faithfulness: scripted" in text
    out = compare(good, bad)
    assert "Now failing: 1" in out and "multi-parallel-two  2/2 -> 0/2" in out and "Routing changed: 0" in out


async def test_leaving_an_agent_out_shows_as_moved_routing(tmp_path):
    with_it, *_ = await run(tmp_path, "with", "join-after-lc")
    without_it, *_ = await run(tmp_path, "without", "join-after-lc", without=["trade-finance"])
    assert without_it["cases"][0]["passed"] == 0
    out = compare(without_it, with_it)
    assert "Now passing: 1" in out and "after:  trade-finance" in out and "before: nobody" in out
