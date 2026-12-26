"""Draw the figures in docs/images. Plain SVG placed by hand, rendered to PNG with headless Chrome.

    uv run python docs/diagrams/build.py [name ...]

Colour carries one meaning everywhere: violet = a model proposes, blue = code decides,
magenta = a question to the user, green = done, grey = no longer counts.
"""

import subprocess
import sys
import tempfile
import time
from html import escape
from itertools import pairwise
from pathlib import Path

OUT = Path(__file__).parent.parent / "images"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, monospace"
THEMES = {
    "light": {
        "bg": "#ffffff", "panel": "#f4f6f8", "line": "#c6ced6", "ink": "#17212b", "soft": "#55626e",
        "model": "#6a4ce2", "model_bg": "#f0edfd", "code": "#1f6fd0", "code_bg": "#e9f2fc",
        "ask": "#b0186a", "ask_bg": "#fbeaf3", "ok": "#1c7c3c", "ok_bg": "#e7f5eb",
        "warn": "#c2501c", "warn_bg": "#ffffff", "idle": "#84909b", "idle_bg": "#f1f3f5",
    },
    "dark": {
        "bg": "#0d1117", "panel": "#161b22", "line": "#3a434d", "ink": "#e6edf3", "soft": "#a3adb7",
        "model": "#a899f5", "model_bg": "#221d3d", "code": "#6cb0f5", "code_bg": "#13273d",
        "ask": "#f27db8", "ask_bg": "#3a1529", "ok": "#58c47a", "ok_bg": "#12301d",
        "warn": "#f0935f", "warn_bg": "#0d1117", "idle": "#7d8893", "idle_bg": "#1a2027",
    },
}  # fmt: skip


class Figure:
    def __init__(self, width: int, height: int, theme: str):
        self.w, self.h, self.c, self.parts = width, height, THEMES[theme], []

    def text(self, x, y, text, size=17, color="ink", weight=400, anchor="start", mono=False, gap=1.35):
        for n, line in enumerate(text.split("\n")):
            self.parts.append(
                f'<text x="{x}" y="{y + n * size * gap:.1f}" font-size="{size}" font-weight="{weight}" '
                f'fill="{self.c[color]}" text-anchor="{anchor}" font-family="{MONO if mono else SANS}">'
                f"{escape(line)}</text>"
            )

    def rect(self, x, y, w, h, fill="panel", stroke=None, r=8, dash=False, width=2):
        line = f'stroke="{self.c[stroke]}" stroke-width="{width}"' if stroke else ""
        dashes = 'stroke-dasharray="7 5"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{self.c[fill]}" {line} {dashes}/>'
        )

    def box(self, x, y, w, h, kind, title, note="", dash=False, size=19):
        """A node: a title, and up to a few short lines under it, centred as a block."""
        self.rect(
            x,
            y,
            w,
            h,
            f"{kind}_bg" if kind != "panel" else "panel",
            kind if kind != "panel" else "line",
            dash=dash,
        )
        lines = note.split("\n") if note else []
        total = size + len(lines) * 21
        top = y + (h - total) / 2 + size * 0.82
        self.text(
            x + w / 2,
            top,
            title,
            size,
            weight=600,
            anchor="middle",
            color="soft" if kind == "idle" else "ink",
        )
        if lines:
            self.text(x + w / 2, top + 24, note, 16, "soft", anchor="middle", gap=21 / 16)

    def arrow(
        self, points, color="soft", label="", at=None, dash=False, anchor="middle", heads="end", size=16
    ):
        """An elbow line with rounded corners."""
        pts = [tuple(map(float, p)) for p in points]
        d = f"M{pts[0][0]} {pts[0][1]}"
        for before, here, after in zip(pts, pts[1:], pts[2:], strict=False):
            a, b = toward(here, before, 10), toward(here, after, 10)
            d += f" L{a[0]} {a[1]} Q{here[0]} {here[1]} {b[0]} {b[1]}"
        end = toward(pts[-1], pts[-2], 9) if heads == "end" else pts[-1]
        d += f" L{end[0]} {end[1]}"
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{self.c[color]}" stroke-width="2.2" '
            f"{'stroke-dasharray="7 5"' if dash else ''}/>"
        )
        if heads == "end":
            (x, y), (px, py) = pts[-1], pts[-2]
            length = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            ux, uy = (x - px) / length, (y - py) / length
            wing = [
                (x, y),
                (x - 13 * ux - 6 * uy, y - 13 * uy + 6 * ux),
                (x - 13 * ux + 6 * uy, y - 13 * uy - 6 * ux),
            ]
            self.parts.append(
                f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in wing)}" fill="{self.c[color]}"/>'
            )
        if label:
            self.text(*at, label, size, color if color != "line" else "soft", anchor=anchor)

    def title(self, title, note):
        self.text(40, 52, title, 29, weight=700)
        self.text(40, 82, note, 18, "soft")

    def key(self, x, y, items):
        for kind, label, step in items:
            self.rect(x, y - 13, 16, 16, f"{kind}_bg", kind, r=3)
            self.text(x + 25, y, label, 16, "soft")
            x += step

    def svg(self):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}"><rect width="100%" height="100%" fill="{self.c["bg"]}"/>{"".join(self.parts)}</svg>'
        )


def toward(a, b, distance):
    length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 or 1
    step = min(distance, length / 2)
    return round(a[0] + (b[0] - a[0]) / length * step, 1), round(a[1] + (b[1] - a[1]) / length * step, 1)


# --- The figures ----------------------------------------------------------------------


def overview(t):
    f = Figure(1200, 690, t)
    f.title(
        "One front door to many agents",
        "You ask once. The router finds the agents, runs them, and keeps track of who said what.",
    )
    f.box(40, 172, 170, 176, "panel", "You", "web page,\ncommand line\nor API")
    f.rect(320, 120, 480, 410, "panel", "line", r=12)
    f.text(344, 152, "agentrouter", 19, weight=700)
    top, low = 176, 285
    for x, name, note, kind in (
        (344, "Interpret", "what is asked?", "model"),
        (500, "Plan", "which agents?", "model"),
        (656, "Validate", "may it run?", "code"),
    ):
        f.box(x, top, 120, 72, kind, name, note)
    for x, name, note, kind in (
        (656, "Run", "in parallel", "code"),
        (500, "Settle", "what is left?", "code"),
        (344, "Respond", "one reply", "code"),
    ):
        f.box(x, low, 120, 72, kind, name, note)
    f.arrow([(464, top + 36), (500, top + 36)])
    f.arrow([(620, top + 36), (656, top + 36)])
    f.arrow([(716, top + 72), (716, low)])
    f.arrow([(656, low + 36), (620, low + 36)])
    f.arrow([(500, low + 36), (464, low + 36)])
    f.rect(344, 400, 432, 102, "bg", "code", width=2)
    f.text(364, 433, "Ledger", 19, weight=600)
    f.text(
        364,
        459,
        "facts, tasks, open questions, and which agent\nowns which result. On disk before every step.",
        16,
        "soft",
    )
    f.arrow([(210, top + 36), (344, top + 36)], label="message", at=(264, top + 25))
    f.arrow([(344, low + 36), (210, low + 36)], label="reply, or\na question", at=(264, low + 58))
    agents = [
        ("Client Briefing", "summaries, notes"),
        ("Payments", "status, holds, dates"),
        ("Trade Finance", "letters of credit"),
        ("Liquidity", "our cash positions"),
        ("Compliance", "screening, reviews"),
    ]
    for n, (name, note) in enumerate(agents):
        y = 120 + n * 84
        f.box(950, y, 210, 66, "panel", name, note)
        f.arrow([(880, y + 33), (950, y + 33)])
    f.arrow([(776, low + 36), (880, low + 36)], heads="none")
    f.arrow([(880, 153), (880, 489)], heads="none")
    f.text(842, low + 24, "A2A 1.0", 16, "soft", anchor="middle")
    f.text(
        950,
        562,
        "Each gets one standalone\nrequest and only the facts and\nresults it needs, never the chat.",
        16,
        "soft",
    )
    f.box(320, 590, 480, 64, "panel", "registry/", "one YAML file per agent: adding one needs no code")
    f.arrow(
        [(560, 590), (560, 530)], label="snapshot, pinned per conversation", at=(576, 566), anchor="start"
    )
    f.key(40, 628, [("model", "a model proposes", 0)])
    f.key(40, 654, [("code", "code decides", 0)])
    return f


def turn(t):
    f = Figure(1200, 590, t)
    f.title(
        "What happens to one message",
        "A model proposes. Code checks each proposal, picks what runs next, and saves as it goes.",
    )
    y, h, w = 210, 116, 160
    nodes = [
        ("Interpret", "what the message\ndoes, as a list", "model"),
        ("Plan", "which agents,\nin what order", "model"),
        ("Validate", "known agents only,\n5 tasks, 3 deep", "code"),
        ("Run", "all ready tasks\nat once, over A2A", "code"),
        ("Settle", "questions, failures,\nrefusals, needs", "code"),
        ("Respond", "one result as it is,\nseveral merged", "code"),
    ]
    xs = [40 + n * 192 for n in range(6)]
    for x, (name, note, kind) in zip(xs, nodes, strict=True):
        f.box(x, y, w, h, kind, name, note)
    for a, b in pairwise(xs):
        f.arrow([(a + w, y + 58), (b, y + 58)])
    f.arrow(
        [(xs[2] + 60, y), (xs[2] + 60, y - 32), (xs[1] + 110, y - 32), (xs[1] + 110, y)],
        "code",
        "one repair",
        (xs[2] - 24, y - 42),
    )
    f.arrow(
        [(xs[4] + 50, y), (xs[4] + 50, y - 32), (xs[3] + 100, y - 32), (xs[3] + 100, y)],
        "code",
        "next tasks",
        (xs[4] - 24, y - 42),
    )
    f.arrow(
        [(xs[4] + 110, y), (xs[4] + 110, y - 84), (xs[1] + 50, y - 84), (xs[1] + 50, y)],
        "code",
        "“not mine”, or something else is needed: plan once more",
        (xs[2] + 170, y - 94),
    )
    f.arrow(
        [(xs[0] + 120, y + h), (xs[0] + 120, y + h + 34), (xs[3] + 80, y + h + 34), (xs[3] + 80, y + h)],
        "code",
        "an answer, follow-up or correction needs no new plan",
        (xs[1] + 170, y + h + 58),
    )
    f.box(xs[0], 408, 100, 44, "panel", "message", size=17)
    f.arrow([(xs[0] + 50, 408), (xs[0] + 50, y + h)])
    f.box(xs[5] + 30, 408, 100, 44, "panel", "reply", size=17)
    f.arrow([(xs[5] + 80, y + h), (xs[5] + 80, 408)])
    f.key(420, 436, [("model", "a model proposes", 190), ("code", "code decides", 0)])
    f.rect(40, 484, 1120, 70, "bg", "code")
    f.text(64, 526, "Ledger", 19, weight=600)
    f.text(
        150,
        526,
        "Saved before every step. After a crash the turn continues from here, and finished tasks are not run again.",
        17,
        "soft",
    )
    return f


def conversation(t):
    f = Figure(1200, 800, t)
    f.title(
        "Four messages, three agents, five tasks",
        "The ledger knows which task each message belongs to, so answers and follow-ups reach the agent they are for.",
    )
    col = [196, 442, 688, 934]
    says = [
        "Brief me on Acme and\nwhy is its payment stuck?",
        "the UK one",
        "when was it put on hold?",
        "is the letter of credit\nbehind it valid, and\ndraft a client note",
    ]
    hears = [
        "The briefing, and a\nquestion: Acme UK or\nAcme HK?",
        "P-881 is held because of\na discrepancy on LC-4471",
        "On hold since 2026-11-18",
        "Valid until 2027-01-31,\nand the finished note",
    ]
    lanes = {"Client\nBriefing": 262, "Payments": 382, "Trade\nFinance": 502}
    f.text(40, 152, "You", 18, weight=600)
    for x, line in zip(col, says, strict=True):
        f.rect(x, 116, 226, 92, "panel", "line", r=12)
        f.text(x + 14, 167 - 11 * line.count("\n"), line, 17)
    for name, y in lanes.items():
        f.arrow([(40, y - 26), (1160, y - 26)], "line", heads="none")
        f.text(40, y + (24 if "\n" in name else 35), name, 18, weight=600)
    f.arrow([(40, 596), (1160, 596)], "line", heads="none")
    f.text(40, 650, "Reply", 18, weight=600)
    for x, line in zip(col, hears, strict=True):
        f.text(x + 4, 640, line, 17)
    b, p, lc = lanes.values()
    f.arrow([(422, b + 32), (1062, b + 32)], "idle", "carries on in the same A2A context", (742, b + 22))
    f.box(196, b, 226, 64, "ok", "T1", "briefing done")
    f.box(196, p, 226, 64, "ask", "T2", "paused: UK or HK?")
    f.box(462, p, 206, 64, "ok", "T2", "same task, resumed")
    f.arrow([(422, p + 32), (462, p + 32)], "ask", dash=True)
    f.box(708, p, 206, 64, "ok", "T3", "new task, refers to T2")
    f.arrow([(668, p + 32), (708, p + 32)], "code")
    f.box(934, lc, 108, 64, "ok", "T4", "LC check")
    f.arrow(
        [(811, p + 64), (811, lc + 32), (934, lc + 32)], "code", "passes LC-4471", (804, lc + 6), anchor="end"
    )
    f.box(1062, b, 98, 64, "ok", "T5", "note")
    f.arrow(
        [(1042, lc + 32), (1112, lc + 32), (1112, b + 64)],
        "code",
        "result first,\nthen the note",
        (1100, p + 22),
        anchor="end",
    )
    f.arrow([(432, 220), (432, 716)], "ask", dash=True, heads="none")
    f.text(
        432, 742, "The test restarts the router here. The paused task survives.", 16, "ask", anchor="middle"
    )
    return f


def correction(t):
    f = Figure(1200, 600, t)
    f.title(
        "“Sorry, I meant Acme HK”",
        "Every task records the facts it used, so a correction reruns only what the old fact touched.",
    )
    for x, name in ((40, "Before"), (620, "After")):
        f.rect(x, 112, 540, 448, "panel", None, r=12)
        f.text(x + 24, 146, name, 19, weight=700)
    w, h = 226, 74

    def pair(x, y, left, right, kind, dash=False, color="soft"):
        f.box(x, y, w, h, kind, *left, dash=dash)
        f.box(x + 266, y, w, h, kind, *right, dash=dash)

    pair(64, 166, ("T1  Client Briefing", "client = Acme"), ("T4  Liquidity", "no client fact"), "ok")
    pair(64, 290, ("T2  Payments", "entity = Acme UK"), ("T3  Client note", "built on T2"), "ok")
    f.arrow([(290, 327), (330, 327)])
    pair(644, 166, ("T1  Client Briefing", "kept"), ("T4  Liquidity", "kept"), "ok")
    pair(644, 290, ("T2  Payments", "stale"), ("T3  Client note", "stale"), "idle", dash=True)
    f.arrow([(870, 327), (910, 327)], "idle")
    pair(644, 440, ("T5  Payments", "entity = Acme HK"), ("T6  Client note", "built on T5"), "code")
    f.arrow([(870, 477), (910, 477)], "code")
    f.arrow([(757, 364), (757, 440)], "code", "replaced by", (771, 408), anchor="start")
    f.arrow([(1023, 364), (1023, 440)], "code", "replaced by", (1037, 408), anchor="start")
    f.text(
        64,
        452,
        "“Acme” the group and “Acme UK” the entity are\ntwo facts, so the briefing stays valid. A task that\nwas waiting for an answer would be canceled\nat the agent as well.",
        17,
        "soft",
    )
    return f


def testing(t):
    f = Figure(1200, 680, t)
    f.title(
        "Three layers of testing",
        "The router and the A2A agents are the real ones every time. Only the model changes.",
    )
    xs = [300, 530, 740, 950]
    for x, name in zip(xs, ("Model", "Router", "Agents", "Checked by"), strict=True):
        f.text(x, 132, name, 17, "soft", weight=600)
    rows = [
        (
            "Offline tests",
            "133 tests, about 15 s, free",
            "Finds bugs in the logic:\ncrashes, retries, order",
            "Scripted",
            "output set per test",
            True,
            "Assertions",
            "on ledger, calls\nand timing",
        ),
        (
            "Case validation",
            "92 cases, about 5 s, free",
            "Finds bad eval cases\nbefore they cost money",
            "Perfect",
            "ideal output per case",
            True,
            "Both ways",
            "ideal must pass,\nsabotaged must fail",
        ),
        (
            "Live evals",
            "92 cases x 3, 2 min, $0.13",
            "Finds what a real\nmodel gets wrong",
            "Live",
            "DeepSeek V4.1 Flash",
            False,
            "Code + judge",
            "calls, order, ids, text;\nmodel judges meaning",
        ),
    ]
    for n, (name, size, finds, model, about, dash, how, what) in enumerate(rows):
        y = 152 + n * 160
        f.rect(40, y, 1120, 140, "panel", None, r=12)
        f.text(62, y + 36, name, 20, weight=700)
        f.text(62, y + 61, size, 16, "soft")
        f.text(62, y + 93, finds, 16)
        f.box(xs[0], y + 25, 190, 90, "model", model, about, dash=dash)
        f.box(xs[1], y + 25, 170, 90, "code", "Real", "same code")
        f.box(xs[2], y + 25, 170, 90, "code", "Real", "A2A 1.0, in memory")
        f.box(xs[3], y + 25, 190, 90, "ok", how, what)
        for a, b in ((490, 530), (700, 740), (910, 950)):
            f.arrow([(a, y + 70), (b, y + 70)])
    f.text(40, 658, "Dashed: written by hand, not a live model.", 16, "soft")
    return f


GROUPS = [  # name, what it covers, cases, cases that missed a run in the first full live run
    ("Routing", "Right agent, no agent, two agents, 40 and 100 extra agents", 37, 1),
    ("Clarification", "Pause, resume, vague or wrong answers, skip, expiry", 13, 0),
    ("Failure", "Timeouts, errors, refusals, injected instructions, disabled agents", 11, 0),
    ("Multi-agent", "Parallel, in order, mixed, the task limit, disagreement", 10, 1),
    ("Follow-up", "“It”, “the other one”, results from several turns ago", 9, 0),
    ("Correction", "Changed facts, changed back, canceled questions", 5, 0),
    ("Answer quality", "Exact figures, partial coverage, who said what", 4, 1),
    ("Long conversations", "The four-turn script, ten turns, a crash in the middle", 3, 1),
]


def evals(t):
    f = Figure(1200, 830, t)
    total, missed = sum(g[2] for g in GROUPS), sum(g[3] for g in GROUPS)
    f.title(
        f"What the {total} eval cases test",
        "One square is one case, a scripted conversation run three times against a live model.",
    )
    f.rect(40, 106, 1120, 92, "panel", None, r=12)
    for x, big, small in (
        (64, f"{total - missed} of {total}", "first full run"),
        (324, "90 of 92", "after two code fixes"),
        (610, "92 of 92", "final version"),
    ):
        f.text(x, 150, big, 29, weight=700)
        f.text(x, 178, small, 16, "soft")
    f.arrow([(236, 146), (296, 146)])
    f.arrow([(504, 146), (582, 146)])
    f.text(800, 146, "cases that passed all three runs\nDeepSeek V4.1 Flash, also the judge", 16, "soft")
    y = 244
    for name, about, count, bad in GROUPS:
        f.text(40, y, name, 19, weight=600)
        f.text(40, y + 24, about, 16, "soft")
        f.text(606, y + 10, str(count), 19, weight=600, anchor="end")
        for n in range(count):
            x, row = 630 + (n % 19) * 28, n // 19
            hollow = n >= count - bad
            f.rect(
                x,
                y - 8 + row * 28,
                22,
                22,
                "warn_bg" if hollow else "ok",
                "warn" if hollow else None,
                r=4,
                width=3,
            )
        y += 72 if count > 19 else 64
    f.rect(40, 776 - 14, 18, 18, "ok", None, r=4)
    f.text(68, 776, "passed all three runs from the start", 16, "soft")
    f.rect(372, 776 - 14, 18, 18, "warn_bg", "warn", r=4, width=3)
    f.text(400, 776, "missed one of three at first, passes now", 16, "soft")
    f.text(
        40,
        806,
        "The router was tuned on these cases, so fresh questions are the fairer test. Together they cover all 14 failure modes of arXiv 2503.13657.",
        16,
        "soft",
    )
    return f


def states(t):
    f = Figure(1200, 470, t)
    f.title(
        "The life of a task",
        "The state decides what may happen next. Finished tasks are never reopened, only replaced.",
    )
    f.box(40, 226, 180, 74, "code", "pending", "waiting or running")
    f.box(470, 116, 220, 74, "ask", "input_required", "paused for the user")
    f.box(470, 226, 220, 74, "ok", "completed", "has a result")
    f.box(470, 346, 220, 84, "warn", "failed, rejected", "or skipped, because\nsomething before it died")
    f.box(940, 116, 220, 74, "idle", "canceled", "told to the agent too")
    f.box(940, 226, 220, 74, "idle", "stale", "points to its replacement")
    f.arrow([(100, 226), (100, 138), (470, 138)], "ask", "the agent asks", (285, 128))
    f.arrow([(470, 170), (170, 170), (170, 226)], "ask", "answered: same task goes on", (318, 194))
    f.arrow([(220, 263), (470, 263)], "ok", "answer", (345, 253))
    f.arrow([(130, 300), (130, 388), (470, 388)], "warn", "error or “not mine”", (300, 378))
    f.arrow([(690, 153), (940, 153)], "idle", "skipped, corrected, expired", (815, 143))
    f.arrow([(690, 263), (940, 263)], "idle", "a fact it used changed", (815, 253))
    return f


FIGURES = {fn.__name__: fn for fn in (overview, turn, conversation, correction, testing, evals, states)}


def render(name: str, theme: str) -> None:
    figure = FIGURES[name](theme)
    target = OUT / f"{name}-{theme}.png"
    target.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            f"<!doctype html><meta charset=utf-8><style>body{{margin:0}}svg{{display:block}}</style>{figure.svg()}"
        )
        flags = ["--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2"]
        size = f"--window-size={figure.w},{figure.h}"
        chrome = subprocess.Popen(
            [CHROME, *flags, size, f"--user-data-dir={tmp}/profile", f"--screenshot={target}", page.as_uri()],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:  # Chrome sometimes stays open after the picture is written
            for _ in range(100):
                if chrome.poll() is not None or (
                    target.exists() and target.stat().st_size and not time.sleep(0.5)
                ):
                    break
                time.sleep(0.2)
        finally:
            chrome.kill()
            chrome.wait()
    if not target.exists():
        raise SystemExit(f"{target.name} was not rendered")
    print(target.name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for chosen in sys.argv[1:] or FIGURES:
        for mode in THEMES:
            render(chosen, mode)
