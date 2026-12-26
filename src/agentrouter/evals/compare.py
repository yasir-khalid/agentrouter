"""Which cases flipped between two runs, and whose questions moved."""


def _routes(case: dict) -> set[tuple]:
    """The sets of agents called per turn, across runs."""
    return {tuple(tuple(sorted(set(t["called"]))) for t in run["turns"]) for run in case["runs"]}


def _show(routes: set[tuple]) -> str:
    return " or ".join(sorted(" > ".join("+".join(turn) or "nobody" for turn in route) for route in routes))


def compare(before: dict, after: dict) -> str:
    old = {c["id"]: c for c in before["cases"]}
    new = {c["id"]: c for c in after["cases"]}
    shared = sorted(old.keys() & new.keys())

    def full(case: dict) -> bool:
        return case["passed"] == case["of"]

    worse = [i for i in shared if full(old[i]) and not full(new[i])]
    better = [i for i in shared if not full(old[i]) and full(new[i])]
    moved = [i for i in shared if _routes(old[i]) != _routes(new[i])]
    drift = [
        i
        for i in shared
        if i not in worse
        and i not in better
        and old[i]["passed"] / old[i]["of"] != new[i]["passed"] / new[i]["of"]
    ]

    def score(case: dict) -> str:
        return f"{case['passed']}/{case['of']}"

    out = [f"{before['name']} -> {after['name']}: {len(shared)} shared cases"]
    for title, ids in (("Now failing", worse), ("Now passing", better), ("Pass rate changed", drift)):
        out += ["", f"{title}: {len(ids)}"]
        out += [f"  {i}  {score(old[i])} -> {score(new[i])}" for i in ids]
    out += ["", f"Routing changed: {len(moved)}"]
    out += [
        f"  {i}\n    before: {_show(_routes(old[i]))}\n    after:  {_show(_routes(new[i]))}" for i in moved
    ]
    for title, ids in (
        ("Only in the first", old.keys() - new.keys()),
        ("Only in the second", new.keys() - old.keys()),
    ):
        if ids:
            out += ["", f"{title}: {', '.join(sorted(ids))}"]
    return "\n".join(out)
