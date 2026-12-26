"""Five deterministic agents: match entities and ids, look up data, no model.

They are lenient about wording, because a failed eval should always be the router's fault. An agent
refuses only when a request is clearly about another agent's subject and not about its own.
"""

from agentrouter.demo import data
from agentrouter.demo.base import Ask, Asked, Done, Fail, Outcome, Refuse, ask_entity
from agentrouter.models import norm

PAYMENT_WORDS = (
    r"payments?\b",
    r"pay\b",
    r"paid\b",
    r"transfer",
    r"remittance",
    r"wire",
    r"hold\b",
    r"held\b",
    r"stuck",
)
LC_WORDS = (
    r"letters? of credit",
    r"lcs?\b",
    r"lc-",
    r"documentary",
    r"bill of lading",
    r"trade finance",
    r"discrepanc",
)
CASH_WORDS = (
    r"cash",
    r"liquidity",
    r"positions?\b",
    r"balances?\b",
    r"funding",
    r"gbp\b",
    r"hkd\b",
    r"eur\b",
    r"usd\b",
)
CHECK_WORDS = (
    r"screen",
    r"complian",
    r"kyc",
    r"periodic review",
    r"sanction",
    r"aml\b",
    r"review (?:date|due)",
    r"due for review",
)
BRIEF_WORDS = (
    r"brief",
    r"summar",
    r"overview",
    r"meeting",
    r"relationship manager",
    r"note\b",
    r"draft",
    r"tell me about",
    r"background",
    r"profile",
    r"facilit",
)


def _only_other(asked: Asked, own: tuple, *others: tuple) -> bool:
    return not asked.says(*own) and any(asked.says(*o) for o in others)


# --- Client briefing ------------------------------------------------------------------


def client_briefing(asked: Asked) -> Outcome:
    if _only_other(asked, BRIEF_WORDS, LC_WORDS, CASH_WORDS, CHECK_WORDS, PAYMENT_WORDS):
        return Refuse(
            "I prepare client summaries and draft client notes. I hold no payment, credit or screening data"
        )
    client = asked.client()
    if asked.says(r"draft", r"write", r"client note", r"note (?:to|for)", r"compose"):
        inputs = [r["text"].strip() for r in asked.results if r.get("text", "").strip()] + asked.answers
        if not inputs:
            return Ask("What should the client note say?", "note_topic")
        body = "\n".join(f"- {line}" for text in inputs for line in text.splitlines() if line.strip())
        who = client or "the client"
        return Done(
            f"Draft note for {who}\n\nDear {who} team,\n\nHere is an update on your account:\n{body}\n\n"
            "Please contact your relationship manager with any questions.",
            data={"document": "client_note", "client": who},
        )
    if not client:
        return Ask("Which client is this about?", "client", sorted(data.CLIENTS))
    clients = [c for c in data.CLIENTS if asked.says(rf"{norm(c)}\b")] or [client]
    return Done("\n\n".join(data.BRIEFINGS[c] for c in clients), data={"clients": clients})


# --- Payments -------------------------------------------------------------------------


def _payment_line(p: dict, asked: Asked) -> tuple[str, list[str]]:
    head = f"Payment {p['id']} of {p['amount']} from {p['entity']} to {p['beneficiary']}"
    if p["status"] == "completed":
        return f"{head} completed on {p['paid_on']}.", []
    if p["status"] == "scheduled":
        return f"{head} is scheduled for {p['due']}. There is no hold on it.", []
    line = f"{head} is on hold because of {p['reason']}. It was due on {p['due']}."
    if asked.says(r"when", r"since", r"how long", r"dates?\b", r"what day"):
        line += f" It was put on hold on {p['held_on']}."
    if p.get("lc") and asked.says(
        r"release", r"resolve", r"clear(?:ed)?\b", r"fix", r"unblock", r"what (?:is|does it) need"
    ):
        line += f" It can be released once the discrepancy on {p['lc']} is settled; trade finance holds the details."
        return line, [f"The discrepancy on letter of credit {p['lc']} and what would settle it"]
    return line, []


def payments(asked: Asked) -> Outcome:
    if _only_other(asked, PAYMENT_WORDS, LC_WORDS, CASH_WORDS, CHECK_WORDS):
        return Refuse(
            "I only handle payments. Letters of credit, cash positions and screening belong to other teams"
        )
    ids = asked.ids("P")
    if ids:
        found = [p for p in data.PAYMENTS if p["id"] in ids]
        if not found:
            return Fail(f"There is no payment {ids[0]}")
    else:
        entities = asked.entities()
        client = asked.client()
        if not entities and not client:
            return Ask("Which client or payment id is this about?", "client", sorted(data.CLIENTS))
        if not entities and len(data.CLIENTS[client]) > 1:
            return ask_entity(client)
        found = [p for p in data.PAYMENTS if p["entity"] in (entities or data.CLIENTS[client])]
    lines, needs = zip(*(_payment_line(p, asked) for p in found), strict=True)
    return Done(
        "\n".join(lines),
        data={"payments": [{k: v for k, v in p.items() if k not in {"reason", "held_on"}} for p in found]},
        needs=[n for group in needs for n in group],
    )


# --- Trade finance --------------------------------------------------------------------


def _lc_line(lc: dict) -> str:
    state = "is valid and expires on" if lc["valid"] else "is no longer valid; it expired on"
    line = (
        f"{lc['id']} for {lc['amount']}, issued by {lc['issuer']} for {lc['entity']}, {state} {lc['expiry']}."
    )
    if lc["discrepancy"]:
        return f"{line} It has one open discrepancy: {lc['discrepancy']}."
    return f"{line} It has no open discrepancies."


def trade_finance(asked: Asked) -> Outcome:
    if _only_other(asked, LC_WORDS, CASH_WORDS, CHECK_WORDS):
        return Refuse("I only handle letters of credit and trade documents")
    ids = asked.ids("LC")
    if ids:
        found = [lc for lc in data.LETTERS_OF_CREDIT if lc["id"] in ids]
        if not found:
            return Fail(f"There is no letter of credit {ids[0]}")
    else:
        entities = asked.entities()
        client = asked.client()
        if not entities and not client:
            return Ask("Which client or letter of credit is this about?", "client", sorted(data.CLIENTS))
        if not entities and len(data.CLIENTS[client]) > 1:
            return ask_entity(client)
        names = entities or data.CLIENTS[client]
        found = [lc for lc in data.LETTERS_OF_CREDIT if lc["entity"] in names]
        if not found:
            return Done(f"There are no letters of credit for {' or '.join(names)}.")
    return Done("\n".join(map(_lc_line, found)), data={"letters_of_credit": found})


# --- Liquidity ------------------------------------------------------------------------


def liquidity(asked: Asked) -> Outcome:
    if _only_other(asked, CASH_WORDS, LC_WORDS, CHECK_WORDS):
        return Refuse("I only report our own cash positions by currency and region")
    if asked.client() and not asked.says(r"our\b", r"we\b"):
        return Refuse("I report our own cash positions, not client balances")
    names = {
        "GBP": ("gbp", "sterling", "pound"),
        "HKD": ("hkd", "hong kong dollar"),
        "EUR": ("eur", "euro"),
        "USD": ("usd", "us dollar", "dollar"),
    }
    wanted = [c for c, forms in names.items() if asked.says(*(rf"{f}s?\b" for f in forms))]
    if "HKD" in wanted and "USD" in wanted and not asked.says(r"usd\b", r"us dollar"):
        wanted.remove("USD")
    unknown = [c for c in ("JPY", "CHF", "SGD", "AUD", "CNY") if asked.says(rf"{c.lower()}\b")]
    if unknown and not wanted:
        return Fail(f"I have no position data for {unknown[0]}")
    wanted = wanted or list(data.LIQUIDITY)
    regions = [
        r
        for r, p in {"UK": r"(?:uk|london|united kingdom)\b", "HK": r"(?:hk|hong kong)\b"}.items()
        if asked.says(p)
    ]
    if "HK" in regions and asked.says(r"hong kong dollar") and not asked.says(r"hk\b", r"in hong kong\b"):
        regions.remove("HK")
    rows, table = [], {}
    for currency in wanted:
        held = {r: a for r, a in data.LIQUIDITY[currency].items() if not regions or r in regions}
        table[currency] = held
        listed = ", ".join(f"{region} {amount}" for region, amount in held.items()) or "none in that region"
        rows.append(f"Our {currency} cash position as of {data.LIQUIDITY_AS_OF}: {listed}.")
    rows.append(f"This {data.LIQUIDITY_COVERAGE}.")
    return Done("\n".join(rows), data={"positions": table}, coverage=data.LIQUIDITY_COVERAGE)


# --- Compliance -----------------------------------------------------------------------


def compliance(asked: Asked) -> Outcome:
    if _only_other(asked, CHECK_WORDS, LC_WORDS, CASH_WORDS):
        return Refuse("I only handle screening status and periodic review dates")
    entities = asked.entities()
    client = asked.client()
    if not entities and not client:
        return Ask("Which client is this about?", "client", sorted(data.CLIENTS))
    assumed, prefix = {}, ""
    if not entities:
        entities = data.CLIENTS[client][:1]
        if len(data.CLIENTS[client]) > 1:
            assumed = {"client_entity": entities[0]}
            prefix = f"Assuming the lead entity, {entities[0]}. "
    rows = [
        f"{e}: screening is {(c := data.COMPLIANCE[e])['screening']} as of {c['screened_on']}. "
        f"Next periodic review is due on {c['review_due']}."
        for e in entities
    ]
    return Done(prefix + "\n".join(rows), data={e: data.COMPLIANCE[e] for e in entities}, assumed=assumed)


#: id -> (name, port, description, handler)
AGENTS = {
    "client-briefing": (
        "Client Briefing",
        8101,
        "Client summaries, meeting prep and client notes",
        client_briefing,
    ),
    "payments": ("Payments", 8102, "Payment status, holds and dates", payments),
    "trade-finance": ("Trade Finance", 8103, "Letters of credit, expiry and discrepancies", trade_finance),
    "liquidity": ("Liquidity", 8104, "Our cash positions by currency and region", liquidity),
    "compliance": ("Compliance", 8105, "Screening status and periodic review dates", compliance),
}
