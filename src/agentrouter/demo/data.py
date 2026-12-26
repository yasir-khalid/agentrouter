"""Made-up sample data. "Today" is fixed so answers never change.

Payments and trade finance link up: P-881 is held because of a discrepancy on LC-4471.
Payments and compliance disagree on P-902: one says the screening review is open, the other that it cleared.
"""

AS_OF = "2026-11-25"

# Group -> legal entities. The first is the lead entity.
CLIENTS = {
    "Acme": ["Acme UK", "Acme HK"],
    "Globex": ["Globex DE", "Globex SG"],
    "Initech": ["Initech"],
    "Northwind": ["Northwind"],
}

BRIEFINGS = {
    "Acme": "Acme is an industrial equipment group with entities in the UK and Hong Kong. Relationship manager: "
    "Priya Shah. Client since 2014. Facilities: GBP 40,000,000.00, 62% used. Next meeting: 2026-12-03, "
    "agenda: facility renewal due 2027-03-31 and supplier payments.",
    "Globex": "Globex is a chemicals distributor with entities in Germany and Singapore. Relationship manager: "
    "Tom Becker. Client since 2019. Facilities: EUR 18,000,000.00, 35% used. Next meeting: 2026-12-10, "
    "agenda: Singapore expansion.",
    "Initech": "Initech is a US software firm. Relationship manager: Dana Ortiz. Client since 2021. "
    "No credit facilities. Next meeting: 2027-01-14, agenda: cash management.",
    "Northwind": "Northwind is a UK food importer. Relationship manager: Priya Shah. Client since 2016. "
    "Facilities: GBP 6,500,000.00, 80% used. Next meeting: 2026-12-08, agenda: seasonal limits.",
}

PAYMENTS = [
    {
        "id": "P-881",
        "entity": "Acme UK",
        "amount": "GBP 2,450,000.00",
        "beneficiary": "Harbour Steel Ltd",
        "status": "on hold",
        "held_on": "2026-11-18",
        "due": "2026-11-20",
        "reason": "a document discrepancy on letter of credit LC-4471",
        "lc": "LC-4471",
    },
    {
        "id": "P-902",
        "entity": "Acme HK",
        "amount": "HKD 8,300,000.00",
        "beneficiary": "Kowloon Components",
        "status": "on hold",
        "held_on": "2026-11-20",
        "due": "2026-11-21",
        "reason": "an open compliance screening review of the entity",
    },
    {
        "id": "P-915",
        "entity": "Globex DE",
        "amount": "EUR 640,000.00",
        "beneficiary": "Rhein Logistik",
        "status": "completed",
        "due": "2026-11-12",
        "paid_on": "2026-11-12",
    },
    {
        "id": "P-917",
        "entity": "Globex SG",
        "amount": "SGD 1,120,000.00",
        "beneficiary": "Straits Chemicals",
        "status": "scheduled",
        "due": "2026-12-02",
    },
    {
        "id": "P-930",
        "entity": "Initech",
        "amount": "USD 75,500.00",
        "beneficiary": "Cloud Harbor Inc",
        "status": "completed",
        "due": "2026-11-05",
        "paid_on": "2026-11-05",
    },
    {
        "id": "P-944",
        "entity": "Northwind",
        "amount": "GBP 310,250.75",
        "beneficiary": "Oslo Seafood AS",
        "status": "on hold",
        "held_on": "2026-11-23",
        "due": "2026-11-24",
        "reason": "insufficient cleared funds",
    },
]

LETTERS_OF_CREDIT = [
    {
        "id": "LC-4471",
        "entity": "Acme UK",
        "amount": "GBP 2,500,000.00",
        "issuer": "Meridian Bank",
        "beneficiary": "Harbour Steel Ltd",
        "expiry": "2027-01-31",
        "valid": True,
        "discrepancy": "the bill of lading is dated 2026-11-14, after the latest shipment date of 2026-11-10",
    },
    {
        "id": "LC-5120",
        "entity": "Acme HK",
        "amount": "HKD 9,000,000.00",
        "issuer": "Pearl River Bank",
        "beneficiary": "Kowloon Components",
        "expiry": "2026-10-31",
        "valid": False,
        "discrepancy": None,
    },
    {
        "id": "LC-6003",
        "entity": "Globex DE",
        "amount": "EUR 1,200,000.00",
        "issuer": "Rheinbank",
        "beneficiary": "Basel Reagents",
        "expiry": "2027-02-28",
        "valid": True,
        "discrepancy": None,
    },
]

LIQUIDITY = {
    "GBP": {"UK": "GBP 12,400,000.00", "HK": "GBP 1,150,000.00"},
    "HKD": {"HK": "HKD 88,200,000.00", "UK": "HKD 3,600,000.00"},
    "EUR": {"UK": "EUR 7,900,000.00"},
    "USD": {"UK": "USD 21,300,000.00", "HK": "USD 16,750,000.00"},
}
LIQUIDITY_COVERAGE = "covers UK and HK only"
LIQUIDITY_AS_OF = "2026-11-25 08:00 UTC"

COMPLIANCE = {
    "Acme UK": {"screening": "clear", "screened_on": "2026-11-02", "review_due": "2027-05-15"},
    "Acme HK": {"screening": "clear", "screened_on": "2026-11-22", "review_due": "2026-12-20"},
    "Globex DE": {"screening": "clear", "screened_on": "2026-10-19", "review_due": "2027-08-01"},
    "Globex SG": {
        "screening": "possible match under review",
        "screened_on": "2026-11-21",
        "review_due": "2027-02-10",
    },
    "Initech": {"screening": "clear", "screened_on": "2026-09-30", "review_due": "2027-09-30"},
    "Northwind": {"screening": "clear", "screened_on": "2026-11-10", "review_due": "2026-11-30"},
}
