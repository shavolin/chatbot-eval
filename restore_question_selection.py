"""Restore the 26 original selection decisions by ID, without shipping the dataset."""
import csv
from pathlib import Path

APPROVED_IDS = {
    '060bb53cbcd94060ea4adf313756d335',
    '072ed5e3eb9bef4f825ec06e96b64090',
    '0c3f12ab07250be789dac77b01d629e7',
    '0d83e9cc10a3cc32677d964905990f87',
    '1085067334266d41636126e5b9ee9519',
    '10b27f38cbca7ca732e7f94d7920e0fd',
    '3707d53c9eca56762882b78e0c1ac04e',
    '4630990a8988bc91fd954aa6056dbfb1',
    '4f9a5bf6d76f79a9ebf7303491a76acf',
    '53aa32c2351e5151c22d00a9c77469d2',
    '5d62974923b7ac4022d5221fbac2a53b',
    '699164d3713b52c8403577ff50b7b874',
    '6c00f80fa975923b3af5df055f965f2b',
    '70f25b17793b45569060c1099b914d6d',
    '95e4a25554153365579777bbf6666240',
    'a425eb2e670fdb8dd774b56314243812',
    'bea734fda897eae6dfaea8ff42241c8a',
    'cc3a0ee1ef95aa5ed63e74f654269e53',
    'd17e10d1d44e53046b773b3b44e697e3',
    'd8faf255c7c655e4b7317fb41726e9e1',
    'e68a76105466f5d7c54a88d4427de19d',
    'e96c4558ac2013c8f787498f67652362',
    'ec376811d6d2e9b7b3c3775f18cbdcd7',
    'f75bbbdf4ff2013b1966ee84c7afc5de',
    'f8c1f76e9cbf79b143db7755a0c97fb5',
    'fa81cc40772677c5cd2d0ae88b52aa83',
}
source = Path("question_review.csv")
target = Path("question_review_analyzed.csv")
with source.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fields = reader.fieldnames
assert fields and {"question_id", "accept"}.issubset(fields)
missing = APPROVED_IDS - {r["question_id"] for r in rows}
if missing:
    raise ValueError(f"Original selection IDs not found: {sorted(missing)}")
for row in rows:
    row["accept"] = "Y" if row["question_id"] in APPROVED_IDS else "N"
assert sum(r["accept"] == "Y" for r in rows) == 26
if target.exists():
    raise FileExistsError(f"{target} already exists; use a clean rerun folder.")
with target.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print("Restored 26 approved question IDs:", target)
