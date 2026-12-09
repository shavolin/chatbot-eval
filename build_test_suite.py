import csv
import json
from pathlib import Path

data = Path("data/processed")

candidates = json.loads(
    (data / "candidate_questions.json").read_text(
        encoding="utf-8"
    )
)

# Read manually approved question IDs
with open("question_review_analyzed.csv",
          encoding="utf-8-sig", newline="") as f:

    approved_ids = {
        row["question_id"]
        for row in csv.DictReader(f)
        if row["accept"].strip().upper() == "Y"
    }

# Extract approved questions
golden = [
    q for q in candidates
    if q["question_id"] in approved_ids
]

# Save golden dataset
(data / "golden_questions.json").write_text(
    json.dumps(golden, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Approved IDs:", len(approved_ids))
print("Golden questions:", len(golden))

print("\nDomain distribution:")
for domain in sorted({q["domain"] for q in golden}):
    count = sum(q["domain"] == domain for q in golden)
    print(f"{domain}: {count}")