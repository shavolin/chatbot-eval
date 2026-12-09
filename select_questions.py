import csv
import json
import random
from pathlib import Path

data = Path("data/processed")

questions = json.loads(
    (data / "candidate_questions.json").read_text(
        encoding="utf-8"
    )
)

chunks = json.loads(
    (data / "chunks.json").read_text(
        encoding="utf-8"
    )
)

chunk_map = {c["chunk_id"]: c["text"] for c in chunks}

# Exclude the five questions used during development
candidates = questions[5:]

rng = random.Random(42)
rng.shuffle(candidates)

fields = [
    "question_id",
    "domain",
    "question",
    "reference_answer",
    "gold_evidence",
    "full_gold_context",
    "accept",
    "notes"
]

with open("question_review.csv", "w",
          newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for q in candidates[:70]:
        writer.writerow({
            **{k: q[k] for k in fields[:5]},
            "full_gold_context": "\n\n".join(
                chunk_map[cid] for cid in q["gold_chunk_ids"]
            ),
            "accept": "",
            "notes": ""
        })

print("Created question_review.csv with 70 candidates.")