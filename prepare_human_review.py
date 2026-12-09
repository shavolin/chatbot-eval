import json
import csv
import random
from pathlib import Path

rng = random.Random(42)

output = Path("results")
data = Path("data/processed")


def load_jsonl(filename):
    with (output / filename).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


bm25 = load_jsonl("bm25_results.jsonl")
semantic = load_jsonl("semantic_results.jsonl")
gold = load_jsonl("gold_intervention_results.jsonl")

chunks = json.loads(
    (data / "chunks.json").read_text(encoding="utf-8")
)

chunk_map = {c["chunk_id"]: c for c in chunks}

groups = {
    "bm25_A": [r for r in bm25 if r["prompt_version"] == "A"],
    "bm25_B": [r for r in bm25 if r["prompt_version"] == "B"],
    "semantic_A": [r for r in semantic if r["prompt_version"] == "A"],
    "semantic_B": [r for r in semantic if r["prompt_version"] == "B"],
    "gold_intervention": gold
}

sample = []

for group, records in groups.items():
    selected = rng.sample(records, 6)
    for record in selected:
        sample.append((group, record))

rng.shuffle(sample)

review_rows = []
answer_key = []

for i, (group, r) in enumerate(sample, 1):

    review_id = f"H{i:02d}"

    review_rows.append({
        "review_id": review_id,
        "question": r["question"],
        "answerable": r["answerable"],
        "reference_answer": r["reference_answer"],
        "gold_documentation": "\n\n".join(
            chunk_map[cid]["text"]
            for cid in r["gold_chunk_ids"]
        ),
        "retrieved_documentation": "\n\n".join(
            f"Passage {j}: {p['text']}"
            for j, p in enumerate(r["retrieved_passages"], 1)
        ),
        "generated_answer": r["generated_answer"],
        "human_correctness": "",
        "human_groundedness": "",
        "human_abstention": "",
        "human_notes": ""
    })

    answer_key.append({
        "review_id": review_id,
        "configuration": group,
        "run_id": r["run_id"],
        "correctness": r["correctness"],
        "groundedness": r["groundedness"],
        "abstention": r["abstention"],
        "passed": r["passed"],
        "explanation": r["explanation"]
    })

with (output / "human_review.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=review_rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(review_rows)

(output / "human_review_key.json").write_text(
    json.dumps(answer_key, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Human review cases:", len(review_rows))
print("Review file: results/human_review.csv")
print("Hidden key: results/human_review_key.json")