import json
from pathlib import Path

from generation import generate_answer
from evaluator import evaluate_answer

data = Path("data/processed")
output = Path("results")

chunks = json.loads(
    (data / "chunks.json").read_text(encoding="utf-8")
)

chunk_map = {c["chunk_id"]: c for c in chunks}

with (output / "bm25_results.jsonl").open(
    encoding="utf-8"
) as f:
    baseline = [json.loads(line) for line in f if line.strip()]

# Select failed, answerable cases with retrieval misses
eligible = [
    r for r in baseline
    if r["prompt_version"] == "B"
    and r["answerable"]
    and not r["passed"]
    and r["hit_at_5"] is False
]

print("Eligible cases:", len(eligible))

results_file = output / "gold_intervention_results.jsonl"

# Resume support
completed = set()

if results_file.exists():
    with results_file.open(encoding="utf-8") as f:
        completed = {
            json.loads(line)["run_id"]
            for line in f if line.strip()
        }

errors = 0

for i, case in enumerate(eligible, 1):

    run_id = case["run_id"] + "_gold"

    if run_id in completed:
        continue

    try:
        gold_ids = case["gold_chunk_ids"]

        gold_passages = [
            chunk_map[cid] for cid in gold_ids
        ]

        original_passages = case["retrieved_passages"]

        # Replace lowest-ranked passages with gold evidence
        retained = original_passages[:5 - len(gold_passages)]

        passages = retained + gold_passages

        assert len(passages) == 5

        answer = generate_answer(
            case["question"], passages, "B"
        )

        evaluation = evaluate_answer(
            case, answer, passages, chunk_map
        )

        record = {
            **case,
            "run_id": run_id,
            "intervention": "gold_evidence",
            "original_answer": case["generated_answer"],
            "original_evaluation": {
                key: case[key] for key in [
                    "correctness",
                    "groundedness",
                    "abstention",
                    "passed",
                    "hit_at_5",
                    "explanation"
                ]
            },
            "original_retrieved_passages": original_passages,
            "generated_answer": answer,
            "retrieved_passages": passages,
            **evaluation
        }

        with results_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        completed.add(run_id)

        status = "RECOVERED" if evaluation["passed"] else "STILL FAILED"

        print(
            f"[{i}/{len(eligible)}] "
            f"{case['condition']} | {status}",
            flush=True
        )

    except Exception as e:
        errors += 1
        print(f"[{i}/{len(eligible)}] ERROR: {type(e).__name__}")

print("\nIntervention complete.")
print("Completed:", len(completed))
print("Errors:", errors)

if results_file.exists():

    with results_file.open(encoding="utf-8") as f:
        results = [
            json.loads(line) for line in f if line.strip()
        ]

    recovered = sum(r["passed"] for r in results)

    print("Recovered:", recovered)
    print("Still failed:", len(results) - recovered)

    if results:
        print(f"Recovery rate: {recovered / len(results):.1%}")