import json
import time
from pathlib import Path

from semantic_retrieval import SemanticRetriever
from generation import generate_answer, MODEL
from evaluator import evaluate_answer

data = Path("data/processed")
output = Path("results")
output.mkdir(exist_ok=True)

results_file = output / "semantic_results.jsonl"

chunks = json.loads(
    (data / "chunks.json").read_text(encoding="utf-8")
)

cases = json.loads(
    (data / "final_test_suite.json").read_text(encoding="utf-8")
)

chunk_map = {c["chunk_id"]: c for c in chunks}
retriever = SemanticRetriever(chunks)

# Resume completed experiments if interrupted
completed = set()

if results_file.exists():
    with results_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                completed.add(record["run_id"])

total = len(cases) * 2
current = 0
errors = 0

for case in cases:

    passages = retriever.retrieve(case["question"])

    for version in ["A", "B"]:

        current += 1
        run_id = f"{case['case_id']}_semantic_{version}"

        if run_id in completed:
            print(f"[{current}/{total}] Already completed")
            continue

        try:
            start = time.perf_counter()

            answer = generate_answer(
                case["question"], passages, version
            )

            generation_latency = time.perf_counter() - start

            start = time.perf_counter()

            evaluation = evaluate_answer(
                case, answer, passages, chunk_map
            )

            judge_latency = time.perf_counter() - start

            record = {
                **case,
                "run_id": run_id,
                "retriever": "semantic",
                "prompt_version": version,
                "generator_model": MODEL,
                "generated_answer": answer,
                "retrieved_passages": passages,
                "generation_latency": generation_latency,
                "judge_latency": judge_latency,
                **evaluation
            }

            with results_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            completed.add(run_id)

            status = "PASS" if evaluation["passed"] else "FAIL"

            print(
                f"[{current}/{total}] "
                f"{case['condition']} | "
                f"Prompt {version} | "
                f"{status} | "
                f"Hit@5: {evaluation['hit_at_5']}",
                flush=True
            )

        except Exception as e:
            errors += 1
            print(
                f"[{current}/{total}] ERROR: {type(e).__name__}",
                flush=True
            )

print("\nExperiment complete.")
print("Completed runs:", len(completed))
print("Errors:", errors)
print("Results:", results_file)