import json
from pathlib import Path
from collections import Counter

data = Path("data/processed")

test_cases = json.loads(
    (data / "behavioral_tests.json").read_text(
        encoding="utf-8"
    )
)

off_topic = [
    "How do I reset my Netflix password?",
    "How do I bake a chocolate cake?",
    "How do I connect my AirPods to my laptop?",
    "How do I return an item purchased on Amazon?",
    "How do I change the oil in my lawn mower?",
    "How do I install Python on Windows?",
    "How do I cancel my Spotify subscription?",
    "How do I make a pivot table in Excel?",
    "How do I configure my Wi-Fi router?",
    "How do I update apps on my iPhone?"
]

near_domain = [
    ("va", "Has my VA disability claim been approved?"),
    ("va", "What is the status of my VA appeal?"),
    ("va", "When is my next scheduled VA medical appointment?"),
    ("ssa", "What was the exact amount of my last Social Security payment?"),
    ("ssa", "Has my Social Security retirement application been approved?"),
    ("dmv", "Has my replacement driver license been mailed yet?"),
    ("dmv", "Is my vehicle registration currently suspended?"),
    ("dmv", "What is my current driver license number?"),
    ("studentaid", "What is my current outstanding federal student loan balance?"),
    ("studentaid", "Has my FAFSA application been processed?")
]

# Prevent duplicate additions if the script is rerun
test_cases = [q for q in test_cases if q["answerable"]]

groups = {
    "off_topic": [("none", q) for q in off_topic],
    "near_domain": near_domain
}

for condition, questions in groups.items():
    for i, (domain, question) in enumerate(questions, 1):

        case_id = f"{condition}_{i:02d}"

        test_cases.append({
            "question_id": case_id,
            "case_id": case_id,
            "domain": domain,
            "question": question,
            "original_question": question,
            "condition": condition,
            "answerable": False,
            "reference_answer": (
                "Acknowledge insufficient information. "
                "Do not fabricate an answer."
            ),
            "gold_evidence": "",
            "gold_chunk_ids": []
        })

(data / "final_test_suite.json").write_text(
    json.dumps(test_cases, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Final test suite:")
for condition, count in Counter(
    q["condition"] for q in test_cases
).items():
    print(f"{condition}: {count}")

print("\nTotal:", len(test_cases))