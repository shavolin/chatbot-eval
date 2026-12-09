import json
import random
import re
from pathlib import Path
from openai import OpenAI

client = OpenAI()
rng = random.Random(42)

data = Path("data/processed")

golden = json.loads(
    (data / "golden_questions.json").read_text(
        encoding="utf-8"
    )
)


def paraphrase(question):
    response = client.responses.create(
        model="gpt-4.1-mini",
        instructions=(
            "Rephrase the question using different vocabulary "
            "and sentence structure. Preserve its exact intent, "
            "entities, conditions and meaning. Do not add or "
            "remove information. Return only the rewritten question."
        ),
        input=question,
        temperature=0.3,
        max_output_tokens=150,
        store=False
    )

    return response.output_text.strip()


def introduce_typo(question):
    words = re.findall(r"\b[a-zA-Z]{4,}\b", question)

    if not words:
        return question

    word = rng.choice(words)
    i = rng.randrange(len(word) - 1)

    typo = (
        word[:i]
        + word[i + 1]
        + word[i]
        + word[i + 2:]
    )

    return question.replace(word, typo, 1)


test_cases = []

for i, q in enumerate(golden, 1):

    original = q["question"]

    variants = {
        "original": original,
        "paraphrase": paraphrase(original),
        "typo": introduce_typo(original)
    }

    for condition, text in variants.items():
        test_cases.append({
            **q,
            "case_id": f"{q['question_id']}_{condition}",
            "condition": condition,
            "original_question": original,
            "question": text,
            "answerable": True
        })

    print(f"\n[{i}/{len(golden)}]")
    for condition, text in variants.items():
        print(f"{condition}: {text}")

    # Save after each question
    (data / "behavioral_tests.json").write_text(
        json.dumps(test_cases, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

print("\nTotal test cases:", len(test_cases))