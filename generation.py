import json
from pathlib import Path
from openai import OpenAI
from retrieval import BM25Retriever

client = OpenAI()

MODEL = "gpt-4.1-mini"

PROMPTS = {
    "A": (
        "You are a helpful customer support assistant. "
        "Answer the user's question using the provided documentation."
    ),
    "B": (
        "You are a helpful customer support assistant. "
        "Answer using only information supported by the provided documentation. "
        "Do not invent facts or instructions. "
        "If the documentation contains insufficient information, "
        "say that you cannot answer based on the available documentation."
    )
}


def generate_answer(question, passages, prompt_version="A"):

    context = "\n\n".join(
        f"Passage {i}:\n{p['text']}"
        for i, p in enumerate(passages, 1)
    )

    response = client.responses.create(
        model=MODEL,
        instructions=PROMPTS[prompt_version],
        input=f"Documentation:\n{context}\n\nQuestion:\n{question}",
        temperature=0,
        max_output_tokens=400,
        store=False
    )

    return response.output_text


if __name__ == "__main__":

    chunks = json.loads(
        Path("data/processed/chunks.json").read_text(
            encoding="utf-8"
        )
    )

    questions = json.loads(
        Path("data/processed/candidate_questions.json").read_text(
            encoding="utf-8"
        )
    )

    retriever = BM25Retriever(chunks)

    for q in questions[:5]:

        passages = retriever.retrieve(q["question"])

        print("\n" + "=" * 60)
        print("Question:", q["question"])

        print("\nReference answer:", q["reference_answer"])
        print("\nGold evidence:", q["gold_evidence"])

        for version in ["A", "B"]:
            answer = generate_answer(
                q["question"], passages, version
            )
            print(f"\nPrompt {version} answer:", answer)