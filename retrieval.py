import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
import numpy as np


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Retriever:

    def __init__(self, chunks):
        self.chunks = chunks

        corpus = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.index = BM25Okapi(corpus)

    def retrieve(self, question, k=5):
        scores = self.index.get_scores(tokenize(question))
        indices = np.argsort(scores)[::-1][:k]

        return [
            {
                **self.chunks[i],
                "score": float(scores[i])
            }
            for i in indices
        ]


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

    hits = 0

    for q in questions[:5]:

        results = retriever.retrieve(q["question"])

        retrieved_ids = {r["chunk_id"] for r in results}
        gold_ids = set(q["gold_chunk_ids"])

        hit = bool(retrieved_ids & gold_ids)
        hits += int(hit)

        print("\nQuestion:", q["question"])
        print("Expected chunks:", q["gold_chunk_ids"])
        print("Retrieval hit:", hit)

        for rank, result in enumerate(results, 1):
            print(
                f"  {rank}. Score: {result['score']:.2f}"
                f" | {result['chunk_id']}"
            )

    print(f"\nHit@5: {hits}/5 ({hits/5:.0%})")