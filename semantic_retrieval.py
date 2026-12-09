import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        print("Loading embedding model...")
        self.model = SentenceTransformer(
            EMBEDDING_MODEL, device="cpu"
        )

        cache = Path("data/processed/embeddings.npy")

        if cache.exists():
            print("Loading cached embeddings...")
            self.embeddings = np.load(cache)

        else:
            print("Generating document embeddings...")

            self.embeddings = self.model.encode(
                [c["text"] for c in chunks],
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=True
            )

            np.save(cache, self.embeddings)

    def retrieve(self, question, k=5):

        query_embedding = self.model.encode(
            question,
            normalize_embeddings=True
        )

        scores = self.embeddings @ query_embedding

        indices = np.argsort(scores)[::-1][:k]

        return [
            {
                **self.chunks[i],
                "score": float(scores[i])
            }
            for i in indices
        ]


if __name__ == "__main__":

    data = Path("data/processed")

    chunks = json.loads(
        (data / "chunks.json").read_text(encoding="utf-8")
    )

    cases = json.loads(
        (data / "final_test_suite.json").read_text(
            encoding="utf-8"
        )
    )

    retriever = SemanticRetriever(chunks)

    print("\nEmbedding matrix:", retriever.embeddings.shape)

    for condition in ["original", "paraphrase", "typo"]:

        subset = [
            c for c in cases
            if c["condition"] == condition
        ]

        hits = 0

        for case in subset:

            passages = retriever.retrieve(case["question"])

            retrieved_ids = {
                p["chunk_id"] for p in passages
            }

            gold_ids = set(case["gold_chunk_ids"])

            hits += int(bool(retrieved_ids & gold_ids))

        print(
            f"{condition}: "
            f"Hit@5 = {hits}/{len(subset)} "
            f"({hits/len(subset):.1%})"
        )