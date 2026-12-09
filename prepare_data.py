import json
from pathlib import Path


def load_json(filename):
    path = next(Path("data").rglob(filename))
    return json.loads(path.read_text(encoding="utf-8"))


documents = load_json("doc2dial_doc.json")["doc_data"]
dialogues = load_json("doc2dial_dial_validation.json")["dial_data"]

chunks = {}
questions = []

# 1. Build searchable knowledge base
for domain, docs in documents.items():
    for doc_id, doc in docs.items():
        for span in doc["spans"].values():
            chunk_id = f"{doc_id}::{span['id_sec']}"
            text = span["text_sec"].strip()

            if text:
                chunks[chunk_id] = {
                    "chunk_id": chunk_id,
                    "domain": domain,
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "text": text
                }

# Enrich content chunks with corresponding headings
merged = 0

for chunk_id, chunk in list(chunks.items()):
    doc_id, section_id = chunk_id.rsplit("::", 1)

    if section_id.startswith("t_"):
        continue

    heading_id = f"{doc_id}::t_{section_id}"

    if heading_id in chunks:
        heading = chunks[heading_id]["text"]
        chunk["text"] = heading + "\n" + chunk["text"]
        merged += 1

print("Chunks enriched with headings:", merged)

# 2. Extract candidate evaluation questions
for domain, docs in dialogues.items():
    for doc_id, conversations in docs.items():
        doc = documents.get(domain, {}).get(doc_id)

        if not doc:
            continue

        for conversation in conversations:
            turns = conversation["turns"]

            if len(turns) < 2:
                continue

            user, agent = turns[0], turns[1]

            if user["role"] != "user" or agent["role"] != "agent":
                continue

            if agent["da"] != "respond_solution":
                continue

            gold_chunks = set()
            gold_spans = []

            for ref in agent.get("references", []):
                span = doc["spans"].get(str(ref["sp_id"]))

                if span:
                    gold_chunks.add(
                        f"{doc_id}::{span['id_sec']}"
                    )
                    gold_spans.append(span["text_sp"])

            if not gold_chunks or not gold_chunks.issubset(chunks):
                continue

            questions.append({
                "question_id": conversation["dial_id"],
                "domain": domain,
                "question": user["utterance"],
                "reference_answer": agent["utterance"],
                "gold_evidence": " ".join(gold_spans),
                "gold_chunk_ids": sorted(gold_chunks)
            })

# 3. Save processed data
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

for filename, content in [
    ("chunks.json", list(chunks.values())),
    ("candidate_questions.json", questions)
]:
    (output / filename).write_text(
        json.dumps(content, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

print("Knowledge base chunks:", len(chunks))
print("Candidate questions:", len(questions))

print("\nSample questions:")
for q in questions[:3]:
    print(json.dumps(q, indent=2))