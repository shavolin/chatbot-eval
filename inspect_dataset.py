import json
from pathlib import Path

path = next(Path("data").rglob("doc2dial_dial_validation.json"))

with open(path, encoding="utf-8") as f:
    data = json.load(f)["dial_data"]

domain = next(iter(data))
doc_id, dialogues = next(iter(data[domain].items()))

print("Domain:", domain)
print("Document ID:", doc_id)
print("Number of dialogues:", len(dialogues))

print("\nSample dialogue:")
print(json.dumps(dialogues[0], indent=2)[:8000])