import json
from collections import Counter
from pathlib import Path

folder = Path("data/processed/hdfs")

splits = ["train", "validation", "test"]
block_sets = {}

print("HDFS DATASET VERIFICATION")
print("-" * 40)

for split in splits:
    label_counts = Counter()
    block_ids = set()
    total_chunks = 0

    file_path = folder / f"{split}.jsonl"

    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            label_counts[record["label"]] += 1
            block_ids.add(record["block_id"])
            total_chunks += 1

    block_sets[split] = block_ids

    print(f"\n{split.upper()}")
    print("Total chunks:", total_chunks)
    print("Unique blocks:", len(block_ids))
    print("Labels:", dict(label_counts))

print("\nBLOCK OVERLAP CHECK")
print("Train vs Validation:",
      len(block_sets["train"] & block_sets["validation"]))

print("Train vs Test:",
      len(block_sets["train"] & block_sets["test"]))

print("Validation vs Test:",
      len(block_sets["validation"] & block_sets["test"]))