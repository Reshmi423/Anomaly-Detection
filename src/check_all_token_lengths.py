import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

tokenizer = AutoTokenizer.from_pretrained(
    ROOT / "models" / "logfit_roberta"
)

file_path = ROOT / "data" / "processed" / "hdfs" / "train.jsonl"

lengths = []

print("Checking ALL HDFS training paragraphs...")
print("Please wait; this may take some time.")

with file_path.open("r", encoding="utf-8") as file:
    for i, line in enumerate(file, start=1):
        record = json.loads(line)

        tokens = tokenizer(
            record["text"],
            truncation=False
        )["input_ids"]

        lengths.append(len(tokens))

        if i % 100000 == 0:
            print(f"Processed {i:,} paragraphs")

print("\nCOMPLETE TOKEN LENGTH REPORT")
print("-" * 40)
print("Total paragraphs:", len(lengths))
print("Minimum tokens:", min(lengths))
print("Maximum tokens:", max(lengths))
print("Average tokens:", round(sum(lengths) / len(lengths), 2))
print("Paragraphs above 512:", sum(x > 512 for x in lengths))
print("Paragraphs within 512:", sum(x <= 512 for x in lengths))