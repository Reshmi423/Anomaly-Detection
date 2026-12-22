import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

tokenizer = AutoTokenizer.from_pretrained(
    ROOT / "models" / "logfit_roberta"
)

file_path = ROOT / "data" / "processed" / "hdfs" / "train.jsonl"

print("Checking first 100 HDFS paragraphs...")

lengths = []

with file_path.open("r", encoding="utf-8") as file:
    for i, line in enumerate(file):
        if i >= 100:
            break

        record = json.loads(line)
        tokens = tokenizer(
            record["text"],
            truncation=False
        )["input_ids"]

        lengths.append(len(tokens))

print("Paragraphs checked:", len(lengths))
print("Minimum tokens:", min(lengths))
print("Maximum tokens:", max(lengths))
print("Average tokens:", round(sum(lengths) / len(lengths), 2))
print("Paragraphs above 512:", sum(x > 512 for x in lengths))