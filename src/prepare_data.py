
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent

input_file = ROOT / "data" / "raw" / "normal_logs.txt"
output_file = ROOT / "data" / "processed" / "log_paragraphs.jsonl"

def main():
    if not input_file.exists():
        raise FileNotFoundError(f"Missing log file: {input_file}")

    with input_file.open("r", encoding="utf-8-sig") as f:
        logs = [line.strip() for line in f if line.strip()]

    # Prototype: group four log lines into each paragraph.
    paragraphs = [
        logs[i:i + 4]
        for i in range(0, len(logs), 4)
    ]

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        for paragraph in paragraphs:
            f.write(json.dumps({"logs": paragraph}) + "\n")

    print(f"Total log lines: {len(logs)}")
    print(f"Total paragraphs: {len(paragraphs)}")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    main()
