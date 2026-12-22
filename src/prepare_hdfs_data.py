
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed"
OUTPUT_DIR = ROOT / "data" / "processed" / "hdfs"

TRACE_FILE = DATA_DIR / "Event_traces.csv"
LABEL_FILE = DATA_DIR / "anomaly_label.csv"
TEMPLATE_FILE = DATA_DIR / "HDFS.log_templates.csv"

EVENTS_PER_CHUNK = 16
RANDOM_STATE = 42


def main():
    print("Loading HDFS dataset...")

    traces = pd.read_csv(TRACE_FILE, usecols=["BlockId", "Features"])
    labels = pd.read_csv(LABEL_FILE)
    templates = pd.read_csv(TEMPLATE_FILE)

    event_map = dict(
        zip(templates["EventId"], templates["EventTemplate"])
    )

    data = traces.merge(
        labels[["BlockId", "Label"]],
        on="BlockId",
        how="inner",
        validate="one_to_one"
    )

    print("Total blocks:", len(data))

    normal_ids = data.loc[data["Label"] == "Normal", "BlockId"]
    anomaly_ids = data.loc[data["Label"] == "Anomaly", "BlockId"]

    normal_train, normal_remaining = train_test_split(
        normal_ids,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    normal_val, normal_test = train_test_split(
        normal_remaining,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    anomaly_val, anomaly_test = train_test_split(
        anomaly_ids,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    split_map = {}

    for block_id in normal_train:
        split_map[block_id] = "train"

    for block_id in normal_val:
        split_map[block_id] = "validation"

    for block_id in normal_test:
        split_map[block_id] = "test"

    for block_id in anomaly_val:
        split_map[block_id] = "validation"

    for block_id in anomaly_test:
        split_map[block_id] = "test"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = {
        "train": OUTPUT_DIR / "train.jsonl",
        "validation": OUTPUT_DIR / "validation.jsonl",
        "test": OUTPUT_DIR / "test.jsonl"
    }

    counts = {name: 0 for name in output_files}

    print("Converting event sequences into paragraphs...")

    writers = {
        name: path.open("w", encoding="utf-8")
        for name, path in output_files.items()
    }

    try:
        for row in data.itertuples(index=False):
            block_id = row.BlockId
            label = row.Label
            split = split_map[block_id]

            event_ids = [
                event.strip()
                for event in row.Features.strip("[]").split(",")
            ]

            event_texts = [event_map[event] for event in event_ids]

            for chunk_index, start in enumerate(
                range(0, len(event_texts), EVENTS_PER_CHUNK)
            ):
                chunk = event_texts[
                    start:start + EVENTS_PER_CHUNK
                ]

                record = {
                    "block_id": block_id,
                    "label": label,
                    "split": split,
                    "chunk_index": chunk_index,
                    "event_ids": event_ids[
                        start:start + EVENTS_PER_CHUNK
                    ],
                    "text": " ".join(chunk)
                }

                writers[split].write(
                    json.dumps(record) + "\n"
                )

                counts[split] += 1

    finally:
        for writer in writers.values():
            writer.close()

    print("\nPreparation completed.")

    for split, count in counts.items():
        print(f"{split}: {count} paragraphs")
        print(f"Saved to: {output_files[split]}")


if __name__ == "__main__":
    main()

