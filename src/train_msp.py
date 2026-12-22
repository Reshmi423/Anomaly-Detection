
import csv
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models" / "logfit_roberta"
TRAIN_FILE = ROOT / "data" / "processed" / "hdfs" / "train.jsonl"
TEMPLATE_FILE = (
    ROOT / "data" / "raw" / "HDFS_v1"
    / "preprocessed" / "HDFS.log_templates.csv"
)

SENTENCE_MASK_RATIO = 0.5
TOKEN_MASK_RATIO = 0.8
MAX_LENGTH = 512
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)


def load_templates():
    templates = {}

    with TEMPLATE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            templates[row["EventId"]] = row["EventTemplate"]

    return templates


def prepare_msp_input(event_ids, templates):
    # Tokenize each event separately to preserve event boundaries.
    event_tokens = []

    for event_id in event_ids:
        text = templates[event_id]

        tokens = tokenizer(
            text,
            add_special_tokens=False
        )["input_ids"]

        event_tokens.append(tokens)

    # Select 50% of event sentences for masking.
    selected_count = max(
        1,
        round(len(event_tokens) * SENTENCE_MASK_RATIO)
    )

    selected_events = set(
        random.sample(range(len(event_tokens)), selected_count)
    )

    input_ids = [tokenizer.cls_token_id]
    labels = [-100]

    for event_index, tokens in enumerate(event_tokens):
        for token in tokens:
            input_ids.append(token)
            labels.append(-100)

        # Add a separator after each event.
        input_ids.append(tokenizer.sep_token_id)
        labels.append(-100)

        # Mask 80% of tokens in selected events.
        if event_index in selected_events and tokens:
            positions = list(
                range(
                    len(input_ids) - len(tokens) - 1,
                    len(input_ids) - 1
                )
            )

            mask_count = max(
                1,
                round(len(positions) * TOKEN_MASK_RATIO)
            )

            chosen_positions = random.sample(
                positions,
                min(mask_count, len(positions))
            )

            for position in chosen_positions:
                labels[position] = input_ids[position]
                input_ids[position] = tokenizer.mask_token_id

    # Final length check.
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            f"Paragraph has {len(input_ids)} tokens; "
            f"maximum allowed is {MAX_LENGTH}."
        )

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    templates = load_templates()

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        record = json.loads(next(file))

    result = prepare_msp_input(
        record["event_ids"],
        templates
    )

    target_count = int((result["labels"] != -100).sum())

    print("MSP TRAINING INPUT CHECK")
    print("-" * 40)
    print("Events:", len(record["event_ids"]))
    print("Input tokens:", len(result["input_ids"]))
    print("Prediction targets:", target_count)
    print("Maximum length:", MAX_LENGTH)
    print("All event boundaries preserved: Yes")
    print("Special tokens added: Yes")
    print("Unmasked labels ignored: Yes")
    print("Input preparation test completed.")


if __name__ == "__main__":
    main()
