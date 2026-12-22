
import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models" / "logfit_roberta"
OUTPUT_DIR = ROOT / "models" / "logfit_msp_pilot"
TRAIN_FILE = ROOT / "data" / "processed" / "hdfs" / "train.jsonl"
TEMPLATE_FILE = (
    ROOT / "data" / "raw" / "HDFS_v1"
    / "preprocessed" / "HDFS.log_templates.csv"
)

MAX_PARAGRAPHS = 100
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 5e-5
SENTENCE_MASK_RATIO = 0.5
TOKEN_MASK_RATIO = 0.8
MAX_LENGTH = 512
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


def load_templates():
    templates = {}

    with TEMPLATE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            templates[row["EventId"]] = row["EventTemplate"]

    return templates


class HDFSMspDataset(Dataset):
    def __init__(self, records, templates, tokenizer):
        self.records = records
        self.templates = templates
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        event_ids = record["event_ids"]

        event_tokens = []

        for event_id in event_ids:
            text = self.templates[event_id]
            tokens = self.tokenizer(
                text,
                add_special_tokens=False
            )["input_ids"]
            event_tokens.append(tokens)

        selected_count = max(
            1,
            round(len(event_tokens) * SENTENCE_MASK_RATIO)
        )

        selected_events = set(
            random.sample(range(len(event_tokens)), selected_count)
        )

        content_ids = []
        content_labels = []

        for event_index, tokens in enumerate(event_tokens):
            for token in tokens:
                if event_index in selected_events:
                    content_ids.append(self.tokenizer.mask_token_id)
                    content_labels.append(token)
                else:
                    content_ids.append(token)
                    content_labels.append(-100)

            # Preserve the boundary between HDFS events.
            content_ids.append(self.tokenizer.sep_token_id)
            content_labels.append(-100)

        # Apply the 80% token masking ratio within selected events.
        for event_index in selected_events:
            positions = []
            position = 0

            for previous_index in range(event_index):
                position += len(event_tokens[previous_index]) + 1

            positions = list(
                range(position, position + len(event_tokens[event_index]))
            )

            if not positions:
                continue

            mask_count = max(
                1,
                round(len(positions) * TOKEN_MASK_RATIO)
            )

            kept_positions = set(
                random.sample(
                    positions,
                    min(mask_count, len(positions))
                )
            )

            for pos in positions:
                if pos not in kept_positions:
                    content_ids[pos] = content_ids[pos] if content_labels[pos] == -100 else content_labels[pos]
                    content_labels[pos] = -100

        # Add RoBERTa beginning and ending tokens.
        input_ids = [
    self.tokenizer.bos_token_id,
    *content_ids,
    self.tokenizer.eos_token_id
]

        labels = [-100] + content_labels + [-100]

        if len(input_ids) > MAX_LENGTH:
            raise ValueError(
                f"Input exceeds {MAX_LENGTH} tokens: {len(input_ids)}"
            )

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels
        }


def collate_batch(batch, pad_token_id):
    max_len = max(len(item["input_ids"]) for item in batch)

    input_ids = []
    attention_masks = []
    labels = []

    for item in batch:
        padding = max_len - len(item["input_ids"])

        input_ids.append(
            item["input_ids"] + [pad_token_id] * padding
        )
        attention_masks.append(
            item["attention_mask"] + [0] * padding
        )
        labels.append(
            item["labels"] + [-100] * padding
        )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }


def main():
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR)

    device = torch.device("cpu")
    model.to(device)

    print("Loading HDFS event templates...")
    templates = load_templates()

    print("Loading normal training paragraphs...")
    records = []

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if record["label"] == "Normal":
                records.append(record)

            if len(records) >= MAX_PARAGRAPHS:
                break

    if not records:
        raise ValueError("No normal training paragraphs found.")

    dataset = HDFSMspDataset(records, templates, tokenizer)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(
            batch, tokenizer.pad_token_id
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(f"Training paragraphs: {len(dataset)}")
    print(f"Device: {device}")
    print("Starting pilot training...")

    model.train()
    total_loss = 0.0

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for step, batch in enumerate(loader, start=1):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()

            epoch_loss += loss.item()

            if step % 10 == 0:
                print(
                    f"Epoch {epoch + 1}, "
                    f"Batch {step}/{len(loader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = epoch_loss / len(loader)
        total_loss += average_loss

        print(
            f"Epoch {epoch + 1} completed. "
            f"Average loss: {average_loss:.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nPilot training completed.")
    print(f"Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
