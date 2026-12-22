

from pathlib import Path
import json

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
)

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "processed" / "log_paragraphs.jsonl"
BASE_MODEL = ROOT / "models" / "logfit_roberta"
OUTPUT_DIR = ROOT / "models" / "logfit_roberta_finetuned"

EPOCHS = 5
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
MAX_LENGTH = 128


def load_log_sentences():
    sentences = []

    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            for log in record["logs"]:
                if log.strip():
                    sentences.append(log.strip())

    return sentences


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    print("Loading log sentences...")
    sentences = load_log_sentences()
    print(f"Training sentences: {len(sentences)}")

    if len(sentences) < 2:
        raise ValueError("At least two log sentences are required.")

    print("Loading tokenizer and pretrained RoBERTa...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL))
    model = AutoModelForMaskedLM.from_pretrained(str(BASE_MODEL))

    print("Tokenizing logs...")
    encoded = tokenizer(
        sentences,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    dataset = torch.utils.data.TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
    )

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: collator([
            {
                "input_ids": item[0],
                "attention_mask": item[1],
            }
            for item in batch
        ]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print(f"Training device: {device}")
    print("Starting masked language model fine-tuning...")

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for batch in loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Average loss: {average_loss:.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("Fine-tuning completed.")
    print(f"Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

