
from pathlib import Path
import csv
import json
import random

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForMaskedLM


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models" / "logfit_msp_pilot"
TEMPLATE_FILE = ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed" / "HDFS.log_templates.csv"
VALIDATION_FILE = ROOT / "data" / "processed" / "hdfs" / "validation.jsonl"

OUTPUT_FILE = ROOT / "data" / "processed" / "hdfs" / "msp_validation_pilot_scores.csv"

MAX_PARAGRAPHS = 100
TOP_K = 5
RANDOM_SEED = 42


# --------------------------------------------------
# 2. Load model and tokenizer
# --------------------------------------------------

print("Loading MSP model and tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("Device:", device)


# --------------------------------------------------
# 3. Load HDFS event templates
# --------------------------------------------------

print("Loading HDFS event templates...")

template_df = pd.read_csv(TEMPLATE_FILE)

event_templates = dict(
    zip(
        template_df["EventId"].astype(str),
        template_df["EventTemplate"].astype(str)
    )
)


# --------------------------------------------------
# 4. Score one paragraph using MSP masking
# --------------------------------------------------

def score_paragraph(event_ids, seed):

    rng = random.Random(seed)

    content_ids = []
    content_labels = []

    # Tokenize each event separately
    event_token_positions = []

    for event_id in event_ids:

        template = event_templates.get(str(event_id))

        if template is None:
            continue

        tokens = tokenizer(
            template,
            add_special_tokens=False
        )["input_ids"]

        start = len(content_ids)

        content_ids.extend(tokens)
        content_labels.extend([-100] * len(tokens))

        end = len(content_ids)

        if end > start:
            event_token_positions.append(list(range(start, end)))

        # Preserve event boundary
        content_ids.append(tokenizer.sep_token_id)
        content_labels.append(-100)

    if not event_token_positions:
        return None

    # Select 50% of event sentences
    number_selected = max(
        1,
        round(len(event_token_positions) * 0.5)
    )

    selected_events = rng.sample(
        event_token_positions,
        min(number_selected, len(event_token_positions))
    )

    # Select 80% of tokens within selected events
    prediction_positions = []

    for positions in selected_events:

        if len(positions) == 1:
            selected_positions = positions
        else:
            number_masked = max(
                1,
                round(len(positions) * 0.8)
            )

            selected_positions = rng.sample(
                positions,
                min(number_masked, len(positions))
            )

        for position in selected_positions:
            original_token = content_ids[position]

            content_labels[position] = original_token
            content_ids[position] = tokenizer.mask_token_id

            prediction_positions.append(position)

    # Add RoBERTa special tokens
    input_ids = [
        tokenizer.bos_token_id,
        *content_ids,
        tokenizer.eos_token_id
    ]

    labels = [
        -100,
        *content_labels,
        -100
    ]

    if len(input_ids) > 512:
        return None

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.ones_like(input_tensor)

    with torch.no_grad():
        outputs = model(
            input_ids=input_tensor,
            attention_mask=attention_mask
        )

    logits = outputs.logits[0]

    correct = 0
    total = 0

    # Evaluate whether the original token is in top-k
    for position in prediction_positions:

        model_position = position + 1  # BOS token offset

        true_token = labels[model_position]

        top_predictions = torch.topk(
            logits[model_position],
            k=TOP_K
        ).indices

        if true_token in top_predictions:
            correct += 1

        total += 1

    if total == 0:
        return None

    return correct / total


# --------------------------------------------------
# 5. Score first 100 validation paragraphs
# --------------------------------------------------

print("Reading validation paragraphs...")

results = []

with VALIDATION_FILE.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file):

        if len(results) >= MAX_PARAGRAPHS:
            break

        record = json.loads(line)

        score = score_paragraph(
            record["event_ids"],
            RANDOM_SEED + line_number
        )

        if score is None:
            continue

        results.append({
            "block_id": record["block_id"],
            "label": record["label"],
            "chunk_index": record["chunk_index"],
            "top5_accuracy": score
        })

        if len(results) % 10 == 0:
            print(f"Scored {len(results)} paragraphs...")


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT_FILE.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "block_id",
            "label",
            "chunk_index",
            "top5_accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("\nMSP validation pilot scoring completed.")
print("Paragraphs scored:", len(results))
print("Results saved to:", OUTPUT_FILE)

if results:
    average_score = sum(
        row["top5_accuracy"] for row in results
    ) / len(results)

    print(f"Average top-5 accuracy: {average_score:.4f}")
