
from pathlib import Path
import json
import random

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models" / "logfit_msp_pilot"
TEMPLATE_FILE = ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed" / "HDFS.log_templates.csv"
VALIDATION_FILE = ROOT / "data" / "processed" / "hdfs" / "validation.jsonl"

OUTPUT_FILE = ROOT / "data" / "processed" / "hdfs" / "msp_full_validation_scores.csv"

BLOCKS_PER_LABEL = 2000
TOP_K = 5
RANDOM_SEED = 42
MAX_LENGTH = 512


# --------------------------------------------------
# 2. Load model
# --------------------------------------------------

print("Loading MSP model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("Device:", device)


# --------------------------------------------------
# 3. Load event templates
# --------------------------------------------------

print("Loading event templates...")

template_df = pd.read_csv(TEMPLATE_FILE)

event_templates = dict(
    zip(
        template_df["EventId"].astype(str),
        template_df["EventTemplate"].astype(str)
    )
)


# --------------------------------------------------
# 4. Select balanced blocks
# --------------------------------------------------

print("Reading validation data...")

records = []

with VALIDATION_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        records.append(json.loads(line))

df = pd.DataFrame(records)

block_labels = (
    df[["block_id", "label"]]
    .drop_duplicates()
)

rng = random.Random(RANDOM_SEED)

normal_blocks = block_labels[
    block_labels["label"] == "Normal"
]["block_id"].tolist()

anomaly_blocks = block_labels[
    block_labels["label"] == "Anomaly"
]["block_id"].tolist()

selected_normal = rng.sample(
    normal_blocks,
    min(BLOCKS_PER_LABEL, len(normal_blocks))
)

selected_anomaly = rng.sample(
    anomaly_blocks,
    min(BLOCKS_PER_LABEL, len(anomaly_blocks))
)

selected_blocks = set(selected_normal + selected_anomaly)

selected_df = df[
    df["block_id"].isin(selected_blocks)
].copy()

print("Selected normal blocks:", len(selected_normal))
print("Selected anomaly blocks:", len(selected_anomaly))
print("Total selected blocks:", len(selected_blocks))
print("Total selected chunks:", len(selected_df))


# --------------------------------------------------
# 5. MSP scoring function
# --------------------------------------------------

def score_paragraph(event_ids, seed):

    local_rng = random.Random(seed)

    content_ids = []
    content_labels = []
    event_positions = []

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
            event_positions.append(list(range(start, end)))

        content_ids.append(tokenizer.sep_token_id)
        content_labels.append(-100)

    if not event_positions:
        return None

    selected_count = max(
        1,
        round(len(event_positions) * 0.5)
    )

    selected_events = local_rng.sample(
        event_positions,
        min(selected_count, len(event_positions))
    )

    prediction_positions = []

    for positions in selected_events:

        mask_count = max(
            1,
            round(len(positions) * 0.8)
        )

        selected_positions = local_rng.sample(
            positions,
            min(mask_count, len(positions))
        )

        for position in selected_positions:

            original_token = content_ids[position]

            content_labels[position] = original_token
            content_ids[position] = tokenizer.mask_token_id

            prediction_positions.append(position)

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

    if len(input_ids) > MAX_LENGTH:
        return None

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.ones_like(input_tensor)

    with torch.no_grad():
        logits = model(
            input_ids=input_tensor,
            attention_mask=attention_mask
        ).logits[0]

    correct = 0

    for position in prediction_positions:

        model_position = position + 1
        true_token = labels[model_position]

        top_predictions = torch.topk(
            logits[model_position],
            k=TOP_K
        ).indices

        if true_token in top_predictions:
            correct += 1

    if not prediction_positions:
        return None

    return correct / len(prediction_positions)


# --------------------------------------------------
# 6. Score all selected chunks
# --------------------------------------------------

print("\nStarting validation scoring...")

chunk_results = []

for index, row in enumerate(
    selected_df.itertuples(index=False),
    start=1
):

    score = score_paragraph(
        row.event_ids,
        RANDOM_SEED + index
    )

    if score is None:
        continue

    chunk_results.append({
        "block_id": row.block_id,
        "label": row.label,
        "chunk_index": row.chunk_index,
        "top5_accuracy": score
    })

    if index % 500 == 0:
        print(f"Processed {index}/{len(selected_df)} chunks")


# --------------------------------------------------
# 7. Aggregate scores by block
# --------------------------------------------------

print("\nAggregating scores by block...")

chunk_df = pd.DataFrame(chunk_results)

block_scores = (
    chunk_df.groupby(["block_id", "label"], as_index=False)
    .agg(
        block_score=("top5_accuracy", "mean"),
        total_chunks=("chunk_index", "count")
    )
)


# --------------------------------------------------
# 8. Save block-level scores
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

block_scores.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nVALIDATION RESULTS")
print("------------------")

summary = (
    block_scores.groupby("label")["block_score"]
    .agg(["count", "mean", "median", "min", "max"])
)

print(summary.to_string())

print("\nTotal blocks scored:", len(block_scores))
print("Results saved to:", OUTPUT_FILE)

print("\nValidation scoring completed.")
