
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "processed" / "hdfs"
    / "msp_validation_pilot_scores.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "hdfs"
    / "msp_block_level_analysis.csv"
)

print("Loading MSP validation scores...")

df = pd.read_csv(INPUT_FILE)

# Aggregate chunk scores into one score per HDFS block
block_scores = (
    df.groupby(["block_id", "label"], as_index=False)
    .agg(
        block_score=("top5_accuracy", "mean"),
        total_chunks=("chunk_index", "count")
    )
)

# Display category statistics
print("\nBLOCK-LEVEL SUMMARY")
print("-------------------")

summary = (
    block_scores.groupby("label")["block_score"]
    .agg(["count", "mean", "median", "min", "max"])
)

print(summary.to_string())

# Compare normal and anomaly scores
print("\nSCORE INTERPRETATION")
print("--------------------")

normal = block_scores[
    block_scores["label"] == "Normal"
]["block_score"]

anomaly = block_scores[
    block_scores["label"] == "Anomaly"
]["block_score"]

if len(normal) > 0 and len(anomaly) > 0:

    difference = normal.mean() - anomaly.mean()

    print(f"Normal average score:  {normal.mean():.4f}")
    print(f"Anomaly average score: {anomaly.mean():.4f}")
    print(f"Difference:            {difference:.4f}")

else:
    print("Both labels are not present in this sample.")

# Save block-level results
block_scores.to_csv(OUTPUT_FILE, index=False)

print("\nBLOCK-LEVEL RESULTS SAVED")
print(OUTPUT_FILE)

print("\nTotal unique blocks:", len(block_scores))
print("Analysis completed.")
