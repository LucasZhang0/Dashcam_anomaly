import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

# Path to the CSV file from your test
CSV_PATH = "/Users/pzhang/DashcamAnomaly/vae_test_scores2.csv"

# Load the CSV
df = pd.read_csv(CSV_PATH)

# Filter out any rows without labels (if they exist)
df = df.dropna(subset=["label"])

# Extract anomaly scores and ground-truth labels
scores = df["anomaly_score"].values
labels = df["label"].astype(int).values  # Make sure labels are ints

# Compute AUC
auc = roc_auc_score(labels, scores)

print(f"AUC Score: {auc:.4f}")


CSV_PATH = "/Users/pzhang/DashcamAnomaly/vae_test_scores2.csv"
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["label"])

# Convert to ints
df["label"] = df["label"].astype(int)

# Group by video, average scores & labels
grouped = df.groupby("video_id").agg({
    "anomaly_score": "mean",
    "label": "max"  # assumes video is anomalous if any frame is
}).reset_index()

# Binary prediction using median threshold
threshold = grouped["anomaly_score"].median()
grouped["pred"] = (grouped["anomaly_score"] > threshold).astype(int)

# Accuracy and AUC
acc = accuracy_score(grouped["label"], grouped["pred"])
auc = roc_auc_score(grouped["label"], grouped["anomaly_score"])

print(f"Video-Level Accuracy: {acc:.4f}")
print(f"Video-Level AUC: {auc:.4f}")

threshold = df["anomaly_score"].median()
df["pred"] = (df["anomaly_score"] > threshold).astype(int)

frame_acc = accuracy_score(df["label"], df["pred"])
print(f"Frame-Level Accuracy (Median Threshold): {frame_acc:.4f}")

K = 5
video_preds = {}
for vid, group in df.groupby("video_id"):
    topk = group.sort_values("anomaly_score", ascending=False).head(K)
    pred = int(topk["anomaly_score"].mean() > df["anomaly_score"].median())
    label = int(group["label"].max())
    video_preds[vid] = (label, pred)

labels, preds = zip(*video_preds.values())
print(f"Top-K Voting Accuracy: {accuracy_score(labels, preds):.4f}")
