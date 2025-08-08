import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Load the test anomaly scores with labels
csv_path = "/Users/pzhang/DashcamAnomaly/test_anomaly_scores.csv"
df = pd.read_csv(csv_path)

# Drop rows with missing labels
df = df.dropna(subset=['label'])
y_true = df['label'].astype(int).values
y_scores = df['anomaly_score'].values

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# Compute Youden's J statistic
j_scores = tpr - fpr
j_best_idx = np.argmax(j_scores)
j_best_threshold = thresholds[j_best_idx]
j_best_score = j_scores[j_best_idx]

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})")
plt.scatter(fpr[j_best_idx], tpr[j_best_idx], color='red', label=f"Best J threshold = {j_best_threshold:.4f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve with Youden's J Statistic")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

roc_auc, j_best_threshold, j_best_score
