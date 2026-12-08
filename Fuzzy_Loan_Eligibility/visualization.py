
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. LOAD EVALUATION DATA
# ==========================================

DATASET_PATH = "outputs/evaluation_results.csv"

df = pd.read_csv(DATASET_PATH)

os.makedirs("outputs", exist_ok=True)

print("Evaluation Dataset Loaded Successfully!")
print("Total Records:", len(df))

sns.set_theme(style="whitegrid")


# ==========================================
# 2. ELIGIBILITY CATEGORY DISTRIBUTION
# ==========================================

category_counts = df["eligibility_category"].value_counts()

plt.figure(figsize=(8, 5))

category_counts.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Loan Eligibility Category Distribution")
plt.xlabel("Eligibility Category")
plt.ylabel("Number of Applicants")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "outputs/category_distribution.png",
    dpi=300
)

plt.close()

print("Category Distribution Graph Generated!")


# ==========================================
# 3. ELIGIBILITY SCORE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["eligibility_score"],
    bins=20,
    kde=True
)

plt.title("Eligibility Score Distribution")
plt.xlabel("Eligibility Score")
plt.ylabel("Number of Applicants")

plt.tight_layout()

plt.savefig(
    "outputs/score_distribution.png",
    dpi=300
)

plt.close()

print("Score Distribution Graph Generated!")


# ==========================================
# 4. CONFUSION MATRIX HEATMAP
# ==========================================

evaluation_df = df[
    df["predicted_status"].isin(
        ["Approved", "Rejected"]
    )
].copy()

y_true = evaluation_df["loan_status"]
y_pred = evaluation_df["predicted_status"]

labels = ["Rejected", "Approved"]

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Status")
plt.ylabel("Actual Status")

plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion Matrix Graph Generated!")


# ==========================================
# 5. ACTUAL VS PREDICTED LOAN STATUS
# ==========================================

comparison = pd.DataFrame({
    "Actual Status": y_true.value_counts(),
    "Predicted Status": y_pred.value_counts()
}).fillna(0)

comparison = comparison.reindex(
    ["Approved", "Rejected"]
)

comparison.plot(
    kind="bar",
    figsize=(8, 5),
    edgecolor="black"
)

plt.title("Actual vs Predicted Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.xticks(rotation=0)
plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/actual_vs_predicted.png",
    dpi=300
)

plt.close()

print("Actual vs Predicted Graph Generated!")


# ==========================================
# 6. PERFORMANCE METRICS
# ==========================================

if len(evaluation_df) > 0:

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label="Approved",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label="Approved",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label="Approved",
        zero_division=0
    )

    metrics = {
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    }

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        metrics.keys(),
        metrics.values(),
        edgecolor="black"
    )

    plt.title("Fuzzy System Performance Metrics")
    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 110)

    for bar, value in zip(bars, metrics.values()):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        "outputs/performance_metrics.png",
        dpi=300
    )

    plt.close()

    print("Performance Metrics Graph Generated!")


# ==========================================
# 7. COMPLETION
# ==========================================

print("\nALL VISUALIZATIONS GENERATED SUCCESSFULLY!")

print("\nGenerated Files:")

graph_files = [
    "category_distribution.png",
    "score_distribution.png",
    "confusion_matrix.png",
    "actual_vs_predicted.png",
    "performance_metrics.png"
]

for file_name in graph_files:

    print("outputs/" + file_name)

print("\nVISUALIZATION COMPLETED!")
