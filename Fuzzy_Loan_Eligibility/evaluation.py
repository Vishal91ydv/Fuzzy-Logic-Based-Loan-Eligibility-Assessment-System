
import pandas as pd
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from fuzzy_system import predict_eligibility


# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

DATASET_PATH = "outputs/processed_loan_dataset.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!")
print("Total Records:", len(df))


# ==========================================
# 2. PREDICTION FOR EVERY APPLICANT
# ==========================================

predictions = []

print("\nRunning Fuzzy Predictions...")

for index, row in df.iterrows():

    result = predict_eligibility(
        income_annum=row["income_annum"],
        cibil_score=row["cibil_score"],
        loan_amount=row["loan_amount"],
        total_assets=row["total_assets"]
    )

    score = result["eligibility_score"]
    category = result["category"]

    # Convert fuzzy category into evaluation label
    if category == "High Eligibility":
        predicted_status = "Approved"

    elif category == "Low Eligibility":
        predicted_status = "Rejected"

    else:
        predicted_status = "Needs Further Review"

    predictions.append({
        "eligibility_score": score,
        "eligibility_category": category,
        "predicted_status": predicted_status
    })

    if (index + 1) % 500 == 0:
        print(f"Processed {index + 1} records...")


# Add predictions to dataset
prediction_df = pd.DataFrame(predictions)

df = pd.concat(
    [df.reset_index(drop=True), prediction_df],
    axis=1
)

print("\nAll Fuzzy Predictions Completed!")


# ==========================================
# 3. PREPARE EVALUATION DATA
# ==========================================

df["loan_status"] = (
    df["loan_status"]
    .astype(str)
    .str.strip()
)

# Only High and Low predictions are definitive.
# Medium predictions are kept for further review.

evaluation_df = df[
    df["predicted_status"].isin(["Approved", "Rejected"])
].copy()

total_records = len(df)
review_count = (
    df["predicted_status"] == "Needs Further Review"
).sum()

evaluated_records = len(evaluation_df)

coverage = (
    evaluated_records / total_records
) * 100 if total_records else 0


# ==========================================
# 4. CALCULATE PERFORMANCE METRICS
# ==========================================

if evaluated_records > 0:

    y_true = evaluation_df["loan_status"]
    y_pred = evaluation_df["predicted_status"]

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

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=["Rejected", "Approved"]
    )

else:

    accuracy = 0
    precision = 0
    recall = 0
    f1 = 0

    matrix = [[0, 0], [0, 0]]


# ==========================================
# 5. DISPLAY EVALUATION RESULTS
# ==========================================

print("\n" + "=" * 55)
print("FUZZY LOAN ELIGIBILITY SYSTEM - EVALUATION")
print("=" * 55)

print("\nDATASET SUMMARY")
print("-" * 40)

print("Total Applicants:", total_records)
print("Definitive Predictions:", evaluated_records)
print("Needs Further Review:", review_count)

print(f"Coverage: {coverage:.2f}%")

print("\nPERFORMANCE METRICS")
print("-" * 40)

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")


# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

print("\nCONFUSION MATRIX")
print("-" * 40)

print("Labels: Rejected, Approved")
print(matrix)

if evaluated_records > 0:

    print("\nCLASSIFICATION REPORT")
    print("-" * 40)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=["Rejected", "Approved"],
            zero_division=0
        )
    )


# ==========================================
# 7. CATEGORY DISTRIBUTION
# ==========================================

print("\nPREDICTED CATEGORY DISTRIBUTION")
print("-" * 40)

print(
    df["eligibility_category"]
    .value_counts()
)


# ==========================================
# 8. SAVE EVALUATION RESULTS
# ==========================================

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/evaluation_results.csv"

df.to_csv(output_path, index=False)

print("\nEvaluation Results Saved Successfully!")
print("File Location:", output_path)


# ==========================================
# 9. SAVE METRICS SUMMARY
# ==========================================

summary_path = "outputs/evaluation_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("FUZZY LOAN ELIGIBILITY EVALUATION\n")
    file.write("=" * 45 + "\n")

    file.write(f"Total Applicants: {total_records}\n")
    file.write(f"Definitive Predictions: {evaluated_records}\n")
    file.write(f"Needs Further Review: {review_count}\n")
    file.write(f"Coverage: {coverage:.2f}%\n\n")

    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Precision: {precision * 100:.2f}%\n")
    file.write(f"Recall: {recall * 100:.2f}%\n")
    file.write(f"F1 Score: {f1 * 100:.2f}%\n")

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))


print("Evaluation Summary Saved Successfully!")
print("File Location:", summary_path)


# ==========================================
# 10. EVALUATION NOTE
# ==========================================

print("\nIMPORTANT EVALUATION NOTE")
print("-" * 40)

print(
    "Metrics are calculated only on definitive "
    "High and Low predictions."
)

print(
    "Needs Further Review cases are excluded "
    "from binary performance metrics."
)

print(
    "This is a descriptive evaluation on the "
    "available dataset, not independent test-set validation."
)

print("\nEVALUATION COMPLETED!")
