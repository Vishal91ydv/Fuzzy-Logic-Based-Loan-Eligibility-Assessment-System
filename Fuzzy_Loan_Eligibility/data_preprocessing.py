
import pandas as pd
import os


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

DATASET_PATH = "dataset/loan_approval_dataset.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!")


# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove duplicate records
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()

print("\nDuplicate Records Removed:", duplicate_count)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# STEP 3: FEATURE ENGINEERING
# ==========================================

# Calculate Total Assets
df["total_assets"] = (
    df["residential_assets_value"]
    + df["commercial_assets_value"]
    + df["luxury_assets_value"]
    + df["bank_asset_value"]
)

print("\nTotal Assets Feature Created Successfully!")


# ==========================================
# STEP 4: DATASET INFORMATION
# ==========================================

print("\n========== DATASET INFORMATION ==========")

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# STEP 5: LOAN STATUS DISTRIBUTION
# ==========================================

print("\nActual Loan Status Distribution:")
print(df["loan_status"].value_counts())


# ==========================================
# STEP 6: INPUT PARAMETER STATISTICS
# ==========================================

input_columns = [
    "income_annum",
    "cibil_score",
    "loan_amount",
    "total_assets"
]

print("\nFuzzy Input Parameter Statistics:")
print(df[input_columns].describe().round(2))


# ==========================================
# STEP 7: PERCENTILE ANALYSIS
# ==========================================

print("\nInput Parameter Percentiles:")

print(
    df[input_columns]
    .quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    .round(2)
)


# ==========================================
# STEP 8: SAVE PROCESSED DATASET
# ==========================================

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/processed_loan_dataset.csv"

df.to_csv(output_path, index=False)

print("\nProcessed Dataset Saved Successfully!")
print("File Location:", output_path)

print("\nDATA PREPROCESSING COMPLETED!")
