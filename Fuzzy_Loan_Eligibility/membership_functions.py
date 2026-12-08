
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)


# ==========================================
# 1. INPUT UNIVERSES
# ==========================================

income = np.arange(0, 10000001, 10000)
cibil = np.arange(300, 901, 1)
loan_amount = np.arange(0, 40000001, 10000)
total_assets = np.arange(0, 100000001, 10000)


# ==========================================
# 2. OUTPUT UNIVERSE
# ==========================================

eligibility_score = np.arange(0, 101, 1)


# ==========================================
# 3. INCOME MEMBERSHIP FUNCTIONS
# ==========================================

income_low = fuzz.trapmf(
    income, [0, 0, 2700000, 5100000]
)

income_medium = fuzz.trimf(
    income, [2700000, 5100000, 7500000]
)

income_high = fuzz.trapmf(
    income, [5100000, 7500000, 10000000, 10000000]
)


# ==========================================
# 4. CIBIL SCORE MEMBERSHIP FUNCTIONS
# ==========================================

cibil_poor = fuzz.trapmf(
    cibil, [300, 300, 450, 550]
)

cibil_average = fuzz.trimf(
    cibil, [450, 600, 750]
)

cibil_good = fuzz.trapmf(
    cibil, [650, 750, 900, 900]
)


# ==========================================
# 5. LOAN AMOUNT MEMBERSHIP FUNCTIONS
# ==========================================

loan_low = fuzz.trapmf(
    loan_amount, [0, 0, 7700000, 14500000]
)

loan_medium = fuzz.trimf(
    loan_amount, [7700000, 14500000, 21500000]
)

loan_high = fuzz.trapmf(
    loan_amount, [14500000, 21500000, 40000000, 40000000]
)


# ==========================================
# 6. TOTAL ASSETS MEMBERSHIP FUNCTIONS
# ==========================================

assets_low = fuzz.trapmf(
    total_assets, [0, 0, 16300000, 31500000]
)

assets_medium = fuzz.trimf(
    total_assets, [16300000, 31500000, 47200000]
)

assets_high = fuzz.trapmf(
    total_assets, [31500000, 47200000, 100000000, 100000000]
)


# ==========================================
# 7. ELIGIBILITY SCORE MEMBERSHIP FUNCTIONS
# ==========================================

score_low = fuzz.trapmf(
    eligibility_score, [0, 0, 30, 50]
)

score_medium = fuzz.trimf(
    eligibility_score, [30, 50, 70]
)

score_high = fuzz.trapmf(
    eligibility_score, [50, 70, 100, 100]
)


# ==========================================
# 8. MEMBERSHIP FUNCTION VISUALIZATION
# ==========================================

def plot_membership_functions():

    # Income
    plt.figure(figsize=(8, 5))
    plt.plot(income, income_low, label="Low")
    plt.plot(income, income_medium, label="Medium")
    plt.plot(income, income_high, label="High")
    plt.title("Income Membership Functions")
    plt.xlabel("Annual Income (INR)")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/income_membership.png")
    plt.close()

    # CIBIL
    plt.figure(figsize=(8, 5))
    plt.plot(cibil, cibil_poor, label="Poor")
    plt.plot(cibil, cibil_average, label="Average")
    plt.plot(cibil, cibil_good, label="Good")
    plt.title("CIBIL Score Membership Functions")
    plt.xlabel("CIBIL Score")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/cibil_membership.png")
    plt.close()

    # Loan Amount
    plt.figure(figsize=(8, 5))
    plt.plot(loan_amount, loan_low, label="Low")
    plt.plot(loan_amount, loan_medium, label="Medium")
    plt.plot(loan_amount, loan_high, label="High")
    plt.title("Loan Amount Membership Functions")
    plt.xlabel("Loan Amount (INR)")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/loan_membership.png")
    plt.close()

    # Total Assets
    plt.figure(figsize=(8, 5))
    plt.plot(total_assets, assets_low, label="Low")
    plt.plot(total_assets, assets_medium, label="Medium")
    plt.plot(total_assets, assets_high, label="High")
    plt.title("Total Assets Membership Functions")
    plt.xlabel("Total Assets (INR)")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/assets_membership.png")
    plt.close()

    # Eligibility Score
    plt.figure(figsize=(8, 5))
    plt.plot(eligibility_score, score_low, label="Low")
    plt.plot(eligibility_score, score_medium, label="Medium")
    plt.plot(eligibility_score, score_high, label="High")
    plt.title("Eligibility Score Membership Functions")
    plt.xlabel("Eligibility Score")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/eligibility_membership.png")
    plt.close()

    print("All Membership Function Graphs Generated Successfully!")


if __name__ == "__main__":
    plot_membership_functions()