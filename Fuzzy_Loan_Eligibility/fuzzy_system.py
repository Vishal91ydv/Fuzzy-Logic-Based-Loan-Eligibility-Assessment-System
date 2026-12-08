
import numpy as np
import skfuzzy as fuzz
from itertools import product

import membership_functions as mf


# ==========================================
# 1. INPUT MEMBERSHIP FUNCTIONS
# ==========================================

INPUT_TERMS = {
    "income_annum": {
        "universe": mf.income,
        "Low": mf.income_low,
        "Medium": mf.income_medium,
        "High": mf.income_high
    },

    "cibil_score": {
        "universe": mf.cibil,
        "Poor": mf.cibil_poor,
        "Average": mf.cibil_average,
        "Good": mf.cibil_good
    },

    "loan_amount": {
        "universe": mf.loan_amount,
        "Low": mf.loan_low,
        "Medium": mf.loan_medium,
        "High": mf.loan_high
    },

    "total_assets": {
        "universe": mf.total_assets,
        "Low": mf.assets_low,
        "Medium": mf.assets_medium,
        "High": mf.assets_high
    }
}


# ==========================================
# 2. OUTPUT MEMBERSHIP FUNCTIONS
# ==========================================

OUTPUT_TERMS = {
    "Low": mf.score_low,
    "Medium": mf.score_medium,
    "High": mf.score_high
}

OUTPUT_UNIVERSE = mf.eligibility_score


# ==========================================
# 3. FUZZY RULE BASE
# ==========================================

# Category importance:
# CIBIL  = 3
# Income = 2
# Assets = 1
# Loan   = 2 (higher loan amount means more risk)

TERM_VALUES = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Low": 0,
    "Medium": 1,
    "High": 2
}


def generate_fuzzy_rules():

    terms = [
        ["Low", "Medium", "High"],
        ["Poor", "Average", "Good"],
        ["Low", "Medium", "High"],
        ["Low", "Medium", "High"]
    ]

    rules = []

    for income_term, cibil_term, loan_term, assets_term in product(*terms):

        income_value = TERM_VALUES[income_term]
        cibil_value = TERM_VALUES[cibil_term]
        loan_value = TERM_VALUES[loan_term]
        assets_value = TERM_VALUES[assets_term]

        # Higher CIBIL and income improve eligibility.
        # Higher loan amount increases risk.
        rule_score = (
            2 * income_value
            + 3 * cibil_value
            + assets_value
            + 2 * (2 - loan_value)
        )

        if rule_score <= 4:
            output_term = "Low"

        elif rule_score <= 9:
            output_term = "Medium"

        else:
            output_term = "High"

        rules.append({
            "income": income_term,
            "cibil": cibil_term,
            "loan": loan_term,
            "assets": assets_term,
            "output": output_term
        })

    return rules


FUZZY_RULES = generate_fuzzy_rules()


# ==========================================
# 4. INPUT MEMBERSHIP CALCULATION
# ==========================================

def calculate_memberships(inputs):

    memberships = {}

    for input_name, input_value in inputs.items():

        parameter = INPUT_TERMS[input_name]

        universe = parameter["universe"]

        value = float(input_value)

        if not np.isfinite(value):
            raise ValueError(
                f"{input_name} must be a valid number."
            )

        # Keep values within the defined universe.
        value = np.clip(value, universe[0], universe[-1])

        memberships[input_name] = {}

        for term_name, membership_function in parameter.items():

            if term_name == "universe":
                continue

            degree = fuzz.interp_membership(
                universe,
                membership_function,
                value
            )

            memberships[input_name][term_name] = float(degree)

    return memberships


# ==========================================
# 5. MAMDANI FUZZY INFERENCE
# ==========================================

def predict_eligibility(
    income_annum,
    cibil_score,
    loan_amount,
    total_assets
):

    inputs = {
        "income_annum": income_annum,
        "cibil_score": cibil_score,
        "loan_amount": loan_amount,
        "total_assets": total_assets
    }

    # Calculate membership degrees
    memberships = calculate_memberships(inputs)

    # Initialize output aggregation
    aggregated_output = np.zeros_like(
        OUTPUT_UNIVERSE,
        dtype=float
    )

    activated_rules = []

    # Evaluate all 81 rules
    for rule_number, rule in enumerate(FUZZY_RULES, start=1):

        # AND operator: minimum
        firing_strength = min(
            memberships["income_annum"][rule["income"]],
            memberships["cibil_score"][rule["cibil"]],
            memberships["loan_amount"][rule["loan"]],
            memberships["total_assets"][rule["assets"]]
        )

        # Ignore rules with zero firing strength
        if firing_strength <= 0:
            continue

        # Select consequent membership function
        output_function = OUTPUT_TERMS[rule["output"]]

        # Mamdani implication: clipping
        clipped_output = np.fmin(
            firing_strength,
            output_function
        )

        # Aggregation: maximum
        aggregated_output = np.fmax(
            aggregated_output,
            clipped_output
        )

        activated_rules.append({
            "rule_number": rule_number,
            "rule": rule,
            "firing_strength": float(firing_strength)
        })

    # ======================================
    # 6. CENTROID DEFUZZIFICATION
    # ======================================

    if np.max(aggregated_output) == 0:
        raise RuntimeError(
            "No fuzzy rule was activated. "
            "Unable to calculate eligibility score."
        )

    eligibility_score = fuzz.defuzz(
        OUTPUT_UNIVERSE,
        aggregated_output,
        "centroid"
    )

    eligibility_score = round(
        float(eligibility_score), 2
    )

    # ======================================
    # 7. FINAL ELIGIBILITY CATEGORY
    # ======================================

    if eligibility_score < 40:
        category = "Low Eligibility"

    elif eligibility_score < 70:
        category = "Needs Further Review"

    else:
        category = "High Eligibility"

    # ======================================
    # 8. RETURN PREDICTION DETAILS
    # ======================================

    activated_rules.sort(
        key=lambda item: item["firing_strength"],
        reverse=True
    )

    return {
        "eligibility_score": eligibility_score,
        "category": category,
        "input_memberships": memberships,
        "activated_rules": activated_rules,
        "total_rules": len(FUZZY_RULES),
        "activated_rule_count": len(activated_rules)
    }


# ==========================================
# 9. TESTING
# ==========================================

if __name__ == "__main__":

    print("MAMDANI FUZZY LOAN ELIGIBILITY SYSTEM")
    print("=" * 45)

    print("Total Fuzzy Rules:", len(FUZZY_RULES))

    # Sample applicant
    result = predict_eligibility(
        income_annum=5000000,
        cibil_score=750,
        loan_amount=10000000,
        total_assets=30000000
    )

    print("\nSample Applicant Details:")
    print("Income: Rs. 50,00,000")
    print("CIBIL Score: 750")
    print("Loan Amount: Rs. 1,00,00,000")
    print("Total Assets: Rs. 3,00,00,000")

    print("\nPrediction Result:")
    print("Eligibility Score:",
          result["eligibility_score"])

    print("Eligibility Category:",
          result["category"])

    print("\nActivated Rules:",
          result["activated_rule_count"])

    print("\nTop 5 Activated Rules:")

    for item in result["activated_rules"][:5]:

        rule = item["rule"]

        print(
            f"Rule {item['rule_number']}: "
            f"Income={rule['income']}, "
            f"CIBIL={rule['cibil']}, "
            f"Loan={rule['loan']}, "
            f"Assets={rule['assets']} "
            f"-> {rule['output']} "
            f"(Strength: "
            f"{item['firing_strength']:.3f})"
        )

    print("\nFUZZY SYSTEM TEST COMPLETED!")
