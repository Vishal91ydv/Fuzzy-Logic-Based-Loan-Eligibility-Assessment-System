
from fuzzy_system import predict_eligibility


# ==========================================
# 1. FACTOR INTERPRETATION
# ==========================================

FACTOR_DETAILS = {
    "income_annum": {
        "Low": (
            "Negative",
            "Annual income is relatively low and may "
            "limit repayment capacity."
        ),
        "Medium": (
            "Neutral",
            "Annual income falls in the medium range."
        ),
        "High": (
            "Positive",
            "Higher annual income can support repayment capacity."
        )
    },

    "cibil_score": {
        "Poor": (
            "Negative",
            "The CIBIL score indicates a weak credit profile."
        ),
        "Average": (
            "Neutral",
            "The CIBIL score falls in the average range."
        ),
        "Good": (
            "Positive",
            "A good CIBIL score indicates a stronger credit profile."
        )
    },

    "loan_amount": {
        "Low": (
            "Positive",
            "The requested loan amount is relatively low."
        ),
        "Medium": (
            "Neutral",
            "The requested loan amount falls in the medium range."
        ),
        "High": (
            "Negative",
            "A higher requested loan amount may increase repayment risk."
        )
    },

    "total_assets": {
        "Low": (
            "Negative",
            "The applicant has relatively low total assets."
        ),
        "Medium": (
            "Neutral",
            "The applicant's total assets fall in the medium range."
        ),
        "High": (
            "Positive",
            "Higher total assets may provide additional financial support."
        )
    }
}


# ==========================================
# 2. IMPROVEMENT SUGGESTIONS
# ==========================================

IMPROVEMENT_SUGGESTIONS = {
    ("income_annum", "Low"):
        "If feasible, improve or maintain a stable and "
        "documented income source.",

    ("cibil_score", "Poor"):
        "Build a stronger credit history through timely "
        "repayments and responsible credit usage.",

    ("loan_amount", "High"):
        "Consider a lower loan amount if it is financially "
        "feasible and meets your actual requirements.",

    ("total_assets", "Low"):
        "Maintain accurate financial and asset records. "
        "Avoid taking unnecessary financial risks."
}


# ==========================================
# 3. GENERATE FACTOR EXPLANATIONS
# ==========================================

def generate_factor_explanations(input_memberships):

    positive_factors = []
    negative_factors = []
    neutral_factors = []

    factor_details = []

    for parameter, membership_values in input_memberships.items():

        # Find the strongest membership category
        dominant_term = max(
            membership_values,
            key=membership_values.get
        )

        degree = membership_values[dominant_term]

        impact, explanation = FACTOR_DETAILS[
            parameter
        ][dominant_term]

        factor = {
            "parameter": parameter,
            "dominant_term": dominant_term,
            "membership_degree": round(degree, 3),
            "impact": impact,
            "explanation": explanation
        }

        factor_details.append(factor)

        if impact == "Positive":
            positive_factors.append(factor)

        elif impact == "Negative":
            negative_factors.append(factor)

        else:
            neutral_factors.append(factor)

    return {
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
        "neutral_factors": neutral_factors,
        "factor_details": factor_details
    }


# ==========================================
# 4. GENERATE FUZZY RULE EXPLANATIONS
# ==========================================

def generate_rule_explanations(activated_rules, limit=5):

    rule_explanations = []

    for item in activated_rules[:limit]:

        rule = item["rule"]

        description = (
            f"If Income is {rule['income']} AND "
            f"CIBIL is {rule['cibil']} AND "
            f"Loan Amount is {rule['loan']} AND "
            f"Total Assets are {rule['assets']}, "
            f"THEN Eligibility is {rule['output']}."
        )

        rule_explanations.append({
            "rule_number": item["rule_number"],
            "description": description,
            "output": rule["output"],
            "firing_strength": round(
                item["firing_strength"], 3
            )
        })

    return rule_explanations


# ==========================================
# 5. GENERATE IMPROVEMENT SUGGESTIONS
# ==========================================

def generate_improvement_suggestions(
    category,
    negative_factors
):

    suggestions = []

    if category != "Needs Further Review":
        return suggestions

    for factor in negative_factors:

        key = (
            factor["parameter"],
            factor["dominant_term"]
        )

        suggestion = IMPROVEMENT_SUGGESTIONS.get(key)

        if suggestion:
            suggestions.append(suggestion)

    if not suggestions:
        suggestions.append(
            "Review the financial details and consider "
            "maintaining a stable repayment capacity."
        )

    return suggestions


# ==========================================
# 6. COMPLETE EXPLANATION FUNCTION
# ==========================================

def generate_explanation(prediction_result):

    category = prediction_result["category"]

    factor_analysis = generate_factor_explanations(
        prediction_result["input_memberships"]
    )

    rule_analysis = generate_rule_explanations(
        prediction_result["activated_rules"]
    )

    suggestions = generate_improvement_suggestions(
        category,
        factor_analysis["negative_factors"]
    )

    return {
        "eligibility_score":
            prediction_result["eligibility_score"],

        "category": category,

        "positive_factors":
            factor_analysis["positive_factors"],

        "negative_factors":
            factor_analysis["negative_factors"],

        "neutral_factors":
            factor_analysis["neutral_factors"],

        "all_factors":
            factor_analysis["factor_details"],

        "activated_rules":
            rule_analysis,

        "activated_rule_count":
            prediction_result["activated_rule_count"],

        "improvement_suggestions":
            suggestions
    }


# ==========================================
# 7. TESTING
# ==========================================

if __name__ == "__main__":

    print("EXPLAINABLE FUZZY LOAN ELIGIBILITY SYSTEM")
    print("=" * 55)

    # Sample applicant
    result = predict_eligibility(
        income_annum=5000000,
        cibil_score=750,
        loan_amount=10000000,
        total_assets=30000000
    )

    explanation = generate_explanation(result)

    print("\nELIGIBILITY RESULT")
    print("-" * 40)

    print("Score:", explanation["eligibility_score"])
    print("Category:", explanation["category"])

    print("\nPOSITIVE FACTORS")
    print("-" * 40)

    for factor in explanation["positive_factors"]:
        print(
            f"{factor['parameter']}: "
            f"{factor['dominant_term']} "
            f"(Membership: {factor['membership_degree']})"
        )
        print("Reason:", factor["explanation"])

    print("\nNEGATIVE FACTORS")
    print("-" * 40)

    for factor in explanation["negative_factors"]:
        print(
            f"{factor['parameter']}: "
            f"{factor['dominant_term']} "
            f"(Membership: {factor['membership_degree']})"
        )
        print("Reason:", factor["explanation"])

    print("\nNEUTRAL FACTORS")
    print("-" * 40)

    for factor in explanation["neutral_factors"]:
        print(
            f"{factor['parameter']}: "
            f"{factor['dominant_term']} "
            f"(Membership: {factor['membership_degree']})"
        )

    print("\nTOP ACTIVATED FUZZY RULES")
    print("-" * 40)

    for rule in explanation["activated_rules"]:
        print(
            f"Rule {rule['rule_number']}: "
            f"{rule['description']}"
        )
        print(
            "Firing Strength:",
            rule["firing_strength"]
        )

    print("\nIMPROVEMENT SUGGESTIONS")
    print("-" * 40)

    if explanation["improvement_suggestions"]:

        for suggestion in explanation["improvement_suggestions"]:
            print("-", suggestion)

    else:
        print("No specific improvement suggestions required.")

    print("\nEXPLANATION GENERATION COMPLETED!")
