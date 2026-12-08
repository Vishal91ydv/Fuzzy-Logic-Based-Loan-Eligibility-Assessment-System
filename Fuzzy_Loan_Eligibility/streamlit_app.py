import os
import json
from datetime import datetime
import pandas as pd
import streamlit as st

from fuzzy_system import predict_eligibility
from explanation import generate_explanation

from io import BytesIO
from xml.sax.saxutils import escape

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

st.set_page_config(
    page_title="Fuzzy Loan Eligibility System",
    page_icon="🏦",
    layout="wide"
)


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FC;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142D4E, #1E4976);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main headings */
h1, h2, h3 {
    color: #17365D;
    font-weight: 700;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E1E8F0;
    box-shadow: 0 3px 12px rgba(20, 45, 78, 0.06);
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #2563EB;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.55rem 1rem;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #173F8A;
    color: white;
    border: none;
}

/* Input fields */
.stNumberInput input {
    border-radius: 8px;
}

/* Expanders */
[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #DCE5F0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def run_prediction(income, cibil, loan, assets):
    """Run fuzzy inference and generate explanations."""

    result = predict_eligibility(
        income,
        cibil,
        loan,
        assets
    )

    explanation = generate_explanation(result)

    return result, explanation


def show_category(category):
    """Display eligibility category."""

    if category == "High Eligibility":
        st.success("High Eligibility")
    elif category == "Needs Further Review":
        st.warning("Needs Further Review")
    else:
        st.error("Low Eligibility")




def show_factor_section(title, factors):
    """Display factors with readable labels and explanation messages."""

    st.markdown(f"**{title}**")

    if not factors:
        st.caption("No factors in this category.")
        return

    parameter_labels = {
        "income_annum": "Annual Income",
        "cibil_score": "CIBIL Score",
        "loan_amount": "Loan Amount",
        "total_assets": "Total Assets"
    }

    for factor in factors:

        if isinstance(factor, dict):

            parameter = factor.get("parameter", "Factor")

            dominant_term = factor.get("dominant_term", "")

            explanation_message = factor.get(
                "explanation",
                "No explanation available."
            )

            readable_parameter = parameter_labels.get(
                parameter,
                parameter.replace("_", " ").title()
            )

            readable_term = str(dominant_term).replace(
                "_", " "
            ).title()

            # Display factor heading
            st.markdown(
                f"• **{readable_parameter}: {readable_term}**"
            )

            # Display explanation message
            st.caption(f"↳ {explanation_message}")

        else:
            st.markdown(f"• {str(factor)}")


def show_rules(rules):
    """Display activated fuzzy rules."""

    if not rules:
        st.info("No activated rules available.")
        return

    if isinstance(rules, list) and isinstance(rules[0], dict):
        st.dataframe(
            pd.DataFrame(rules),
            width="stretch",
            hide_index=True
        )
    else:
        st.write(rules)



def create_report(inputs, result, explanation):
    """Generate a professionally formatted PDF prediction report."""

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=19,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=18
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=13,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=5,
        wordWrap="CJK"
    )

    small_style = ParagraphStyle(
        "SmallText",
        parent=normal_style,
        fontSize=8,
        leading=11
    )

    story = []

    # Header
    story.append(
        Paragraph(
            "LOAN ELIGIBILITY ASSESSMENT REPORT",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Explainable Fuzzy Logic-Based Assessment System",
            subtitle_style
        )
    )

    story.append(
        Paragraph(
            f"<b>Generated On:</b> "
            f"{datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            normal_style
        )
    )

    story.append(Spacer(1, 8))

    # Applicant Details
    story.append(
        Paragraph("1. APPLICANT DETAILS", section_style)
    )

    applicant_data = [
        ["Parameter", "Applicant Value"],
        ["Annual Income", f"Rs. {inputs['income_annum']:,.0f}"],
        ["CIBIL Score", str(inputs["cibil_score"])],
        ["Loan Amount", f"Rs. {inputs['loan_amount']:,.0f}"],
        ["Total Assets", f"Rs. {inputs['total_assets']:,.0f}"]
    ]

    applicant_table = Table(
        applicant_data,
        colWidths=[75 * mm, 95 * mm]
    )

    applicant_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d6dee8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f1f5f9")]),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(applicant_table)

    # Assessment Result
    story.append(
        Paragraph("2. ASSESSMENT RESULT", section_style)
    )

    score = float(result["eligibility_score"])
    category = result["category"]

    result_data = [
        ["Eligibility Score", "Eligibility Category"],
        [f"{score:.2f} / 100", category]
    ]

    result_table = Table(
        result_data,
        colWidths=[85 * mm, 85 * mm]
    )

    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eaf2f8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d6dee8")),
        ("PADDING", (0, 0), (-1, -1), 12),
        ("ALIGN", (0, 0), (-1, -1), "CENTER")
    ]))

    story.append(result_table)

    # Helper to display explanation sections
    def add_explanation_section(title, items):

        story.append(
            Paragraph(title, section_style)
        )

        if not items:
            story.append(
                Paragraph("No information available.", normal_style)
            )
            return

        if isinstance(items, (list, tuple)):
            for item in items:
                if isinstance(item, (dict, list, tuple)):
                    item_text = json.dumps(
                        item,
                        ensure_ascii=False,
                        default=str
                    )
                else:
                    item_text = str(item)

                story.append(
                    Paragraph(
                        "&#8226; " + escape(item_text),
                        normal_style
                    )
                )

        elif isinstance(items, dict):
            for key, value in items.items():
                story.append(
                    Paragraph(
                        f"<b>{escape(str(key))}:</b> "
                        f"{escape(str(value))}",
                        normal_style
                    )
                )

        else:
            story.append(
                Paragraph(escape(str(items)), normal_style)
            )

    # Factor Explanations
    add_explanation_section(
        "3. POSITIVE FACTORS",
        explanation.get("positive_factors", [])
    )

    add_explanation_section(
        "4. NEGATIVE FACTORS",
        explanation.get("negative_factors", [])
    )

    add_explanation_section(
        "5. NEUTRAL FACTORS",
        explanation.get("neutral_factors", [])
    )

    # Improvement Suggestions
    add_explanation_section(
        "6. IMPROVEMENT SUGGESTIONS",
        explanation.get("improvement_suggestions", [])
    )

    # Activated Rules
    story.append(
        Paragraph("7. FUZZY RULE ACTIVATION", section_style)
    )

    story.append(
        Paragraph(
            f"<b>Activated Rules:</b> "
            f"{result.get('activated_rule_count', 0)} out of "
            f"{result.get('total_rules', 0)}",
            normal_style
        )
    )

    add_explanation_section(
        "Activated Rule Details",
        explanation.get("activated_rules", [])
    )

    # Disclaimer
    story.append(Spacer(1, 15))

    disclaimer = Table(
        [[
            Paragraph(
                "<b>Important Note</b><br/>"
                "This report is generated by an academic fuzzy "
                "logic-based decision-support prototype. "
                "It does not represent an actual bank decision "
                "and does not guarantee loan approval or rejection.",
                small_style
            )
        ]],
        colWidths=[170 * mm]
    )

    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff7e6")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#e6b85c")),
        ("PADDING", (0, 0), (-1, -1), 10)
    ]))

    story.append(disclaimer)

    # Footer
    def add_footer(canvas, document):
        canvas.saveState()

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))

        canvas.drawString(
            18 * mm,
            10 * mm,
            "Fuzzy Loan Eligibility Assessment System"
        )

        canvas.drawRightString(
            A4[0] - 18 * mm,
            10 * mm,
            f"Page {document.page}"
        )

        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=add_footer,
        onLaterPages=add_footer
    )

    pdf_data = buffer.getvalue()
    buffer.close()

    return pdf_data


def load_evaluation_data():
    path = os.path.join(OUTPUT_DIR, "evaluation_results.csv")

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_explanation" not in st.session_state:
    st.session_state.prediction_explanation = None

if "whatif_result" not in st.session_state:
    st.session_state.whatif_result = None


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🏦 Fuzzy Loan System")
st.sidebar.caption("Explainable Loan Eligibility Assessment")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Loan Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Academic project based on Mamdani Fuzzy Inference System."
)


# --------------------------------------------------
# 5. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🏦 Loan Eligibility Dashboard")

    st.write(
        "An explainable fuzzy logic-based system "
        "for assessing loan eligibility."
    )

    df = load_evaluation_data()

    if df is None:
        st.warning(
            "Evaluation data not found. Run evaluation.py first."
        )
    else:
        total = len(df)

        high_count = (
            df["eligibility_category"] == "High Eligibility"
        ).sum()

        review_count = (
            df["eligibility_category"] == "Needs Further Review"
        ).sum()

        low_count = (
            df["eligibility_category"] == "Low Eligibility"
        ).sum()

        definitive = df[
            df["predicted_status"].isin(["Approved", "Rejected"])
        ]

        coverage = (
            len(definitive) / total * 100
            if total > 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Applicants", f"{total:,}")
        col2.metric("High Eligibility", f"{high_count:,}")
        col3.metric("Needs Review", f"{review_count:,}")
        col4.metric("Low Eligibility", f"{low_count:,}")

        st.divider()

        st.subheader("Evaluation Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Definitive Prediction Coverage",
                f"{coverage:.2f}%"
            )

        with col2:
            st.metric(
                "Applicants Assessed",
                f"{total:,}"
            )

        st.subheader("Eligibility Category Distribution")

        category_data = pd.DataFrame({
            "Category": [
                "High Eligibility",
                "Needs Further Review",
                "Low Eligibility"
            ],
            "Applicants": [
                high_count,
                review_count,
                low_count
            ]
        })

        st.bar_chart(
            category_data.set_index("Category")
        )

        st.caption(
            "Evaluation metrics are preliminary descriptive results. "
            "Membership-function ranges were derived from this dataset, "
            "so independent test-set validation is still required."
        )


    # ---------------------------------------------
    # DYNAMIC VISUAL ANALYTICS DASHBOARD
    # ---------------------------------------------

    st.divider()
    st.title("📊 Visual Analytics")

    if df is not None:

        # Prepare actual and predicted values
        actual = (
            df["loan_status"]
            .astype(str)
            .str.strip()
            .str.title()
        )

        predicted = (
            df["predicted_status"]
            .astype(str)
            .str.strip()
        )

        valid_mask = (
            actual.isin(["Approved", "Rejected"])
            & predicted.isin(["Approved", "Rejected"])
        )

        y_actual = actual[valid_mask]
        y_predicted = predicted[valid_mask]

        labels = ["Rejected", "Approved"]

        # Calculate performance metrics
        if len(y_actual) > 0:
            accuracy = accuracy_score(y_actual, y_predicted)
            precision = precision_score(
                y_actual, y_predicted,
                pos_label="Approved", zero_division=0
            )
            recall = recall_score(
                y_actual, y_predicted,
                pos_label="Approved", zero_division=0
            )
            f1 = f1_score(
                y_actual, y_predicted,
                pos_label="Approved", zero_division=0
            )
        else:
            accuracy = precision = recall = f1 = 0

        # Prepare chart data
        category_data = (
            df["eligibility_category"]
            .value_counts()
            .rename_axis("Category")
            .to_frame("Applicants")
        )

        score_counts = (
            pd.cut(
                df["eligibility_score"],
                bins=20
            )
            .value_counts()
            .sort_index()
        )

        score_data = pd.DataFrame({
            "Applicants": score_counts.values
        }, index=score_counts.index.astype(str))

        comparison = pd.crosstab(
            y_actual,
            y_predicted
        ).reindex(
            index=labels,
            columns=labels,
            fill_value=0
        )

        cm_data = comparison.copy()
        cm_data.index.name = "Actual Status"
        cm_data.columns.name = "Predicted Status"

        performance_data = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Score (%)": [
                accuracy * 100,
                precision * 100,
                recall * 100,
                f1 * 100
            ]
        }).set_index("Metric")

        # Row 1
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Category Distribution")
            st.bar_chart(category_data)

        with col2:
            st.subheader("Score Distribution")
            st.bar_chart(score_data)

        # Row 2
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            st.dataframe(
                cm_data,
                width="stretch"
            )

        with col2:
            st.subheader("Actual vs Predicted")
            st.bar_chart(comparison)

        # Row 3
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Performance Metrics")
            st.bar_chart(performance_data)

        st.caption(
            "Performance metrics are calculated only on definitive "
            "High/Low predictions. Needs Further Review cases are "
            "excluded from binary performance metrics."
        )

    else:
        st.warning(
            "Evaluation data not found. Run evaluation.py first."
        )


    st.divider()

    st.subheader("How the System Works")

    col1, col2, col3 = st.columns(3)

    col1.markdown("### 1. Input")
    col1.write(
        "Income, CIBIL score, loan amount and total assets."
    )

    col2.markdown("### 2. Fuzzy Inference")
    col2.write(
        "Mamdani fuzzy rules, membership functions and centroid defuzzification."
    )

    col3.markdown("### 3. Explanation")
    col3.write(
        "Eligibility score, category, activated rules and suggestions."
    )


# --------------------------------------------------
# 6. LOAN PREDICTION
# --------------------------------------------------

elif page == "Loan Prediction":

    st.title("📋 Loan Eligibility Prediction")

    st.write(
        "Enter applicant details to calculate the fuzzy eligibility score."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            income = st.number_input(
                "Annual Income (₹)",
                min_value=0,
                max_value=10000000,
                value=5000000,
                step=100000
            )

            cibil = st.number_input(
                "CIBIL Score",
                min_value=300,
                max_value=900,
                value=750,
                step=1
            )

        with col2:
            loan = st.number_input(
                "Loan Amount (₹)",
                min_value=0,
                max_value=40000000,
                value=10000000,
                step=100000
            )

            assets = st.number_input(
                "Total Assets (₹)",
                min_value=0,
                max_value=100000000,
                value=30000000,
                step=100000
            )

        submitted = st.form_submit_button(
            "Calculate Eligibility",
            width="stretch"
        )

    if submitted:

        inputs = {
            "income_annum": income,
            "cibil_score": cibil,
            "loan_amount": loan,
            "total_assets": assets
        }

        with st.spinner("Analyzing applicant details..."):

            result, explanation = run_prediction(
                income,
                cibil,
                loan,
                assets
            )

            st.session_state.prediction_data = inputs
            st.session_state.prediction_result = result
            st.session_state.prediction_explanation = explanation

        st.success("Assessment completed successfully!")

    if st.session_state.prediction_result is not None:

        result = st.session_state.prediction_result
        explanation = st.session_state.prediction_explanation
        inputs = st.session_state.prediction_data

        st.divider()
        st.subheader("Assessment Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Eligibility Score",
                f"{result['eligibility_score']:.2f} / 100"
            )

        with col2:
            st.write("**Eligibility Category**")
            show_category(result["category"])

        st.progress(
            min(
                max(float(result["eligibility_score"]) / 100, 0),
                1
            )
        )

        st.divider()
        st.subheader("Explainable Assessment")

        col1, col2, col3 = st.columns(3)

        with col1:
            show_factor_section(
                "✅ Positive Factors",
                explanation.get("positive_factors", [])
            )

        with col2:
            show_factor_section(
                "⚠️ Negative Factors",
                explanation.get("negative_factors", [])
            )

        with col3:
            show_factor_section(
                "➖ Neutral Factors",
                explanation.get("neutral_factors", [])
            )

        st.divider()

        st.subheader("Improvement Suggestions")

        suggestions = explanation.get(
            "improvement_suggestions", []
        )

        if suggestions:
            for suggestion in suggestions:
                st.write("💡", suggestion)
        else:
            st.info(
                "No specific improvement suggestions for this category."
            )

        st.divider()

        st.subheader("Activated Fuzzy Rules")

        st.write(
            f"Activated Rules: {result['activated_rule_count']} "
            f"out of {result['total_rules']}"
        )

        show_rules(explanation.get("activated_rules", []))

        st.divider()

        st.subheader("Download Prediction Report")

        report = create_report(inputs, result, explanation)

        
        st.download_button(
            label="📥 Download PDF Prediction Report",
            data=report,
            file_name="Loan_Eligibility_Report.pdf",
            mime="application/pdf",
            width="stretch"
        )


    
        # ---------------------------------
        # WHAT-IF ANALYSIS
        # ---------------------------------

        st.divider()

        with st.expander("🔄 What-If Analysis", expanded=True):

            st.write(
                "Change the loan details to see how different inputs "
                "may affect the eligibility score."
            )

            baseline = st.session_state.prediction_data

            with st.form("whatif_form"):

                st.subheader("Modify Loan Details")

                col1, col2 = st.columns(2)

                with col1:
                    new_income = st.number_input(
                        "Annual Income (₹)",
                        min_value=0,
                        max_value=10000000,
                        value=int(baseline["income_annum"]),
                        step=100000,
                        key="whatif_income"
                    )

                    new_cibil = st.number_input(
                        "CIBIL Score",
                        min_value=300,
                        max_value=900,
                        value=int(baseline["cibil_score"]),
                        key="whatif_cibil"
                    )

                with col2:
                    new_loan = st.number_input(
                        "Loan Amount (₹)",
                        min_value=0,
                        max_value=40000000,
                        value=int(baseline["loan_amount"]),
                        step=100000,
                        key="whatif_loan"
                    )

                    new_assets = st.number_input(
                        "Total Assets (₹)",
                        min_value=0,
                        max_value=100000000,
                        value=int(baseline["total_assets"]),
                        step=100000,
                        key="whatif_assets"
                    )

                analyze = st.form_submit_button(
                    "Compare Eligibility",
                    width="stretch"
                )

            if analyze:

                with st.spinner("Comparing eligibility scenarios..."):

                    # Original prediction
                    original_result, original_explanation = run_prediction(
                        baseline["income_annum"],
                        baseline["cibil_score"],
                        baseline["loan_amount"],
                        baseline["total_assets"]
                    )

                    # Hypothetical prediction
                    hypothetical_result, hypothetical_explanation = run_prediction(
                        new_income,
                        new_cibil,
                        new_loan,
                        new_assets
                    )

                # Extract eligibility scores
                original_score = float(
                    original_result["eligibility_score"]
                )

                hypothetical_score = float(
                    hypothetical_result["eligibility_score"]
                )

                score_difference = hypothetical_score - original_score

                st.success("What-If Analysis completed!")

                st.divider()
                st.subheader("Comparison Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Original Eligibility Score",
                        f"{original_score:.2f}/100"
                    )

                    st.write("**Original Category**")
                    show_category(original_result["category"])

                with col2:
                    st.metric(
                        "New Eligibility Score",
                        f"{hypothetical_score:.2f}/100",
                        delta=f"{score_difference:+.2f}"
                    )

                    st.write("**New Category**")
                    show_category(hypothetical_result["category"])

                # Score comparison chart
                comparison_df = pd.DataFrame({
                    "Scenario": ["Original", "What-If"],
                    "Eligibility Score": [
                        original_score,
                        hypothetical_score
                    ]
                })

                st.subheader("Eligibility Score Comparison")

                st.bar_chart(
                    comparison_df.set_index("Scenario")
                )

                if score_difference > 0:
                    st.success(
                        f"Eligibility score increased by "
                        f"{score_difference:.2f} points."
                    )

                elif score_difference < 0:
                    st.warning(
                        f"Eligibility score decreased by "
                        f"{abs(score_difference):.2f} points."
                    )

                else:
                    st.info(
                        "There is no change in the eligibility score."
                    )
  

    st.caption(
        "This assessment is a prototype decision-support result, "
        "not an actual bank approval or rejection."
    )

# --------------------------------------------------
# 7. FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Mamdani Fuzzy Inference System")