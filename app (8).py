import json
import joblib
import streamlit as st

# -------------------------------------------------------------------
# Page config
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

# -------------------------------------------------------------------
# Load model + metadata (must be in the same repo, same folder as app.py)
# -------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("churn_model.pkl")
    with open("model_meta.json") as f:
        meta = json.load(f)
    return model, meta

model, meta = load_model()
FEATURES = meta["features"]
MEDIAN_CHARGES = meta["monthly_charges_median"]
METRICS = meta["metrics"]

# -------------------------------------------------------------------
# Sidebar navigation
# -------------------------------------------------------------------
st.sidebar.title("📉 Churn Project")
page = st.sidebar.radio(
    "Go to",
    [
        "📌 Problem Statement",
        "📊 Key Insights",
        "🤖 Model Performance",
        "🔮 Predict Churn",
        "💡 Recommendations",
    ],
)

# =====================================================================
# PAGE 1 — PROBLEM STATEMENT
# =====================================================================
if page == "📌 Problem Statement":
    st.markdown(
        """
        <div style="text-align:center; padding: 10px 0 30px 0;">
            <h1 style="font-size:42px;">📉 Customer Churn Prediction</h1>
            <p style="font-size:18px; color:gray;">
                A telecom analytics &amp; machine learning project
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="background-color:#f5f7fa; padding:30px; border-radius:14px;
                    border-left: 6px solid #ff4b4b;">
            <h2 style="margin-top:0;">🧩 Problem Statement</h2>
            <p style="font-size:17px; line-height:1.7;">
                This project aims to predict which <b>telecom customers</b> are
                likely to <b>churn</b> (cancel their subscription).
                <br><br>
                By identifying at-risk customers early, the business can take
                <b>proactive actions</b> — such as offering contract upgrades or
                personalized retention offers — to keep them and reduce
                revenue loss.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Goal", "Predict Churn")
    with col2:
        st.metric("🏭 Industry", "Telecom")
    with col3:
        st.metric("🤖 Model", "XGBoost (tuned)")

    st.info(
        "Use the sidebar to navigate through the EDA insights, model "
        "performance, a live prediction tool, and business recommendations."
    )

# =====================================================================
# PAGE 2 — KEY INSIGHTS (from EDA)
# =====================================================================
elif page == "📊 Key Insights":
    st.title("📊 Key Insights from the Data")

    insights = [
        ("📃 Contract type matters most", "Month-to-month customers churn far more than 1-year or 2-year contract customers."),
        ("🌐 Fiber optic risk", "Customers subscribed to Fiber optic internet show a higher churn rate."),
        ("🧓 Younger customers churn more", "Most churners are not senior citizens — ads/retention efforts should target younger users."),
        ("🛠️ Lack of add-on services", "Customers without Tech Support / Online Security / Device Protection churn more often."),
        ("⏳ Early-tenure risk", "New customers paying high monthly charges in their first 6 months are a strong churn signal."),
        ("💳 Payment method", "Electronic check users churn more than customers using automatic payment methods."),
    ]

    for title, desc in insights:
        st.markdown(f"**{title}**")
        st.write(desc)
        st.divider()

# =====================================================================
# PAGE 3 — MODEL PERFORMANCE
# =====================================================================
elif page == "🤖 Model Performance":
    st.title("🤖 Final Model Performance")
    st.caption("Tuned XGBoost Classifier — selected via GridSearchCV")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{METRICS['accuracy']*100:.1f}%")
    c2.metric("Precision", f"{METRICS['precision']*100:.1f}%")
    c3.metric("Recall", f"{METRICS['recall']*100:.1f}%")
    c4.metric("F1-Score", f"{METRICS['f1']*100:.1f}%")
    c5.metric("ROC-AUC", f"{METRICS['roc_auc']*100:.1f}%")

    st.subheader("Best Hyperparameters")
    st.json(METRICS["best_params"])

    st.subheader("Features used by the model")
    st.write(", ".join(FEATURES))

# =====================================================================
# PAGE 4 — LIVE PREDICTION
# =====================================================================
elif page == "🔮 Predict Churn":
    st.title("🔮 Try the Model")
    st.write("Enter a customer's details to estimate their churn risk.")

    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=1.0)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    with col2:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        tech_support = st.selectbox("Has Tech Support?", ["Yes", "No"])
        senior = st.selectbox("Senior Citizen?", ["No", "Yes"])

    if st.button("Predict", type="primary"):
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        contract_commitment = contract_map[contract]
        is_fiber = int(internet == "Fiber optic")
        has_tech_support = int(tech_support == "Yes")
        is_senior = int(senior == "Yes")
        early_high_charges = int(tenure <= 6 and monthly_charges > MEDIAN_CHARGES)
        long_tenure_no_commitment = int(tenure > 24 and contract == "Month-to-month")

        row = {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "contract_commitment": contract_commitment,
            "is_fiber": is_fiber,
            "has_tech_support": has_tech_support,
            "is_senior": is_senior,
            "early_high_charges": early_high_charges,
            "long_tenure_no_commitment": long_tenure_no_commitment,
        }
        X_input = [[row[f] for f in FEATURES]]
        proba = model.predict_proba(X_input)[0][1]

        st.divider()
        if proba >= 0.5:
            st.error(f"⚠️ High churn risk — estimated probability: **{proba*100:.1f}%**")
        else:
            st.success(f"✅ Low churn risk — estimated probability: **{proba*100:.1f}%**")
        st.progress(min(int(proba * 100), 100))

# =====================================================================
# PAGE 5 — BUSINESS RECOMMENDATIONS
# =====================================================================
elif page == "💡 Recommendations":
    st.title("💡 Business Recommendations")

    recs = [
        "Push month-to-month customers toward 1-year or 2-year contracts with upgrade incentives.",
        "Focus marketing and retention campaigns on younger customers.",
        "Offer free trials of Tech Support / Online Security / Device Protection to reduce churn.",
        "Investigate service quality issues with Fiber optic internet.",
        "Prioritize outreach to new customers (tenure ≤ 6 months) with high monthly charges.",
        "Encourage a switch away from Electronic check toward automatic payment methods.",
    ]
    for i, r in enumerate(recs, 1):
        st.markdown(f"**{i}.** {r}")
