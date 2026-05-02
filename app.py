"""
Credit Card Default Prediction - Streamlit Application
Author: Data Science Project
Dataset: UCI Credit Card Default Dataset (Taiwan, 2005)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(135deg, #1565C0, #0D47A1);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #546E7A; font-size: 1rem; margin-bottom: 1rem; }
    .metric-card {
        background: #f8f9fa; border-left: 4px solid #1565C0;
        padding: 1rem; border-radius: 8px; margin: 0.3rem 0;
    }
    .stButton>button {
        background: linear-gradient(135deg, #1565C0, #0D47A1);
        color: white; border-radius: 8px; border: none;
        padding: 0.5rem 2rem; font-size: 1rem; font-weight: 600;
    }
    .predict-default { background: #FFEBEE; border: 2px solid #F44336;
        border-radius: 10px; padding: 1.2rem; text-align: center; }
    .predict-safe { background: #E8F5E9; border: 2px solid #4CAF50;
        border-radius: 10px; padding: 1.2rem; text-align: center; }
</style>
""", unsafe_allow_html=True)


# ─── Load Models & Data ───────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    model_files = {
        'Random Forest':       'models/best_model_rf.pkl',
        'Gradient Boosting':   'models/gradient_boosting.pkl',
        'Logistic Regression': 'models/logistic_regression.pkl',
        'Decision Tree':       'models/decision_tree.pkl',
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    scaler = joblib.load('models/scaler.pkl') if os.path.exists('models/scaler.pkl') else None
    features = joblib.load('models/feature_names.pkl') if os.path.exists('models/feature_names.pkl') else None
    return models, scaler, features

@st.cache_data
def load_data():
    path = 'data/Credit_Card_Cleaned.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.read_csv('data/Credit_Card_Default.csv')

models, scaler, feature_names = load_models()
df = load_data()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 💳 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Overview",
    "📊 EDA & Insights",
    "🤖 Model Performance",
    "🔮 Predict Default",
    "📋 Project Report"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### 📈 Dataset Stats")
st.sidebar.metric("Total Records", f"{len(df):,}")
st.sidebar.metric("Default Rate", f"{df['DEFAULT'].mean()*100:.1f}%")
st.sidebar.metric("Features", f"{df.shape[1]-1}")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<p class="main-header">💳 Credit Card Default Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Machine Learning Classification | Taiwan Credit Dataset (2005)</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📋 Total Samples", "30,000")
    col2.metric("⚡ Features Used", "28")
    col3.metric("🎯 Default Cases", "6,636 (22.1%)")
    col4.metric("🏆 Best AUC", "0.782")

    st.markdown("---")
    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.subheader("📌 Problem Statement")
        st.markdown("""
        Credit card default prediction is a critical challenge for banks and financial
        institutions. This project builds a **classification model** to predict whether
        a customer will **default on their next payment** based on:

        - 📊 **Demographic** data (age, gender, education, marital status)
        - 💰 **Credit history** (credit limit, repayment status)
        - 📄 **Bill statements** (6 months of billing history)
        - 💳 **Payment amounts** (6 months of payment history)
        """)

        st.subheader("🎯 Objective")
        st.markdown("""
        Build and compare **4 classification algorithms** to minimize financial risk
        for banks by accurately identifying customers likely to default.
        """)

    with col_b:
        st.subheader("🗂️ Dataset Overview")
        st.dataframe(df.head(8), use_container_width=True)

    st.markdown("---")
    st.subheader("🔑 Key Questions This Model Answers")
    q_cols = st.columns(3)
    questions = [
        ("Q1", "Will this customer default next month?"),
        ("Q2", "Which demographic groups have higher default risk?"),
        ("Q3", "What is the impact of repayment history on default?"),
        ("Q4", "Does credit limit correlate with default probability?"),
        ("Q5", "Which model best predicts default with high recall?"),
        ("Q6", "What are the most important predictive features?"),
    ]
    for i, (q, text) in enumerate(questions):
        with q_cols[i % 3]:
            st.info(f"**{q}:** {text}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Insights":
    st.markdown("## 📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Overview", "🎯 Target Analysis", "🧪 Feature Analysis", "🔗 Correlations"])

    with tab1:
        st.subheader("Data Shape & Types")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**First 10 Rows:**")
            st.dataframe(df.head(10), use_container_width=True)
        with col2:
            st.write("**Descriptive Statistics:**")
            st.dataframe(df.describe().T.round(2), use_container_width=True)

        st.write("**Missing Values:**", df.isnull().sum().sum(), "→ No missing values after cleaning ✅")
        st.write("**Data Cleaning Steps Performed:**")
        st.markdown("""
        - ✅ Dropped `ID` column (non-informative)
        - ✅ Renamed target column to `DEFAULT`
        - ✅ Fixed invalid `EDUCATION` values (0, 5, 6 → 4 = Others)
        - ✅ Fixed invalid `MARRIAGE` values (0 → 3 = Others)
        - ✅ Engineered 4 new features: `AVG_BILL`, `AVG_PAY_AMT`, `MAX_DELAY`, `UTIL_RATIO`
        """)

    with tab2:
        st.subheader("Target Variable Distribution")
        if os.path.exists('plots/01_target_distribution.png'):
            col1, col2 = st.columns(2)
            with col1:
                st.image('plots/01_target_distribution.png', use_column_width=True)
            with col2:
                st.image('plots/03_default_by_gender.png', use_column_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.image('plots/02_default_by_education.png', use_column_width=True)
        with col4:
            st.image('plots/07_default_by_pay_status.png', use_column_width=True)

        st.info("🔍 **Key Finding:** The dataset is imbalanced — only 22.1% defaults. Repayment delay status (PAY_0) is the strongest predictor.")

    with tab3:
        st.subheader("Feature Distributions")
        col1, col2 = st.columns(2)
        with col1:
            st.image('plots/04_age_distribution.png', use_column_width=True)
        with col2:
            st.image('plots/05_credit_limit_distribution.png', use_column_width=True)
        st.image('plots/08_creditlimit_boxplot.png', use_column_width=True)

    with tab4:
        st.subheader("Correlation Heatmap")
        st.image('plots/06_correlation_heatmap.png', use_column_width=True)
        st.info("🔍 **Key Finding:** PAY_0 through PAY_6 are strongly correlated with each other and with the target. BILL_AMT columns are also highly correlated.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("## 🤖 Model Training & Evaluation")

    st.subheader("📊 Model Comparison")
    results_data = {
        'Model':          ['Logistic Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting'],
        'Accuracy':       [0.8078, 0.8153, 0.8112, 0.8172],
        'F1 Score':       [0.3512, 0.4585, 0.4519, 0.4550],
        'ROC-AUC':        [0.7247, 0.7619, 0.7569, 0.7819],
    }
    results_df = pd.DataFrame(results_data)

    def highlight_best(s):
        is_best = s == s.max()
        return ['background-color: #C8E6C9; font-weight: bold' if v else '' for v in is_best]

    styled = results_df.set_index('Model').style.apply(highlight_best)
    st.dataframe(styled, use_container_width=True)

    st.markdown("🏆 **Best Model: Gradient Boosting** — highest ROC-AUC (0.782), best at ranking defaulters.")

    col1, col2 = st.columns(2)
    with col1:
        st.image('plots/09_roc_curves.png', use_column_width=True)
    with col2:
        st.image('plots/10_model_comparison.png', use_column_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.image('plots/11_confusion_matrix_rf.png', use_column_width=True)
    with col4:
        st.image('plots/12_feature_importance.png', use_column_width=True)

    st.subheader("📌 Key Findings & Observations")
    st.markdown("""
    | Finding | Details |
    |---|---|
    | **Best Predictor** | `PAY_0` (recent repayment status) is the most important feature |
    | **Credit Limit** | Lower credit limits correlate with higher default rates |
    | **Class Imbalance** | 78% non-default vs 22% default — affects F1 score |
    | **Gradient Boosting** | Achieves best AUC (0.782) — recommended for deployment |
    | **Feature Engineering** | `MAX_DELAY`, `AVG_BILL`, `UTIL_RATIO` improved model performance |
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Default":
    st.markdown("## 🔮 Credit Default Prediction Tool")
    st.markdown("Enter customer details to predict the probability of default.")

    selected_model_name = st.selectbox("Select Model", list(models.keys()), index=0)
    model = models[selected_model_name]

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Demographics")
        limit_bal  = st.number_input("Credit Limit (NT$)", 10000, 1000000, 200000, 10000)
        sex        = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x==1 else "Female")
        education  = st.selectbox("Education", [1,2,3,4], format_func=lambda x: {1:'Graduate',2:'University',3:'High School',4:'Others'}[x])
        marriage   = st.selectbox("Marital Status", [1,2,3], format_func=lambda x: {1:'Married',2:'Single',3:'Others'}[x])
        age        = st.slider("Age", 20, 80, 35)

    with col2:
        st.subheader("📅 Repayment Status")
        pay_0 = st.selectbox("Sep 2005 (PAY_0)", [-1,0,1,2,3,4,5,6,7,8], index=1)
        pay_2 = st.selectbox("Aug 2005 (PAY_2)", [-1,0,1,2,3,4,5,6,7,8], index=1)
        pay_3 = st.selectbox("Jul 2005 (PAY_3)", [-1,0,1,2,3,4,5,6,7,8], index=1)
        pay_4 = st.selectbox("Jun 2005 (PAY_4)", [-1,0,1,2,3,4,5,6,7,8], index=1)
        pay_5 = st.selectbox("May 2005 (PAY_5)", [-1,0,1,2,3,4,5,6,7,8], index=1)
        pay_6 = st.selectbox("Apr 2005 (PAY_6)", [-1,0,1,2,3,4,5,6,7,8], index=1)

    with col3:
        st.subheader("💰 Bill & Payment Amounts")
        bill1 = st.number_input("Bill Sep (NT$)", 0, 500000, 45000, 1000)
        bill2 = st.number_input("Bill Aug (NT$)", 0, 500000, 42000, 1000)
        bill3 = st.number_input("Bill Jul (NT$)", 0, 500000, 40000, 1000)
        bill4 = st.number_input("Bill Jun (NT$)", 0, 500000, 38000, 1000)
        bill5 = st.number_input("Bill May (NT$)", 0, 500000, 35000, 1000)
        bill6 = st.number_input("Bill Apr (NT$)", 0, 500000, 30000, 1000)

    col4, col5 = st.columns(2)
    with col4:
        st.subheader("💳 Previous Payment Amounts")
        pay_amt1 = st.number_input("Paid Sep (NT$)", 0, 200000, 2000, 500)
        pay_amt2 = st.number_input("Paid Aug (NT$)", 0, 200000, 2000, 500)
        pay_amt3 = st.number_input("Paid Jul (NT$)", 0, 200000, 2000, 500)
    with col5:
        st.subheader(" ")
        pay_amt4 = st.number_input("Paid Jun (NT$)", 0, 200000, 2000, 500)
        pay_amt5 = st.number_input("Paid May (NT$)", 0, 200000, 2000, 500)
        pay_amt6 = st.number_input("Paid Apr (NT$)", 0, 200000, 2000, 500)

    st.markdown("---")
    if st.button("🔮 Predict Default Risk"):
        bills    = [bill1, bill2, bill3, bill4, bill5, bill6]
        pays_amt = [pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6]
        pays     = [pay_0, pay_2, pay_3, pay_4, pay_5, pay_6]

        input_dict = {
            'LIMIT_BAL': limit_bal, 'SEX': sex, 'EDUCATION': education,
            'MARRIAGE': marriage, 'AGE': age,
            'PAY_0': pay_0, 'PAY_2': pay_2, 'PAY_3': pay_3,
            'PAY_4': pay_4, 'PAY_5': pay_5, 'PAY_6': pay_6,
            'BILL_AMT1': bill1, 'BILL_AMT2': bill2, 'BILL_AMT3': bill3,
            'BILL_AMT4': bill4, 'BILL_AMT5': bill5, 'BILL_AMT6': bill6,
            'PAY_AMT1': pay_amt1, 'PAY_AMT2': pay_amt2, 'PAY_AMT3': pay_amt3,
            'PAY_AMT4': pay_amt4, 'PAY_AMT5': pay_amt5, 'PAY_AMT6': pay_amt6,
            'AVG_BILL':     np.mean(bills),
            'AVG_PAY_AMT':  np.mean(pays_amt),
            'MAX_DELAY':    max(pays),
            'UTIL_RATIO':   bill1 / (limit_bal + 1),
        }

        input_df = pd.DataFrame([input_dict])
        if feature_names:
            input_df = input_df[feature_names]

        if 'Logistic' in selected_model_name:
            input_sc = scaler.transform(input_df)
            prob = model.predict_proba(input_sc)[0][1]
            pred = model.predict(input_sc)[0]
        else:
            prob = model.predict_proba(input_df)[0][1]
            pred = model.predict(input_df)[0]

        st.markdown("---")
        r1, r2, r3 = st.columns(3)
        r1.metric("Default Probability", f"{prob*100:.1f}%")
        r2.metric("Prediction", "⚠️ DEFAULT" if pred == 1 else "✅ NO DEFAULT")
        r3.metric("Risk Level", "🔴 HIGH" if prob > 0.5 else ("🟡 MEDIUM" if prob > 0.3 else "🟢 LOW"))

        if pred == 1:
            st.markdown(f"""<div class="predict-default">
            <h2>⚠️ HIGH DEFAULT RISK</h2>
            <p>Probability: <b>{prob*100:.1f}%</b> — This customer is likely to default.</p>
            <p>Recommendation: Review credit limit, require collateral, or decline extension.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="predict-safe">
            <h2>✅ LOW DEFAULT RISK</h2>
            <p>Probability: <b>{prob*100:.1f}%</b> — This customer is unlikely to default.</p>
            <p>Recommendation: Customer is creditworthy. Consider extending credit benefits.</p>
            </div>""", unsafe_allow_html=True)

        # Gauge chart
        fig, ax = plt.subplots(figsize=(5, 2.5))
        colors_gauge = ['#4CAF50','#FFC107','#F44336']
        ax.barh(0, 0.3, color=colors_gauge[0], height=0.4)
        ax.barh(0, 0.2, left=0.3, color=colors_gauge[1], height=0.4)
        ax.barh(0, 0.5, left=0.5, color=colors_gauge[2], height=0.4)
        ax.axvline(prob, color='black', linewidth=3, ymin=0.1, ymax=0.9)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel('Default Probability')
        ax.set_title(f'Risk Gauge: {prob*100:.1f}%', fontweight='bold')
        ax.text(0.15, -0.35, 'LOW', ha='center', fontsize=9, color='white', fontweight='bold')
        ax.text(0.40, -0.35, 'MED', ha='center', fontsize=9)
        ax.text(0.75, -0.35, 'HIGH', ha='center', fontsize=9, color='white', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: PROJECT REPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Project Report":
    st.markdown("## 📋 Project Report")

    with st.expander("1️⃣ Title & Brief", expanded=True):
        st.markdown("""
        ### Credit Card Default Prediction using Machine Learning

        **Project Type:** Supervised Classification

        **Problem:** Banks face significant financial risk when credit card holders default on payments.
        Manually assessing default risk is error-prone and inefficient. This project builds an
        automated ML-based system to predict whether a customer will default in the next billing cycle.

        **Motivation:** With global credit card debt exceeding trillions of dollars, even small
        improvements in default prediction accuracy translate into significant financial savings.
        This system helps risk analysts prioritize reviews and set appropriate credit limits.

        **Previous Work:** The UCI Credit Card Default Dataset (Yeh & Lien, 2009) has been extensively
        studied. Previous approaches used logistic regression and neural networks with AUC ~0.72–0.77.
        This project extends that with ensemble methods and feature engineering.
        """)

    with st.expander("2️⃣ Deliverables & Approach", expanded=True):
        st.markdown("""
        ### Approach

        1. **Data Acquisition** — UCI credit card default dataset (30,000 records, 25 features)
        2. **Preprocessing** — Handle invalid category values, feature engineering
        3. **EDA** — Univariate/bivariate analysis, correlation study, visual insights
        4. **Modeling** — Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
        5. **Evaluation** — Accuracy, F1 Score, ROC-AUC, Confusion Matrix
        6. **Deployment** — Streamlit web app for real-time prediction

        ### Questions Addressed
        - Which customers are likely to default next month?
        - What features are most predictive of default?
        - Which model generalises best?
        - How does repayment history affect default risk?
        """)

    with st.expander("3️⃣ Key Findings & Observations"):
        st.markdown("""
        | Observation | Detail |
        |---|---|
        | **Class Imbalance** | 78% non-default, 22% default |
        | **Top Feature** | `PAY_0` — recent repayment status dominates all models |
        | **Credit Limit** | Customers with lower credit limits default more |
        | **Education** | Graduate-level customers default less than others |
        | **Gender** | Female customers have slightly lower default rate |
        | **Age** | Younger customers (25–35) show higher default rates |
        | **Gradient Boosting** | Best ROC-AUC: 0.782 |
        | **Feature Engineering** | `MAX_DELAY` and `UTIL_RATIO` improved predictions |

        ### Expected Outcomes
        - A deployable web app for real-time credit risk assessment
        - Model achieving >78% AUC for reliable ranking of default risk
        - Visual insights enabling bank risk teams to make data-driven decisions
        """)

    with st.expander("4️⃣ Resources"):
        st.markdown("""
        **Dataset Source:**
        [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)

        **Software Stack:**
        - Python 3.10+
        - pandas, numpy (data manipulation)
        - matplotlib, seaborn (visualisation)
        - scikit-learn (ML models)
        - joblib (model serialisation)
        - Streamlit (web deployment)

        **References:**
        1. Yeh, I.C., & Lien, C.H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2).
        2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
        3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
        """)

    with st.expander("5️⃣ Milestones"):
        milestones = {
            "Define Problem":            "✅ Credit card default classification",
            "Understand Business Problem":"✅ Bank risk minimisation, customer creditworthiness",
            "Get Data":                  "✅ UCI Credit Card Default Dataset (30,000 records)",
            "Explore & Pre-process":     "✅ EDA, cleaning, feature engineering",
            "Choose Python Platform":    "✅ scikit-learn, pandas, Streamlit",
            "Create Features":           "✅ AVG_BILL, AVG_PAY_AMT, MAX_DELAY, UTIL_RATIO",
            "EDA":                       "✅ 12 visualisation plots generated",
            "Create Models":             "✅ LR, DT, RF, GB trained",
            "Model Evaluation":          "✅ Accuracy, F1, ROC-AUC, Confusion Matrix",
            "Report Writing":            "✅ Integrated into Streamlit app",
            "Project Submission":        "✅ GitHub-ready zip with app.py, models, data, plots",
        }
        for m, status in milestones.items():
            st.markdown(f"- **{m}**: {status}")
