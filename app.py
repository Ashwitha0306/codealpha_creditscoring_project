"""
app.py  –  Credit Scoring Prediction System
============================================
Run with:  streamlit run app.py
"""

import os, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Score AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* Background */
.stApp { background: #0d1117; color: #e6edf3; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    color: #58a6ff;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 16px;
}
div[data-testid="metric-container"] label { color: #8b949e !important; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #58a6ff !important; font-weight: 700;
}

/* Tab styling */
button[data-baseweb="tab"] { color: #8b949e !important; font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] { color: #58a6ff !important; border-bottom: 2px solid #58a6ff !important; }

/* Cards */
.card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
}
.card h3 { color: #58a6ff; margin-top: 0; }

/* Prediction result */
.result-good {
    background: linear-gradient(135deg, #0d2818, #1a3a26);
    border: 2px solid #2ea043;
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    animation: pulse-green 2s infinite;
}
.result-bad {
    background: linear-gradient(135deg, #2d0f0f, #3d1515);
    border: 2px solid #f85149;
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    animation: pulse-red 2s infinite;
}
@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 0 0 rgba(46,160,67,0.4); }
    50% { box-shadow: 0 0 24px 4px rgba(46,160,67,0.15); }
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(248,81,73,0.4); }
    50% { box-shadow: 0 0 24px 4px rgba(248,81,73,0.15); }
}
.result-good h1 { color: #3fb950; font-size: 2.4rem; margin: 0; }
.result-bad  h1 { color: #f85149; font-size: 2.4rem; margin: 0; }
.result-good p, .result-bad p { color: #8b949e; margin: 8px 0 0; }

/* Section headers */
.section-header {
    font-size: 1.4rem;
    font-weight: 700;
    color: #e6edf3;
    border-left: 4px solid #58a6ff;
    padding-left: 12px;
    margin-bottom: 20px;
}

/* Sliders */
.stSlider > div > div { background: #21262d !important; }
.stSlider > div > div > div > div { background: #58a6ff !important; }

/* Selectbox */
.stSelectbox > div > div { background: #21262d !important; border-color: #30363d !important; }

/* Number input */
.stNumberInput > div > div { background: #21262d !important; border-color: #30363d !important; }

/* Buttons */
.stButton > button {
    background: #238636;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 12px 28px;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    transition: all 0.2s;
}
.stButton > button:hover { background: #2ea043; transform: translateY(-1px); box-shadow: 0 4px 16px rgba(46,160,67,0.4); }

/* Tables */
.dataframe { background: #161b22 !important; color: #e6edf3 !important; }

/* Hide Streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Load assets ──────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    for name, fname in [
        ("Logistic Regression", "logistic_regression"),
        ("Decision Tree",       "decision_tree"),
        ("Random Forest",       "random_forest"),
        ("Best Model",          "best_model"),
    ]:
        path = f"models/{fname}.pkl"
        if os.path.exists(path):
            models[name] = joblib.load(path)
    scaler   = joblib.load("models/scaler.pkl")
    features = joblib.load("models/feature_cols.pkl")
    with open("models/results.json") as f:
        results = json.load(f)
    return models, scaler, features, results

@st.cache_data
def load_data():
    return pd.read_csv("data/processed_data.csv")

try:
    models, scaler, feature_cols, results_json = load_models()
    df = load_data()
    models_ready = True
except Exception as e:
    st.error(f"⚠️ Models not found. Please run `python train_model.py` first.\n\n{e}")
    models_ready = False
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💳 Credit Score AI")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview", "📊 Data Analysis", "🤖 Model Performance", "🔮 Predict"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Dataset**")
    c1, c2 = st.columns(2)
    c1.metric("Samples", f"{len(df):,}")
    c2.metric("Features", len(feature_cols))
    good = int(df["credit_risk"].sum())
    bad  = len(df) - good
    c1.metric("Good Risk", good)
    c2.metric("Bad Risk",  bad)
    st.markdown("---")
    best_name = results_json["best_model"]
    st.markdown(f"**Best Model**  \n`{best_name}`")
    best_auc = results_json["results"][best_name]["roc_auc"]
    st.metric("ROC-AUC", f"{best_auc:.4f}")


# ════════════════════════════════════════════════════════════════
# PAGE 1 – OVERVIEW
# ════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("<h1 style='color:#58a6ff;margin-bottom:4px'>Credit Scoring Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:1.1rem'>ML-powered creditworthiness classification using financial history</p>", unsafe_allow_html=True)
    st.markdown("---")

    # KPI row
    cols = st.columns(4)
    metrics_map = [
        ("Accuracy",  results_json["results"][best_name]["accuracy"],  "✅"),
        ("Precision", results_json["results"][best_name]["precision"], "🎯"),
        ("Recall",    results_json["results"][best_name]["recall"],    "📡"),
        ("F1-Score",  results_json["results"][best_name]["f1"],        "⚡"),
    ]
    for col, (label, val, icon) in zip(cols, metrics_map):
        col.metric(f"{icon} {label}", f"{val:.1%}")

    st.markdown("---")

    # Info cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class='card'>
        <h3>🎯 Objective</h3>
        <p style='color:#8b949e'>Predict whether a loan applicant is a <b style='color:#3fb950'>Good</b> or <b style='color:#f85149'>Bad</b> credit risk based on their financial profile.</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='card'>
        <h3>🤖 Algorithms</h3>
        <ul style='color:#8b949e;padding-left:18px'>
          <li>Logistic Regression</li>
          <li>Decision Tree</li>
          <li>Random Forest</li>
        </ul>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='card'>
        <h3>📐 Features Used</h3>
        <ul style='color:#8b949e;padding-left:18px'>
          <li>Income & Debt levels</li>
          <li>Credit & Payment history</li>
          <li>Loan amount & utilization</li>
        </ul>
        </div>""", unsafe_allow_html=True)

    # Model comparison bar chart
    st.markdown("<div class='section-header'>Model Comparison</div>", unsafe_allow_html=True)
    model_names = list(results_json["results"].keys())
    metric_opts = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    sel_metric  = st.selectbox("Select metric", metric_opts, format_func=lambda x: x.upper().replace("_", "-"))
    vals = [results_json["results"][m][sel_metric] for m in model_names]

    fig = go.Figure(go.Bar(
        x=model_names, y=vals,
        marker_color=["#58a6ff", "#3fb950", "#f78166"],
        text=[f"{v:.3f}" for v in vals], textposition="auto",
    ))
    fig.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
        font_color="#e6edf3", yaxis_range=[min(vals)-0.05, 1.0],
        height=320, margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(gridcolor="#21262d"), xaxis=dict(gridcolor="#21262d"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 2 – DATA ANALYSIS (EDA)
# ════════════════════════════════════════════════════════════════
elif page == "📊 Data Analysis":
    st.markdown("<h2 style='color:#58a6ff'>Exploratory Data Analysis</h2>", unsafe_allow_html=True)
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Distributions", "🔥 Correlation", "💰 Income vs Risk", "📋 Raw Data"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x="income", color="credit_risk",
                               color_discrete_map={1: "#3fb950", 0: "#f85149"},
                               nbins=40, barmode="overlay", opacity=0.75,
                               title="Income Distribution by Risk Class",
                               labels={"credit_risk": "Credit Risk", "income": "Annual Income ($)"})
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                              font_color="#e6edf3", height=320,
                              legend=dict(bgcolor="#161b22"))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(df, x="loan_amount", color="credit_risk",
                               color_discrete_map={1: "#3fb950", 0: "#f85149"},
                               nbins=40, barmode="overlay", opacity=0.75,
                               title="Loan Amount Distribution by Risk Class",
                               labels={"credit_risk": "Credit Risk", "loan_amount": "Loan Amount ($)"})
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                              font_color="#e6edf3", height=320,
                              legend=dict(bgcolor="#161b22"))
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig = px.box(df, x="credit_history", y="income", color="credit_risk",
                         color_discrete_map={1: "#3fb950", 0: "#f85149"},
                         title="Income by Credit History",
                         labels={"credit_history": "Credit History (0=Poor, 2=Good)"})
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                              font_color="#e6edf3", height=320,
                              legend=dict(bgcolor="#161b22"))
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = px.scatter(df, x="debt_to_income", y="credit_utilization",
                             color=df["credit_risk"].map({1:"Good Risk", 0:"Bad Risk"}),
                             color_discrete_map={"Good Risk":"#3fb950","Bad Risk":"#f85149"},
                             title="Debt-to-Income vs Credit Utilization",
                             opacity=0.5, size_max=6)
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                              font_color="#e6edf3", height=320,
                              legend=dict(bgcolor="#161b22"))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        num_cols = ["age","income","loan_amount","existing_debts",
                    "credit_utilization","debt_to_income","loan_to_income","credit_risk"]
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues",
                    linewidths=0.5, linecolor="#21262d",
                    annot_kws={"size": 8}, ax=ax)
        ax.tick_params(colors="#8b949e", labelsize=8)
        plt.title("Feature Correlation Matrix", color="#e6edf3", pad=12)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        fig = px.violin(df, x=df["credit_risk"].map({1:"Good Risk",0:"Bad Risk"}),
                        y="income", color=df["credit_risk"].map({1:"Good Risk",0:"Bad Risk"}),
                        color_discrete_map={"Good Risk":"#3fb950","Bad Risk":"#f85149"},
                        box=True, points="outliers",
                        title="Income Distribution: Good vs Bad Risk")
        fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                          font_color="#e6edf3", height=420,
                          legend=dict(bgcolor="#161b22"))
        st.plotly_chart(fig, use_container_width=True)

        pie_data = df["credit_risk"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=["Good Risk ✅", "Bad Risk ❌"],
            values=[pie_data[1], pie_data[0]],
            marker=dict(colors=["#3fb950","#f85149"]),
            hole=0.55,
        ))
        fig2.update_layout(paper_bgcolor="#0d1117", font_color="#e6edf3",
                           height=300, title="Credit Risk Class Distribution")
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        st.dataframe(df.head(100).style.set_properties(**{
            "background-color": "#161b22",
            "color": "#e6edf3",
            "border": "1px solid #21262d",
        }), use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 3 – MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("<h2 style='color:#58a6ff'>Model Performance</h2>", unsafe_allow_html=True)
    st.markdown("---")

    # Metrics table
    metric_rows = []
    for m_name, m_vals in results_json["results"].items():
        metric_rows.append({
            "Model": m_name,
            "Accuracy":  f"{m_vals['accuracy']:.4f}",
            "Precision": f"{m_vals['precision']:.4f}",
            "Recall":    f"{m_vals['recall']:.4f}",
            "F1-Score":  f"{m_vals['f1']:.4f}",
            "ROC-AUC":   f"{m_vals['roc_auc']:.4f}",
        })
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Confusion Matrix (Best Model)**")
        if os.path.exists("models/confusion_matrix.png"):
            st.image("models/confusion_matrix.png", use_column_width=True)

    with col2:
        st.markdown("**Feature Importance (Random Forest)**")
        if os.path.exists("models/feature_importance.png"):
            st.image("models/feature_importance.png", use_column_width=True)

    # Radar chart of all models
    st.markdown("---")
    st.markdown("<div class='section-header'>Multi-Metric Radar</div>", unsafe_allow_html=True)
    cats = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    colors_map = ["#58a6ff", "#3fb950", "#f78166"]
    fig = go.Figure()
    for i, (m_name, m_vals) in enumerate(results_json["results"].items()):
        vals_radar = [m_vals["accuracy"], m_vals["precision"],
                      m_vals["recall"], m_vals["f1"], m_vals["roc_auc"]]
        vals_radar.append(vals_radar[0])
        fig.add_trace(go.Scatterpolar(
            r=vals_radar, theta=cats + [cats[0]],
            fill="toself", name=m_name,
            line_color=colors_map[i], opacity=0.7,
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="#161b22",
            radialaxis=dict(visible=True, range=[0.85, 1.0], gridcolor="#21262d", color="#8b949e"),
            angularaxis=dict(gridcolor="#21262d", color="#8b949e"),
        ),
        paper_bgcolor="#0d1117", font_color="#e6edf3",
        height=420, legend=dict(bgcolor="#161b22"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 4 – PREDICT
# ════════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    st.markdown("<h2 style='color:#58a6ff'>Credit Risk Prediction</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e'>Enter applicant's financial details to get an instant credit risk assessment.</p>", unsafe_allow_html=True)
    st.markdown("---")

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("<div class='section-header'>Applicant Information</div>", unsafe_allow_html=True)

        age        = st.slider("Age", 18, 70, 35, help="Applicant's age in years")
        income     = st.number_input("Annual Income ($)", 10000, 300000, 55000, step=1000)
        loan_amount= st.number_input("Loan Amount ($)", 500, 100000, 15000, step=500)
        debts      = st.number_input("Existing Debts ($)", 0, 80000, 8000, step=500)

        credit_hist_label = st.selectbox("Credit History", ["Poor", "Fair", "Good"])
        pay_hist_label    = st.selectbox("Payment History", ["Poor", "Fair", "Good"])
        credit_util       = st.slider("Credit Utilization (%)", 0, 100, 35,
                                      help="What % of credit limit is currently used") / 100.0

        model_choice = st.selectbox("Choose Model",
                                    ["Logistic Regression", "Decision Tree", "Random Forest"])

        predict_btn = st.button("🔍 Analyse Credit Risk")

    with col_result:
        if predict_btn:
            label_map = {"Poor": 0, "Fair": 1, "Good": 2}
            ch  = label_map[credit_hist_label]
            ph  = label_map[pay_hist_label]
            dti = debts / income if income > 0 else 0
            lti = loan_amount / income if income > 0 else 0

            input_df = pd.DataFrame([{
                "age": age,
                "income": income,
                "loan_amount": loan_amount,
                "existing_debts": debts,
                "credit_history": ch,
                "payment_history": ph,
                "credit_utilization": credit_util,
                "debt_to_income": round(dti, 4),
                "loan_to_income": round(lti, 4),
            }])

            input_scaled = scaler.transform(input_df[feature_cols])
            chosen_model = models[model_choice]
            pred         = chosen_model.predict(input_scaled)[0]
            proba        = chosen_model.predict_proba(input_scaled)[0]

            good_prob = proba[1]
            bad_prob  = proba[0]

            if pred == 1:
                st.markdown(f"""
                <div class='result-good'>
                  <h1>✅ GOOD CREDIT RISK</h1>
                  <p>Loan likely to be repaid on time</p>
                  <h2 style='color:#3fb950;margin:16px 0 4px'>{good_prob:.1%}</h2>
                  <p>Confidence Score</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='result-bad'>
                  <h1>❌ BAD CREDIT RISK</h1>
                  <p>High probability of loan default</p>
                  <h2 style='color:#f85149;margin:16px 0 4px'>{bad_prob:.1%}</h2>
                  <p>Risk Confidence</p>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(good_prob * 100, 1),
                title={"text": "Good Credit Probability", "font": {"color": "#8b949e"}},
                number={"suffix": "%", "font": {"color": "#e6edf3", "size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
                    "bar": {"color": "#3fb950" if pred == 1 else "#f85149"},
                    "bgcolor": "#161b22",
                    "bordercolor": "#21262d",
                    "steps": [
                        {"range": [0, 40],  "color": "#2d0f0f"},
                        {"range": [40, 60], "color": "#1a1a2e"},
                        {"range": [60, 100],"color": "#0d2818"},
                    ],
                    "threshold": {"line": {"color": "#58a6ff", "width": 3},
                                  "thickness": 0.75, "value": 50},
                },
            ))
            fig.update_layout(paper_bgcolor="#0d1117", font_color="#e6edf3",
                              height=270, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

            # Engineered feature summary
            st.markdown("<div class='section-header'>Financial Ratios</div>", unsafe_allow_html=True)
            r1, r2 = st.columns(2)
            r1.metric("Debt-to-Income Ratio", f"{dti:.2%}",
                      delta="⚠️ High" if dti > 0.40 else "✅ Healthy",
                      delta_color="inverse" if dti > 0.40 else "normal")
            r2.metric("Loan-to-Income Ratio", f"{lti:.2%}",
                      delta="⚠️ High" if lti > 0.35 else "✅ Healthy",
                      delta_color="inverse" if lti > 0.35 else "normal")
            r1.metric("Credit Utilization", f"{credit_util:.1%}",
                      delta="⚠️ High" if credit_util > 0.50 else "✅ OK",
                      delta_color="inverse" if credit_util > 0.50 else "normal")
            r2.metric("Model Used", model_choice)

        else:
            st.markdown("""
            <div style='display:flex;flex-direction:column;align-items:center;justify-content:center;height:400px;color:#8b949e;text-align:center'>
              <div style='font-size:4rem'>🔮</div>
              <h3 style='color:#58a6ff;margin:16px 0 8px'>Ready to Analyse</h3>
              <p>Fill in the applicant details on the left<br>and click <b>Analyse Credit Risk</b></p>
            </div>
            """, unsafe_allow_html=True)
