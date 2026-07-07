"""
Fraud Detection Intelligence Engine — Streamlit Dashboard
Run from project root: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS  = Path('models')
OUTPUTS = Path('outputs')

# ── Load resources (cached) ───────────────────────────────────────────────────
@st.cache_resource
def load_model_bundle():
    bundle = {}

    # Load the best available model
    if (MODELS / 'best_rf_tuned.joblib').exists():
        bundle['model']      = joblib.load(MODELS / 'best_rf_tuned.joblib')
        bundle['model_name'] = 'Random Forest (Optuna-Tuned)'
    elif (MODELS / 'best_classical_model.joblib').exists():
        bundle['model']      = joblib.load(MODELS / 'best_classical_model.joblib')
        name_path = MODELS / 'best_model_name.joblib'
        bundle['model_name'] = joblib.load(name_path) if name_path.exists() else 'Best Classifier'
    else:
        bundle['model'] = None

    # Scaler and threshold
    if (MODELS / 'scaler.joblib').exists():
        bundle['scaler'] = joblib.load(MODELS / 'scaler.joblib')
    if (MODELS / 'optimal_threshold.npy').exists():
        bundle['threshold'] = float(np.load(MODELS / 'optimal_threshold.npy'))
    else:
        bundle['threshold'] = 0.5

    # Feature column order (30 features)
    if (MODELS / 'feature_cols.npy').exists():
        bundle['feature_cols'] = np.load(MODELS / 'feature_cols.npy', allow_pickle=True).tolist()
    else:
        bundle['feature_cols'] = (['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'])

    return bundle


@st.cache_data
def load_comparison_df():
    for fname in ['06_final_comparison.csv', '03_model_comparison.csv']:
        path = OUTPUTS / fname
        if path.exists():
            return pd.read_csv(path, index_col=0)
    return None


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa; border-radius: 8px;
        padding: 1rem 1.25rem; border-left: 4px solid #378ADD;
    }
    .fraud-alert {
        background: #fff3f3; border-radius: 8px;
        padding: 1rem; border-left: 4px solid #E24B4A;
    }
    .safe-card {
        background: #f0fff4; border-radius: 8px;
        padding: 1rem; border-left: 4px solid #1D9E75;
    }
    .stMetric { background: #f8f9fa; border-radius: 6px; padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Fraud Detection\nIntelligence Engine")
    st.markdown("---")
    page = st.radio(
        "Navigate to",
        ["🏠  Transaction Analyzer", "📊  Model Comparison", "🧠  SHAP Explanation"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Dataset: Kaggle Credit Card Fraud")
    st.caption("284,807 transactions · 492 fraud cases")
    st.caption("Class imbalance: 0.172%")
    st.markdown("---")
    st.caption("**Run order:**")
    st.caption("1. `01_eda.py`")
    st.caption("2. `02_pipeline.py`")
    st.caption("3. `03_classical_ml.py`")
    st.caption("4. `04_concept_learning.py`")
    st.caption("5. `05_ann_bayesian.py`")
    st.caption("6. `06_optuna_hpo.py`")
    st.caption("7. `07_explainability.py`")

bundle = load_model_bundle()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — TRANSACTION ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Transaction Analyzer":
    st.title("Transaction Analyzer")
    st.markdown("Adjust the transaction features and get a real-time fraud probability score.")

    if bundle.get('model') is None:
        st.warning("⚠  No trained model found.")
        st.info("Run the notebooks in order, starting with `python notebooks/03_classical_ml.py`")
        st.stop()

    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("Active Model",    bundle['model_name'])
    col_info2.metric("Decision Threshold", f"{bundle['threshold']:.3f}  (Bayes-optimal)")
    col_info3.metric("Training Data",   "SMOTE-balanced (50/50)")

    st.markdown("---")

    # Feature sliders
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🔴 Top fraud indicators")
        st.caption("Negative V14/V12 values are strong fraud signals (see SHAP page).")
        v14 = st.slider("V14",  -15.0, 10.0,  0.0, 0.1)
        v12 = st.slider("V12",  -15.0, 10.0,  0.0, 0.1)
        v10 = st.slider("V10",  -10.0, 15.0,  0.0, 0.1)
        v17 = st.slider("V17",  -15.0, 10.0,  0.0, 0.1)

    with col2:
        st.subheader("🟡 Secondary indicators")
        v11 = st.slider("V11",  -10.0, 15.0,  0.0, 0.1)
        v4  = st.slider("V4",    -5.0, 15.0,  0.0, 0.1)
        v3  = st.slider("V3",   -10.0, 10.0,  0.0, 0.1)
        v7  = st.slider("V7",   -10.0, 10.0,  0.0, 0.1)

    with col3:
        st.subheader("💳 Transaction details")
        amount   = st.number_input("Amount ($)", 0.0, 25000.0, 100.0, 10.0)
        time_hrs = st.slider("Time (hours into 48h period)", 0.0, 48.0, 24.0, 0.5)

        st.markdown("---")
        st.markdown("**Try these known-fraud profiles:**")
        fraud_preset = st.button("🔴 Load High-Risk Profile")
        legit_preset = st.button("🟢 Load Low-Risk Profile")

    # Presets
    if fraud_preset:
        st.session_state['v14'] = -8.0; st.session_state['v12'] = -7.0
        st.rerun()
    if legit_preset:
        st.session_state['v14'] = 1.5; st.session_state['v12'] = 2.0
        st.rerun()

    if st.button("🔍  Analyze Transaction", type="primary", use_container_width=True):
        # Build feature vector (30 features in correct order)
        feature_map = {
            'Time': time_hrs * 3600,
            'V3':  v3,  'V4': v4,   'V7': v7,   'V10': v10,
            'V11': v11, 'V12': v12, 'V14': v14, 'V17': v17,
            'Amount': amount,
        }
        x = np.zeros((1, 30))
        for feat, val in feature_map.items():
            if feat in bundle['feature_cols']:
                idx = bundle['feature_cols'].index(feat)
                x[0, idx] = val

        # Scale
        if 'scaler' in bundle:
            x_scaled = bundle['scaler'].transform(x)
        else:
            x_scaled = x

        prob     = bundle['model'].predict_proba(x_scaled)[0, 1]
        is_fraud = prob >= bundle['threshold']

        st.markdown("---")
        st.subheader("Analysis Result")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Fraud Probability",  f"{prob:.1%}")
        r2.metric("Threshold",          f"{bundle['threshold']:.3f}")
        r3.metric("Risk Score",         f"{prob * 100:.1f} / 100")
        r4.metric("Decision",           "⚠ FLAG" if is_fraud else "✓ APPROVE")

        if is_fraud:
            st.markdown(
                f'<div class="fraud-alert"><strong>⚠ FLAGGED FOR REVIEW</strong><br>'
                f'Fraud probability {prob:.1%} exceeds Bayesian threshold {bundle["threshold"]:.3f}.'
                f'<br>Recommended action: Hold transaction. Notify fraud team.'
                f'</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="safe-card"><strong>✓ TRANSACTION APPROVED</strong><br>'
                f'Fraud probability {prob:.1%} is below threshold {bundle["threshold"]:.3f}.'
                f'</div>', unsafe_allow_html=True)

        # Probability gauge bar
        fig, ax = plt.subplots(figsize=(10, 1.2))
        ax.barh(['Fraud Probability'], [prob],
                color='#E24B4A' if is_fraud else '#1D9E75', height=0.5)
        ax.barh(['Fraud Probability'], [1 - prob], left=[prob],
                color='#e9ecef', height=0.5)
        ax.axvline(bundle['threshold'], color='#333', linestyle='--', lw=1.5,
                   label=f"Threshold = {bundle['threshold']:.3f}")
        ax.set_xlim(0, 1); ax.set_xlabel('Fraud Probability')
        ax.legend(loc='upper right', fontsize=9)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Model Comparison":
    st.title("Model Comparison")
    st.markdown("All classifiers trained on the same SMOTE-balanced training set "
                "and evaluated on the **held-out test set (56,961 transactions, original distribution)**.")

    df_comp = load_comparison_df()
    if df_comp is None:
        st.warning("Results not found. Run `python notebooks/03_classical_ml.py` first.")
        st.stop()

    metrics = ['F1', 'AUC', 'Precision', 'Recall']
    available = [m for m in metrics if m in df_comp.columns]
    df_show = df_comp[available + (['Train_Time_s'] if 'Train_Time_s' in df_comp.columns else [])]
    df_show = df_show.sort_values('AUC', ascending=False)

    rename = {'F1': 'F1 Score', 'AUC': 'AUC-ROC', 'Train_Time_s': 'Train Time (s)'}
    df_display = df_show.rename(columns=rename)

    st.dataframe(
        df_display.style
            .highlight_max(axis=0, subset=[rename.get(m, m) for m in available], color='#c8f0d4')
            .format(lambda x: f"{x:.4f}" if isinstance(x, float) else x),
        use_container_width=True, height=300
    )

    # AUC bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    best_idx = df_show['AUC'].idxmax()
    bar_colors = ['#E24B4A' if idx == best_idx else '#378ADD' for idx in df_show.index]
    bars = ax.barh(df_show.index, df_show['AUC'], color=bar_colors, edgecolor='white')
    ax.set_xlabel('AUC-ROC Score', fontsize=11)
    ax.set_title('AUC-ROC by Model  (best in red)', fontsize=13, fontweight='bold')
    lim_min = max(0, df_show['AUC'].min() - 0.05)
    ax.set_xlim(lim_min, 1.02)
    for bar, val in zip(bars, df_show['AUC']):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Inductive bias table
    st.markdown("---")
    st.subheader("Inductive Bias Reference")
    st.markdown("*Every model assumes something about the data. Documenting this is what "
                "separates a thoughtful ML engineer from someone who just calls `.fit()`.*")
    bias_rows = [
        ['Logistic Regression', 'Linear decision boundary; additive log-odds contributions'],
        ['KNN (k=7)',           'Smoothness: nearby points share labels; no global model'],
        ['Decision Tree',       'Axis-aligned splits; Occam\'s Razor (shorter = better)'],
        ['Random Forest',       'Bagged diverse trees; variance reduction by averaging'],
        ['SVM (RBF)',           'Max-margin hyperplane in kernel space; Structural Risk Min.'],
        ['Gaussian NB',         'Conditional feature independence; Bayesian posterior update'],
    ]
    st.dataframe(
        pd.DataFrame(bias_rows, columns=['Model', 'Inductive Bias']),
        use_container_width=True, hide_index=True
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SHAP EXPLANATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠  SHAP Explanation":
    st.title("SHAP Feature Attribution")
    st.markdown(
        "Explaining **why** the model flags transactions using "
        "**SHapley Additive exPlanations (SHAP)**. "
        "SHAP values are grounded in cooperative game theory: each feature's "
        "contribution is its average marginal effect across all possible feature orderings."
    )

    summary_path   = OUTPUTS / '07_shap_summary.png'
    bar_path       = OUTPUTS / '07_shap_bar.png'
    force_path     = OUTPUTS / '07_shap_force.png'

    if not summary_path.exists():
        st.warning("SHAP plots not found.")
        st.info("Run `python notebooks/07_explainability.py` to generate them.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Global Summary", "Feature Importance Bar", "Single Transaction"])

    with tab1:
        st.subheader("Beeswarm Summary Plot")
        st.image(str(summary_path), use_column_width=True)
        st.caption(
            "**How to read:** Each dot = one transaction in the test set. "
            "Features ranked by mean |SHAP value|. "
            "**Red** = high feature value, **Blue** = low feature value. "
            "**X-axis** = impact on fraud prediction "
            "(positive → pushes toward fraud, negative → pushes toward legitimate)."
        )

    with tab2:
        if bar_path.exists():
            st.subheader("Mean |SHAP Value| per Feature")
            st.image(str(bar_path), use_column_width=True)
            st.caption(
                "Mean absolute SHAP value across the test sample. "
                "This is the gold-standard measure of global feature importance for tree models — "
                "more reliable than Random Forest's built-in `feature_importances_` (Gini impurity), "
                "which is biased toward high-cardinality and continuous features."
            )

    with tab3:
        if force_path.exists():
            st.subheader("Force Plot — Single Transaction Explanation")
            st.image(str(force_path), use_column_width=True)
            st.caption(
                "**Red arrows** push toward fraud. **Blue arrows** push toward legitimate. "
                "Base value = model's average prediction (prior). "
                "Final output = base value + sum of all SHAP values."
            )
        else:
            st.info("Force plot not found. Re-run `07_explainability.py`.")

    st.markdown("---")
    st.subheader("📋  Regulatory Context")
    st.info(
        "**EU AI Act — Article 13 (Transparency):** AI systems deployed in high-risk sectors "
        "(credit scoring, fraud detection) must provide human-understandable explanations for "
        "decisions affecting individuals. SHAP force plots satisfy this by attributing each "
        "transaction decision to specific, ranked feature contributions.\n\n"
        "**US Federal Reserve SR 11-7 (Model Risk Management):** Requires financial institutions "
        "to document and validate model behaviour, including sensitivity to input features. "
        "SHAP summary plots serve as the sensitivity analysis artifact."
    )
