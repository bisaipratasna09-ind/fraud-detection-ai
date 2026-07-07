# %% [markdown]
# # Day 8 — SHAP Feature Attribution & Explainability
# **Run from project root :** `python notebooks/07_explainability.py`
# **Purpose :** Explain individual and global model predictions using SHAP
# (SHapley Additive exPlanations). Required for EU AI Act Article 13 compliance.
#
# **Estimated runtime :** 2–4 minutes (SHAP on 500 test samples)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

import shap

OUT    = Path('outputs'); OUT.mkdir(exist_ok=True)
MODELS = Path('models')

plt.rcParams.update({'figure.facecolor': 'white'})

print("Loading model and test data...")
# Use Optuna-tuned model if available, else fall back to best classical
if (MODELS / 'best_rf_tuned.joblib').exists():
    model = joblib.load(MODELS / 'best_rf_tuned.joblib')
    model_label = 'Random Forest (Optuna-tuned)'
else:
    model = joblib.load(MODELS / 'best_classical_model.joblib')
    model_label = joblib.load(MODELS / 'best_model_name.joblib')

X_test  = np.load(MODELS / 'X_test.npy')
y_test  = np.load(MODELS / 'y_test.npy')
feature_cols = np.load(MODELS / 'feature_cols.npy', allow_pickle=True).tolist()

print(f"  Model     : {model_label}")
print(f"  Test set  : {X_test.shape}")
print(f"  Features  : {len(feature_cols)}")

# %% [markdown]
# ## SHAP Sample
# Computing SHAP values for TreeExplainer is fast but we still use 500
# samples to keep runtime under 4 minutes and plots readable.

# %%
np.random.seed(42)
sample_idx = np.random.choice(len(X_test), size=min(500, len(X_test)), replace=False)
X_sample   = X_test[sample_idx]
y_sample   = y_test[sample_idx]

print(f"\nUsing {len(X_sample)} test samples for SHAP analysis")
print(f"  Fraud in sample: {y_sample.sum()}")

# %% [markdown]
# ## TreeExplainer
# TreeExplainer uses a polynomial-time exact algorithm for tree-based models.
# SHAP value φ_i for feature i = feature i's contribution to moving the
# prediction from the base value (average prediction) to the actual prediction.
#
# **Key property:** ∑φ_i = f(x) - E[f(x)]
# The sum of all SHAP values equals the difference between prediction and mean.

# %%
print("\nComputing SHAP values (TreeExplainer)...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# For sklearn RF (binary classification), shap_values is a list: [class_0, class_1]
if isinstance(shap_values, list):
    sv          = shap_values[1]   # Class 1 = fraud
    base_value  = explainer.expected_value[1]
else:
    sv         = shap_values
    base_value = explainer.expected_value

print(f"  SHAP values shape : {sv.shape}")
print(f"  Base value (E[f]) : {base_value[1]:.4f}  ← model's average fraud probability")

# %% [markdown]
# ## Plot 1 — Global Feature Importance (Summary Plot)
# Each dot = one transaction. Feature rank = mean |SHAP value|.
# Red = high feature value, Blue = low feature value.
# Position on x-axis = how much this feature value pushes the prediction
# toward fraud (right) or legitimate (left).

# %%
print("\nGenerating SHAP summary plot...")
plt.figure(figsize=(10, 8))
shap.summary_plot(sv[:, :, 1], X_sample, feature_names=feature_cols, show=False,
                  plot_size=None, max_display=15)
plt.title('SHAP Summary Plot — Global Feature Importance\n'
          '(fraud detection model)', fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(OUT / '07_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/07_shap_summary.png")

# %% [markdown]
# ## Plot 2 — Bar Plot (Mean |SHAP|)
# Clean bar chart of mean absolute SHAP values — best for README display.

# %%
mean_abs_shap = pd.Series(np.abs(sv[:, :, 1]).mean(axis=0), index=feature_cols).sort_values(ascending=False)
top_n = 12

fig, ax = plt.subplots(figsize=(10, 6))
colors_bar = ['#E24B4A' if i < 3 else '#378ADD' for i in range(top_n)]
ax.barh(mean_abs_shap.index[:top_n][::-1],
        mean_abs_shap.values[:top_n][::-1],
        color=colors_bar[::-1], edgecolor='white')
ax.set_xlabel('Mean |SHAP value| (average impact on fraud prediction)')
ax.set_title('Top Feature Importances (SHAP)\nRed = top 3 most important',
             fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / '07_shap_bar.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/07_shap_bar.png")

print(f"\nTop 5 features by SHAP importance:")
for fname, importance in mean_abs_shap.head(5).items():
    print(f"  {fname:10}: mean|SHAP| = {importance:.4f}")

# %% [markdown]
# ## Plot 3 — Force Plot for Single Fraud Transaction
# Shows forces pushing TOWARD fraud (red) and AWAY from fraud (blue)
# for one individual transaction. This is the explainability deliverable
# for individual decisions required by EU AI Act Article 13.

# %%
print("\nGenerating force plot for single transaction...")
# Find a fraud example if available, else use the highest-risk example
fraud_idx_in_sample = np.where(y_sample == 1)[0]
if len(fraud_idx_in_sample) > 0:
    explain_idx = fraud_idx_in_sample[0]
else:
    explain_idx = np.argmax(model.predict_proba(X_sample)[:, 1])

y_prob_sample = model.predict_proba(X_sample)[:, 1]
pred_prob     = y_prob_sample[explain_idx]
true_label    = 'FRAUD' if y_sample[explain_idx] == 1 else 'LEGIT'

print(f"  Explaining transaction {explain_idx}:")
print(f"    True label      : {true_label}")
print(f"    Model prediction: {pred_prob:.4f} fraud probability")

plt.figure(figsize=(20, 3))
shap.force_plot(
    base_value[1],
    sv[explain_idx, :, 1],
    X_sample[explain_idx],
    feature_names=feature_cols,
    matplotlib=True,
    show=False
)
plt.title(f'Force Plot — Transaction #{explain_idx}  '
          f'(True: {true_label}, Predicted: {pred_prob:.3f})',
          fontsize=10, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUT / '07_shap_force.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/07_shap_force.png")

# %% [markdown]
# ## Plot 4 — Dependence Plot for Top Feature

# %%
top_feature = mean_abs_shap.index[0]
top_idx     = feature_cols.index(top_feature)
print(f"\nDependence plot for top feature: {top_feature}")

fig, ax = plt.subplots(figsize=(9, 5))
sc = ax.scatter(X_sample[:, top_idx], sv[:, top_idx, 1],
                c=X_sample[:, top_idx], cmap='coolwarm',
                alpha=0.5, s=12, edgecolors='none')
plt.colorbar(sc, ax=ax, label=f'{top_feature} value')
ax.axhline(0, color='black', lw=0.8, linestyle='--')
ax.set_xlabel(f'{top_feature} (scaled)')
ax.set_ylabel(f'SHAP value for {top_feature}')
ax.set_title(f'SHAP Dependence: {top_feature}\n'
             'Negative values → increases fraud probability', fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / f'07_shap_dependence_{top_feature}.png', dpi=150, bbox_inches='tight')
plt.show(); print(f"Saved: outputs/07_shap_dependence_{top_feature}.png")

# %% [markdown]
# ## Summary

# %%
print("\n" + "="*60)
print("EXPLAINABILITY SUMMARY")
print("="*60)
print(f"\n  Model explained: {model_label}")
print(f"  Base value (avg fraud prob): {base_value[1]:.4f}")
print(f"\n  Top 10 features by global SHAP importance:")
for i, (fname, importance) in enumerate(mean_abs_shap.head(10).items(), 1):
    bar = "█" * int(importance / mean_abs_shap.max() * 20)
    print(f"  {i:2}. {fname:10}  {bar:<20}  {importance:.4f}")
print(f"\n  Generated outputs:")
print(f"    outputs/07_shap_summary.png  ← beeswarm summary (best for README)")
print(f"    outputs/07_shap_bar.png      ← bar chart importance")
print(f"    outputs/07_shap_force.png    ← single transaction explanation")
print(f"\n  EU AI Act context:")
print(f"    These plots satisfy Article 13 transparency requirements for")
print(f"    AI systems used in financial decision-making.")
print("\nRun next: streamlit run app.py")
