# %% [markdown]
# # Day 1 — Exploratory Data Analysis
# **Dataset :** Kaggle Credit Card Fraud Detection (creditcard.csv)
# **Run from project root :** `python notebooks/01_eda.py`
# **Purpose :** Understand class imbalance, feature distributions, and correlations.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA = Path('data/creditcard.csv')
OUT  = Path('outputs'); OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.spines.top': False,
    'axes.spines.right': False,  'axes.grid': True,
    'grid.alpha': 0.25,          'font.size': 11,
})
C = {'legit': '#378ADD', 'fraud': '#E24B4A'}

# ── Load ──────────────────────────────────────────────────────────────────────
if not DATA.exists():
    raise FileNotFoundError(
        f"\nDataset not found at: {DATA.absolute()}\n"
        "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
        "Place creditcard.csv inside the data/ folder.\n"
    )

print("Loading dataset...")
df = pd.read_csv(DATA)
print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Memory  : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print(f"  Nulls   : {df.isnull().sum().sum()}")

vc = df['Class'].value_counts()
fraud_pct = vc[1] / len(df) * 100
print(f"\nClass distribution:")
print(f"  Legitimate : {vc[0]:>7,}  ({100 - fraud_pct:.3f}%)")
print(f"  Fraud      : {vc[1]:>7,}  ({fraud_pct:.3f}%)")
print(f"  Ratio      : {vc[0]/vc[1]:.0f} legitimate per fraud")

# %% [markdown]
# ## Plot 1 — Class Imbalance
# The imbalance is extreme: only 0.172% of transactions are fraud.
# This means standard accuracy is USELESS — a model predicting everything as
# legitimate would score 99.83% accuracy. Always evaluate with F1, AUC, Recall.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Class Distribution — Extreme Imbalance (0.172% Fraud)',
             fontsize=13, fontweight='bold')

axes[0].bar(['Legitimate', 'Fraud'], [vc[0], vc[1]],
            color=[C['legit'], C['fraud']], width=0.45, edgecolor='white')
axes[0].set_ylabel('Transaction Count')
axes[0].set_title('Absolute Count')
for i, v in enumerate([vc[0], vc[1]]):
    axes[0].text(i, v + 1500, f'{v:,}', ha='center', fontweight='bold')

axes[1].pie([vc[0], vc[1]],
            labels=[f'Legitimate\n{100-fraud_pct:.3f}%', f'Fraud\n{fraud_pct:.3f}%'],
            colors=[C['legit'], C['fraud']], startangle=90,
            explode=(0, 0.12), wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('Proportional View')

plt.tight_layout()
plt.savefig(OUT / '01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/01_class_distribution.png")

# %% [markdown]
# ## Plot 2 — Transaction Amount by Class
# Fraud transactions tend to cluster at lower amounts — fraudsters avoid large
# transactions that trigger manual review. The median fraud amount is notably
# lower than the median legitimate amount.

# %%
legit = df[df['Class'] == 0]['Amount']
fraud = df[df['Class'] == 1]['Amount']

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
fig.suptitle('Transaction Amount: Fraud vs Legitimate', fontsize=13, fontweight='bold')

axes[0].hist(legit.clip(0, 500), bins=80, color=C['legit'], alpha=0.6,
             label='Legitimate', density=True)
axes[0].hist(fraud.clip(0, 500), bins=80, color=C['fraud'], alpha=0.7,
             label='Fraud', density=True)
axes[0].set_xlabel('Amount ($) — clipped at $500'); axes[0].set_ylabel('Density')
axes[0].set_title('Overlaid distributions'); axes[0].legend()

axes[1].boxplot([legit, fraud], tick_labels=['Legitimate', 'Fraud'],
                patch_artist=True,
                boxprops={'facecolor': 'lightblue', 'alpha': 0.7})
axes[1].set_ylabel('Amount ($)'); axes[1].set_ylim(0, 500)
axes[1].set_title('Boxplot (clipped at $500)')

plt.tight_layout()
plt.savefig(OUT / '01_amount_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"  Fraud median amount    : ${fraud.median():.2f}")
print(f"  Legitimate median amount: ${legit.median():.2f}")

# %% [markdown]
# ## Plot 3 — Time Pattern of Fraud
# Transactions span ~48 hours. Fraud incidents are scattered throughout
# but show some concentration in low-activity periods.

# %%
fig, ax = plt.subplots(figsize=(14, 4))
ax.scatter(df[df['Class']==0]['Time'] / 3600,
           df[df['Class']==0]['Amount'].clip(0, 2500),
           alpha=0.015, s=0.5, c=C['legit'], label='Legitimate')
ax.scatter(df[df['Class']==1]['Time'] / 3600,
           df[df['Class']==1]['Amount'].clip(0, 2500),
           alpha=0.6, s=6, c=C['fraud'], label='Fraud', zorder=5)
ax.set_xlabel('Time (hours)'); ax.set_ylabel('Amount ($, clipped)')
ax.set_title('Transaction Amount vs Time — Fraud Highlighted', fontweight='bold')
ax.legend(markerscale=5, fontsize=10)
plt.tight_layout()
plt.savefig(OUT / '01_time_scatter.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/01_time_scatter.png")

# %% [markdown]
# ## Plot 4 — Feature Correlation with Fraud Label
# Features most correlated with fraud (Class=1):
# V14, V12, V10 are NEGATIVELY correlated — lower values = higher fraud risk.
# These will be the top SHAP features in Day 8.

# %%
corr_target = df.drop('Class', axis=1).corrwith(df['Class']).sort_values()
top_features = corr_target.iloc[:10].tolist() + corr_target.iloc[-10:].tolist()
corr_top = corr_target[corr_target.index.isin(
    corr_target.nsmallest(10).index.tolist() + corr_target.nlargest(10).index.tolist()
)]

fig, ax = plt.subplots(figsize=(12, 6))
colors_bar = [C['legit'] if v < 0 else C['fraud'] for v in corr_top.sort_values().values]
ax.barh(corr_top.sort_values().index, corr_top.sort_values().values,
        color=colors_bar, edgecolor='white', height=0.7)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Pearson Correlation with Class (Fraud=1)')
ax.set_title('Top Feature Correlations with Fraud Label\n'
             'Red=positive (→ fraud), Blue=negative (→ fraud at low values)',
             fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / '01_correlations.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/01_correlations.png")

# %% [markdown]
# ## Key Findings Summary

# %%
print("\n" + "="*55)
print("EDA KEY FINDINGS")
print("="*55)
print(f"1. Extreme imbalance: {vc[0]/vc[1]:.0f}:1 ratio (legit:fraud)")
print(f"   → SMOTE required before training (Day 2)")
print(f"2. Fraud txns have LOWER median amounts: ${fraud.median():.2f}")
print(f"   Legitimate median: ${legit.median():.2f}")
print(f"3. Top fraud-predictive features: V14, V12, V10, V17")
print(f"   → Negative correlation = low values → fraud")
print(f"4. Zero missing values — no imputation needed")
print(f"5. Standard accuracy baseline (all-legit model): {100-fraud_pct:.2f}%")
print(f"   → This is USELESS. Use F1-score and AUC-ROC.")
print("="*55)
print("\nRun next: python notebooks/02_pipeline.py")
