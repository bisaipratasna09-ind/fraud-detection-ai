# %% [markdown]
# # Day 2 — Data Pipeline & SMOTE
# **Run from project root :** `python notebooks/02_pipeline.py`
# **Purpose :** Scale features, create stratified train/test split,
# apply SMOTE **only** to the training set to prevent data leakage.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA   = Path('data/creditcard.csv')
OUT    = Path('outputs'); OUT.mkdir(exist_ok=True)
MODELS = Path('models');  MODELS.mkdir(exist_ok=True)

plt.rcParams.update({'figure.facecolor': 'white', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25})

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA)

feature_cols = [c for c in df.columns if c != 'Class']  # 30 features
X = df[feature_cols].values
y = df['Class'].values
print(f"  Features : {len(feature_cols)} columns")
print(f"  Samples  : {len(X):,}")

# ── Scale ALL features ────────────────────────────────────────────────────────
# V1-V28 are PCA-transformed by Kaggle (already centered but not unit variance).
# Time and Amount are raw and need scaling. We scale ALL for consistency.
print("\nFitting StandardScaler on full dataset...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, MODELS / 'scaler.joblib')
np.save(MODELS / 'feature_cols.npy', np.array(feature_cols))
print("  Saved: models/scaler.joblib")
print("  Saved: models/feature_cols.npy")

# %% [markdown]
# ## Stratified Train/Test Split
# We split BEFORE SMOTE. This is the single most important data-handling rule
# in imbalanced learning.
#
# **Why it matters:** If you apply SMOTE before splitting, synthetic fraud
# samples from the training set leak into the test set. Your test metrics
# then measure performance on artificially-easy synthetic samples, not the
# real-world distribution. This is data leakage.

# %%
print("\nStratified train/test split (80% / 20%)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # Preserves the 0.172% fraud rate in both sets
)
print(f"  Train set : {X_train.shape[0]:,} samples  |  fraud: {y_train.sum()}")
print(f"  Test set  : {X_test.shape[0]:,} samples  |  fraud: {y_test.sum()}")

# %% [markdown]
# ## SMOTE — Synthetic Minority Oversampling Technique
# SMOTE creates synthetic fraud samples by interpolating between existing
# fraud examples in feature space. We apply it ONLY to the training set.
#
# Inductive bias of SMOTE: it assumes the decision boundary is smooth
# around existing minority examples — new synthetic samples are placed
# along line segments connecting real minority-class nearest neighbors.

# %%
print("\nApplying SMOTE to training data only...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"  Before SMOTE — Legit: {(y_train==0).sum():,}  |  Fraud: {y_train.sum()}")
print(f"  After  SMOTE — Legit: {(y_train_sm==0).sum():,}  |  Fraud: {y_train_sm.sum()}")
print(f"  New class balance: 50/50")

# ── Save processed data ───────────────────────────────────────────────────────
np.save(MODELS / 'X_train_sm.npy', X_train_sm)
np.save(MODELS / 'y_train_sm.npy', y_train_sm)
np.save(MODELS / 'X_test.npy',     X_test)
np.save(MODELS / 'y_test.npy',     y_test)
print("\n  Saved all processed arrays to models/")

# %% [markdown]
# ## Visualise: Before vs After SMOTE

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Class Balance: Before vs After SMOTE (Training Set)',
             fontsize=13, fontweight='bold')

for ax, (y_data, title) in zip(axes,
        [(y_train, 'Before SMOTE\n(raw training set)'),
         (y_train_sm, 'After SMOTE\n(balanced training set)')]):
    counts = np.bincount(y_data.astype(int))
    bars = ax.bar(['Legitimate', 'Fraud'], counts,
                  color=['#378ADD', '#E24B4A'], width=0.45, edgecolor='white')
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Count')
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(counts)*0.01,
                f'{cnt:,}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(OUT / '02_smote_comparison.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/02_smote_comparison.png")

print("\n" + "="*50)
print("PIPELINE SUMMARY")
print("="*50)
print(f"  X_train_sm : {X_train_sm.shape}  (SMOTE-balanced)")
print(f"  X_test     : {X_test.shape}  (original distribution)")
print(f"  Features   : {feature_cols[:5]} ... (30 total)")
print("="*50)
print("\nRun next: python notebooks/03_classical_ml.py")
