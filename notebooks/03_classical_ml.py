# %% [markdown]
# # Day 3-4 — Classical ML Algorithm Suite
# **Run from project root :** `python notebooks/03_classical_ml.py`
# **Purpose :** Train, evaluate, and compare six classifiers. Document the
# inductive bias of each model — this is the conceptual core of the project.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LogisticRegression
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.naive_bayes     import GaussianNB
from sklearn.metrics         import (f1_score, roc_auc_score, precision_score,
                                     recall_score, confusion_matrix, roc_curve,
                                     classification_report)

OUT    = Path('outputs'); OUT.mkdir(exist_ok=True)
MODELS = Path('models')

plt.rcParams.update({'figure.facecolor': 'white', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25})

# ── Load processed data ───────────────────────────────────────────────────────
print("Loading processed data...")
X_train = np.load(MODELS / 'X_train_sm.npy')
y_train = np.load(MODELS / 'y_train_sm.npy')
X_test  = np.load(MODELS / 'X_test.npy')
y_test  = np.load(MODELS / 'y_test.npy')
feature_cols = np.load(MODELS / 'feature_cols.npy', allow_pickle=True).tolist()
print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")

# %% [markdown]
# ## Model Definitions + Inductive Bias
# Each model encodes a different assumption about the data generating process.
# Documenting this is what separates a thoughtful ML engineer from someone
# who just calls .fit().

# %%
# NOTE on SVM: SVC with RBF kernel is O(n²) memory and O(n³) time.
# Training on 450K+ SMOTE samples would take hours.
# We train on a 50K subsample — standard practice for kernel SVMs.
# For production-scale SVM, use sklearn's SGDClassifier(loss='hinge').
SVM_SAMPLE = 50_000

MODELS_DEF = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    'KNN (k=7)':           KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    'Decision Tree':       DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
    'SVM (RBF)':           SVC(kernel='rbf', probability=True, C=1.0, random_state=42),
    'Gaussian NB':         GaussianNB(),
}

INDUCTIVE_BIAS = {
    'Logistic Regression': (
        'Linear decision boundary in feature space.\n'
        'Assumes log-odds of fraud is a linear combination of features.\n'
        'Will fail if true boundary is non-linear (e.g. curved or XOR-like).'
    ),
    'KNN (k=7)': (
        'Smoothness assumption: transactions close in feature space share labels.\n'
        'No explicit global model — prediction is purely local (memorisation).\n'
        'Sensitive to irrelevant features and requires good scaling (done in Day 2).'
    ),
    'Decision Tree': (
        'Axis-aligned recursive binary splits.\n'
        'Occam\'s Razor bias: shorter trees generalise better.\n'
        'Cannot model diagonal boundaries without exponential depth.'
    ),
    'Random Forest': (
        'Ensemble of diverse trees trained via bootstrap aggregation (bagging).\n'
        'Variance reduced by averaging uncorrelated trees.\n'
        'Feature randomness (√p features per split) adds diversity.'
    ),
    'SVM (RBF)': (
        'Maximum-margin hyperplane in kernel-transformed (infinite-dimensional) space.\n'
        'Structural Risk Minimisation: balances empirical risk vs. model complexity.\n'
        'RBF kernel implicitly maps to ∞-dim feature space — can model any smooth boundary.'
    ),
    'Gaussian NB': (
        'Bayesian classifier: P(fraud|x) ∝ P(x|fraud) × P(fraud).\n'
        'Assumes each feature is conditionally Gaussian and independent given class.\n'
        'Independence assumption is often violated but the model is surprisingly robust.'
    ),
}

# %% [markdown]
# ## Training Loop

# %%
print("\nTraining all 6 models...\n")
results       = {}
trained_models = {}

for name, model in MODELS_DEF.items():
    print(f"  [{name}]", end=" ", flush=True)
    t0 = time.time()

    # SVM subsample
    if name == 'SVM (RBF)':
        idx = np.random.RandomState(42).choice(len(X_train), SVM_SAMPLE, replace=False)
        model.fit(X_train[idx], y_train[idx])
        print(f"(trained on {SVM_SAMPLE:,} subsample)", end=" ")
    else:
        model.fit(X_train, y_train)

    elapsed = time.time() - t0
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        'F1':          round(f1_score(y_test, y_pred), 4),
        'AUC':         round(roc_auc_score(y_test, y_prob), 4),
        'Precision':   round(precision_score(y_test, y_pred), 4),
        'Recall':      round(recall_score(y_test, y_pred), 4),
        'Train_Time_s': round(elapsed, 1),
    }
    trained_models[name] = model
    print(f"→  F1={results[name]['F1']:.4f}  AUC={results[name]['AUC']:.4f}  [{elapsed:.1f}s]")

    # Save each model
    safe_name = name.replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(model, MODELS / f'{safe_name}.joblib')

# %% [markdown]
# ## Results Table + Inductive Bias Documentation

# %%
df_results = pd.DataFrame(results).T.sort_values('AUC', ascending=False)
df_results.to_csv(OUT / '03_model_comparison.csv')

print("\n" + "="*72)
print("MODEL COMPARISON — sorted by AUC")
print("="*72)
print(df_results.to_string())

print("\n" + "="*72)
print("INDUCTIVE BIAS ANALYSIS")
print("="*72)
for name, bias in INDUCTIVE_BIAS.items():
    auc = results[name]['AUC']
    print(f"\n  {name}  (AUC={auc:.4f})")
    for line in bias.split('\n'):
        print(f"    → {line}")

# ── Save best model ───────────────────────────────────────────────────────────
best_name  = df_results.index[0]
best_model = trained_models[best_name]
joblib.dump(best_model,  MODELS / 'best_classical_model.joblib')
joblib.dump(best_name,   MODELS / 'best_model_name.joblib')
print(f"\n  Best model : {best_name}  (AUC={df_results.loc[best_name,'AUC']:.4f})")
print(f"  Saved to   : models/best_classical_model.joblib")

# %% [markdown]
# ## Plot 1 — ROC Curves

# %%
print("\nPlotting ROC curves...")
PALETTE = ['#378ADD','#E24B4A','#1D9E75','#BA7517','#7F77DD','#D85A30']
fig, ax = plt.subplots(figsize=(9, 7))

for (name, model), color in zip(trained_models.items(), PALETTE):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax.plot(fpr, tpr, lw=1.8, color=color, label=f'{name}  AUC={results[name]["AUC"]:.4f}')

ax.plot([0,1],[0,1],'k--', lw=1, label='Random (AUC=0.50)')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All 6 Classifiers', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(OUT / '03_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/03_roc_curves.png")

# %% [markdown]
# ## Plot 2 — Confusion Matrices

# %%
print("Plotting confusion matrices...")
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Confusion Matrices — All 6 Models (Test Set)', fontsize=13, fontweight='bold')

for ax, (name, model) in zip(axes.flatten(), trained_models.items()):
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'], cbar=False)
    ax.set_title(f'{name}\nF1={results[name]["F1"]:.4f}', fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig(OUT / '03_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/03_confusion_matrices.png")

# %% [markdown]
# ## Plot 3 — AUC Bar Chart

# %%
fig, ax = plt.subplots(figsize=(9, 5))
sorted_r = df_results.sort_values('AUC')
bar_c = ['#E24B4A' if n == best_name else '#378ADD' for n in sorted_r.index]
bars  = ax.barh(sorted_r.index, sorted_r['AUC'], color=bar_c, edgecolor='white')
ax.set_xlabel('AUC-ROC Score')
ax.set_title('Model AUC Comparison (best in red)', fontweight='bold')
ax.set_xlim(0.82, 1.01)
for bar, val in zip(bars, sorted_r['AUC']):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(OUT / '03_auc_comparison.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/03_auc_comparison.png")

print(f"\nRun next: python notebooks/04_concept_learning.py")
