# %% [markdown]
# # Day 7 — Hyperparameter Optimisation with Optuna
# **Run from project root :** `python notebooks/06_optuna_hpo.py`
# **Purpose :** Use Optuna's Tree-structured Parzen Estimator (TPE) to find
# optimal Random Forest hyperparameters. Replace DEAP genetic algorithm
# with Optuna — same goal, 10× simpler code.
#
# **Estimated runtime :** 15–30 minutes (30 trials × 3-fold CV)
# Reduce n_trials to 15 for a quicker run.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.ensemble    import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics    import roc_auc_score, f1_score, recall_score, precision_score

OUT    = Path('outputs'); OUT.mkdir(exist_ok=True)
MODELS = Path('models')

plt.rcParams.update({'figure.facecolor': 'white', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25})

print("Loading processed data...")
X_train = np.load(MODELS / 'X_train_sm.npy')
y_train = np.load(MODELS / 'y_train_sm.npy')
X_test  = np.load(MODELS / 'X_test.npy')
y_test  = np.load(MODELS / 'y_test.npy')
print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

# %% [markdown]
# ## HPO Sample
# Running 3-fold CV on 450K+ SMOTE samples for 30 trials would be very slow.
# We use a representative 60K subsample for HPO, then retrain the best config
# on the FULL training set. This is standard practice.

# %%
HPO_SIZE = 60_000
N_TRIALS = 30
idx_hpo  = np.random.RandomState(42).choice(len(X_train), HPO_SIZE, replace=False)
X_hpo    = X_train[idx_hpo]
y_hpo    = y_train[idx_hpo]
print(f"\nHPO subsample: {X_hpo.shape[0]:,} samples  |  {N_TRIALS} trials")

# %% [markdown]
# ## Optuna Objective Function
#
# Each trial proposes a set of hyperparameters. Optuna uses the TPE sampler:
# it builds two density estimators — one for good configs (below threshold)
# and one for bad configs — then proposes hyperparameters that are more
# likely under the "good" distribution. This is Bayesian optimisation.

# %%
def objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators',  50, 400),
        'max_depth':         trial.suggest_int('max_depth',      3,  20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf',  1, 10),
        'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'class_weight':      'balanced',
        'random_state':      42,
        'n_jobs':            -1,
    }
    clf = RandomForestClassifier(**params)
    # 3-fold CV on HPO subsample; n_jobs=1 here to avoid nested parallelism
    scores = cross_val_score(clf, X_hpo, y_hpo, cv=3, scoring='roc_auc', n_jobs=1)
    return scores.mean()

# ── Run study ─────────────────────────────────────────────────────────────────
print(f"\nRunning Optuna study ({N_TRIALS} trials)...")
study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=42)
)

# Progress callback
def print_callback(study, trial):
    if (trial.number + 1) % 5 == 0:
        print(f"  Trial {trial.number+1:02d}/{N_TRIALS} — "
              f"Best AUC so far: {study.best_value:.6f}")

study.optimize(objective, n_trials=N_TRIALS, callbacks=[print_callback])

print(f"\nOptimisation complete.")
print(f"  Best AUC  : {study.best_value:.6f}")
print(f"  Best params: {study.best_params}")

# %% [markdown]
# ## Retrain on Full Training Set with Best Parameters

# %%
print("\nRetraining on FULL training set with best parameters...")
best_params = dict(study.best_params)
best_params['class_weight'] = 'balanced'
best_params['random_state'] = 42
best_params['n_jobs'] = -1

best_rf = RandomForestClassifier(**best_params)
best_rf.fit(X_train, y_train)

y_pred_tuned = best_rf.predict(X_test)
y_prob_tuned = best_rf.predict_proba(X_test)[:, 1]

tuned_results = {
    'F1':        round(f1_score(y_test, y_pred_tuned), 4),
    'AUC':       round(roc_auc_score(y_test, y_prob_tuned), 4),
    'Precision': round(precision_score(y_test, y_pred_tuned), 4),
    'Recall':    round(recall_score(y_test, y_pred_tuned), 4),
}
print(f"  Tuned RF results: {tuned_results}")

# Compare with default RF
default_rf = RandomForestClassifier(n_estimators=150, class_weight='balanced',
                                     random_state=42, n_jobs=-1)
default_rf.fit(X_train, y_train)
y_pred_def = default_rf.predict(X_test)
y_prob_def = default_rf.predict_proba(X_test)[:, 1]
default_results = {
    'F1':  round(f1_score(y_test, y_pred_def), 4),
    'AUC': round(roc_auc_score(y_test, y_prob_def), 4),
}
print(f"  Default RF results: {default_results}")
print(f"\n  AUC improvement: {tuned_results['AUC'] - default_results['AUC']:+.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(best_rf, MODELS / 'best_rf_tuned.joblib')
print("  Saved: models/best_rf_tuned.joblib")

# Save updated comparison
try:
    df_comp = pd.read_csv(OUT / '03_model_comparison.csv', index_col=0)
except FileNotFoundError:
    df_comp = pd.DataFrame()

df_comp.loc['RF (Optuna-tuned)'] = {
    'F1': tuned_results['F1'], 'AUC': tuned_results['AUC'],
    'Precision': tuned_results['Precision'], 'Recall': tuned_results['Recall'],
    'Train_Time_s': 0
}
df_comp.to_csv(OUT / '06_final_comparison.csv')
print("  Saved: outputs/06_final_comparison.csv")

# %% [markdown]
# ## Plots

# %%
# Plot 1 — Optimisation history
trials_list = study.trials
trial_values = [t.value for t in trials_list]
best_values  = np.maximum.accumulate(trial_values)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Optuna HPO — Random Forest Optimisation History', fontsize=13, fontweight='bold')

axes[0].plot(trial_values, 'o', alpha=0.5, color='#378ADD', ms=5, label='Trial AUC')
axes[0].plot(best_values, '-', lw=2, color='#E24B4A', label='Best AUC so far')
axes[0].set_xlabel('Trial Number'); axes[0].set_ylabel('AUC (3-fold CV)')
axes[0].set_title('Convergence Curve'); axes[0].legend()

# Plot 2 — Hyperparameter importance (n_estimators vs max_depth)
param_names = ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']
param_vals  = {p: [t.params.get(p, np.nan) for t in trials_list] for p in param_names}
trial_aucs  = trial_values

scatter_data = [(param_vals['n_estimators'][i], trial_aucs[i]) for i in range(len(trials_list))]
x_scatter, y_scatter = zip(*scatter_data)
sc = axes[1].scatter(x_scatter, y_scatter, c=trial_aucs, cmap='RdYlGn',
                     s=50, alpha=0.7, edgecolors='white', linewidths=0.3)
plt.colorbar(sc, ax=axes[1], label='AUC')
axes[1].set_xlabel('n_estimators'); axes[1].set_ylabel('AUC')
axes[1].set_title('n_estimators vs AUC (color = AUC)')

plt.tight_layout()
plt.savefig(OUT / '06_optuna_history.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/06_optuna_history.png")

# Print best hyperparameters summary
print("\n" + "="*55)
print("BEST HYPERPARAMETERS")
print("="*55)
for k, v in study.best_params.items():
    print(f"  {k:<25} : {v}")
print(f"\n  Validation AUC (HPO subsample)  : {study.best_value:.6f}")
print(f"  Test AUC (full training set)    : {tuned_results['AUC']:.6f}")
print("\nRun next: python notebooks/07_explainability.py")
