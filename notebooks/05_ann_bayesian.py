# %% [markdown]
# # Day 6 — ANN + Bayesian Methods
# **Run from project root :** `python notebooks/05_ann_bayesian.py`
# **Three deliverables this day:**
# 1. Keras ANN trained with Adam (gradient-based optimisation)
# 2. Gaussian Naive Bayes as a Bayesian learning demonstration
# 3. Bayesian Decision Theory — optimal threshold via cost matrix

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.naive_bayes  import GaussianNB
from sklearn.metrics      import (roc_auc_score, f1_score, precision_score,
                                   recall_score, confusion_matrix)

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

# ── ─────────────────────────────────────────────────────────────────────────
# PART 1 — ARTIFICIAL NEURAL NETWORK (KERAS + ADAM)
# ── ─────────────────────────────────────────────────────────────────────────

# %% [markdown]
# ## Part 1 — ANN with Gradient-Based Optimisation (Adam)
#
# Architecture: [30 → 256 → 128 → 64 → 1]
# Activation:   ReLU in hidden layers, Sigmoid for binary output
# Optimiser:    Adam (Adaptive Moment Estimation)
#
# **Why Adam over SGD?**
# Adam adapts the learning rate per parameter using estimates of the first
# (mean) and second (uncentred variance) moments of gradients.
# For sparse, imbalanced financial data, Adam converges faster and more
# reliably than vanilla SGD or momentum-based methods.
#
# **Gradient chain (backpropagation):**
# ∂Loss/∂w = ∂Loss/∂ŷ × ∂ŷ/∂z × ∂z/∂w
# where z = w·x + b (pre-activation), ŷ = sigmoid(z)
# Adam update: w ← w - α × m̂/(√v̂ + ε)
#              m̂ = bias-corrected 1st moment (mean of recent gradients)
#              v̂ = bias-corrected 2nd moment (uncentred variance)

# %%
try:
    import tensorflow as tf
    from tensorflow.keras.models    import Sequential
    from tensorflow.keras.layers    import Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
    print(f"\nTensorFlow version: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("\nTensorFlow not found. Run: pip install tensorflow")
    print("Skipping ANN section — continuing with Bayesian methods.\n")

if TF_AVAILABLE:
    tf.random.set_seed(42)

    # ── Model definition ──────────────────────────────────────────────────────
    model_ann = Sequential([
        Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ], name='fraud_detector_ann')

    model_ann.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['AUC', 'Precision', 'Recall']
    )
    model_ann.summary()

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(monitor='val_auc', patience=5,
                      restore_best_weights=True, mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                          min_lr=1e-6, verbose=1),
    ]

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\nTraining ANN (up to 50 epochs with early stopping)...")
    history = model_ann.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=2048,
        callbacks=callbacks,
        verbose=1
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_prob_ann = model_ann.predict(X_test, verbose=0).flatten()
    y_pred_ann = (y_prob_ann >= 0.5).astype(int)

    ann_results = {
        'F1':        round(f1_score(y_test, y_pred_ann), 4),
        'AUC':       round(roc_auc_score(y_test, y_prob_ann), 4),
        'Precision': round(precision_score(y_test, y_pred_ann), 4),
        'Recall':    round(recall_score(y_test, y_pred_ann), 4),
    }
    print(f"\nANN Test Results: {ann_results}")

    # ── Save ──────────────────────────────────────────────────────────────────
    model_ann.save(str(MODELS / 'ann_model.h5'))
    np.save(MODELS / 'y_prob_ann.npy', y_prob_ann)
    print("  Saved: models/ann_model.h5")

    # ── Plot training history ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle('ANN Training History (Adam Optimiser)', fontsize=13, fontweight='bold')

    axes[0].plot(history.history['loss'], color='#378ADD', lw=1.8, label='Train Loss')
    axes[0].plot(history.history['val_loss'], color='#E24B4A', lw=1.8, label='Val Loss')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Binary Crossentropy Loss')
    axes[0].set_title('Loss Convergence'); axes[0].legend()
    print("AVAILABLE KEYS:", history.history.keys())

    axes[1].plot(history.history['AUC'], color='#378ADD', lw=1.8, label='Train AUC')
    axes[1].plot(history.history['val_AUC'], color='#E24B4A', lw=1.8, label='Val AUC')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('AUC')
    axes[1].set_title('AUC Convergence'); axes[1].legend()
    axes[1].set_ylim(0.9, 1.0)

    plt.tight_layout()
    plt.savefig(OUT / '05_ann_training.png', dpi=150, bbox_inches='tight')
    plt.show(); print("Saved: outputs/05_ann_training.png")

# ── ─────────────────────────────────────────────────────────────────────────
# PART 2 — GAUSSIAN NAIVE BAYES AS BAYESIAN LEARNING
# ── ─────────────────────────────────────────────────────────────────────────

# %% [markdown]
# ## Part 2 — Bayesian Learning via Gaussian Naive Bayes
#
# **Bayes' Theorem applied to fraud detection:**
#
#   P(fraud | x) ∝ P(x | fraud) × P(fraud)
#
# Where:
#   P(x | fraud) = likelihood: how probable is this feature vector given fraud?
#   P(fraud)     = prior: base rate of fraud (0.172%)
#   P(fraud | x) = posterior: our updated belief after observing x
#
# **GaussianNB assumption:**
#   P(x_i | class) ~ N(μ_class, σ²_class)   for each feature i
#   Features are conditionally independent given the class.
#
# After training, gnb.theta_ contains the per-class feature means (μ),
# gnb.var_ contains the per-class feature variances (σ²).
# These ARE the learned likelihood parameters.

# %%
print("\n" + "="*55)
print("PART 2 — BAYESIAN LEARNING (Gaussian Naive Bayes)")
print("="*55)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_prob_gnb = gnb.predict_proba(X_test)[:, 1]
y_pred_gnb = gnb.predict(X_test)

gnb_results = {
    'F1':        round(f1_score(y_test, y_pred_gnb), 4),
    'AUC':       round(roc_auc_score(y_test, y_prob_gnb), 4),
    'Precision': round(precision_score(y_test, y_pred_gnb), 4),
    'Recall':    round(recall_score(y_test, y_pred_gnb), 4),
}
print(f"\nGaussianNB Results: {gnb_results}")
print(f"\nLearned Bayes parameters (first 5 features):")
print(f"  Class prior P(fraud)  = {gnb.class_prior_[1]:.6f}")
print(f"  Class prior P(legit)  = {gnb.class_prior_[0]:.6f}")
print(f"\n  Feature means (θ) — Fraud class  : {gnb.theta_[1, :5].round(4)}")
print(f"  Feature means (θ) — Legit class  : {gnb.theta_[0, :5].round(4)}")
print(f"  Feature vars  (σ²)— Fraud class  : {gnb.var_[1, :5].round(4)}")
print("\n  These parameters define the Gaussian likelihood P(x_i | class).")
print("  At prediction time: P(fraud|x) ∝ ∏ P(x_i|fraud) × P(fraud)")

# ── ─────────────────────────────────────────────────────────────────────────
# PART 3 — BAYESIAN DECISION THEORY
# ── ─────────────────────────────────────────────────────────────────────────

# %% [markdown]
# ## Part 3 — Bayesian Decision Theory: Optimal Threshold
#
# Standard classifiers use threshold = 0.5 (argmax of posterior).
# But in fraud detection, the COSTS ARE ASYMMETRIC:
#   - False Negative (miss fraud)     → bank absorbs full loss + reputation damage
#   - False Positive (flag legit txn) → customer friction + support cost
#
# Bayesian Decision Theory says: choose the action that MINIMISES expected cost.
# Optimal threshold τ* = argmin_τ [ FP(τ) × C_FP + FN(τ) × C_FN ]
#
# We set C_FN = 100 × C_FP  (missing fraud costs 100× more than a false alarm).

# %%
print("\n" + "="*55)
print("PART 3 — BAYESIAN DECISION THEORY")
print("="*55)

# Load best classical model for BDT demonstration
best_model = joblib.load(MODELS / 'best_classical_model.joblib')
y_prob_bdt = best_model.predict_proba(X_test)[:, 1]

C_FP = 1     # Cost of False Positive  (flagging a legitimate transaction)
C_FN = 100   # Cost of False Negative  (missing a fraud)
print(f"\n  Cost matrix: C_FP = {C_FP},  C_FN = {C_FN}")
print(f"  Ratio: missing fraud costs {C_FN}× more than a false alarm")

thresholds = np.linspace(0.01, 0.99, 200)
costs, f1s, recalls = [], [], []

for t in thresholds:
    y_pred_t = (y_prob_bdt >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t, labels=[0, 1]).ravel()
    expected_cost = fp * C_FP + fn * C_FN
    costs.append(expected_cost)
    f1s.append(f1_score(y_test, y_pred_t, zero_division=0))
    recalls.append(recall_score(y_test, y_pred_t, zero_division=0))

optimal_t = float(thresholds[np.argmin(costs)])
optimal_f1    = f1s[np.argmin(costs)]
optimal_recall = recalls[np.argmin(costs)]

print(f"\n  Default threshold (0.50):")
y_pred_05 = (y_prob_bdt >= 0.5).astype(int)
_, fp05, fn05, tp05 = confusion_matrix(y_test, y_pred_05, labels=[0,1]).ravel()
print(f"    False Positives: {fp05:,}   False Negatives: {fn05}")
print(f"    Expected cost  : {fp05*C_FP + fn05*C_FN:,}")

print(f"\n  Optimal threshold (τ* = {optimal_t:.3f}):")
y_pred_opt = (y_prob_bdt >= optimal_t).astype(int)
_, fp_opt, fn_opt, tp_opt = confusion_matrix(y_test, y_pred_opt, labels=[0,1]).ravel()
print(f"    False Positives: {fp_opt:,}   False Negatives: {fn_opt}")
print(f"    Expected cost  : {fp_opt*C_FP + fn_opt*C_FN:,}")
print(f"    F1={optimal_f1:.4f}   Recall={optimal_recall:.4f}")

np.save(MODELS / 'optimal_threshold.npy', np.array(optimal_t))
print(f"\n  Saved: models/optimal_threshold.npy  (τ* = {optimal_t:.4f})")

# ── Plot: Cost vs threshold ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Bayesian Decision Theory — Threshold Optimisation', fontsize=13, fontweight='bold')

axes[0].plot(thresholds, costs, color='#E24B4A', lw=2)
axes[0].axvline(0.5, color='grey', linestyle='--', label='Default τ=0.5')
axes[0].axvline(optimal_t, color='#1D9E75', linestyle='--', lw=2,
                label=f'Optimal τ={optimal_t:.3f}')
axes[0].set_xlabel('Decision Threshold τ')
axes[0].set_ylabel(f'Expected Cost (FP×{C_FP} + FN×{C_FN})')
axes[0].set_title('Expected Cost vs Threshold')
axes[0].legend()

axes[1].plot(thresholds, f1s,     color='#378ADD', lw=2, label='F1 Score')
axes[1].plot(thresholds, recalls, color='#E24B4A', lw=2, label='Recall (fraud)')
axes[1].axvline(0.5, color='grey', linestyle='--', label='Default τ=0.5')
axes[1].axvline(optimal_t, color='#1D9E75', linestyle='--', lw=2,
                label=f'Optimal τ={optimal_t:.3f}')
axes[1].set_xlabel('Decision Threshold τ')
axes[1].set_ylabel('Score')
axes[1].set_title('F1 and Recall vs Threshold')
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT / '05_bdt_threshold.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/05_bdt_threshold.png")

# ── Final comparison ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("PART 3 SUMMARY")
print("="*55)
print(f"  Default τ=0.50 : F1={f1_score(y_test, (y_prob_bdt>=0.5).astype(int)):.4f}  "
      f"Recall={recall_score(y_test, (y_prob_bdt>=0.5).astype(int)):.4f}")
print(f"  Optimal τ={optimal_t:.3f}: F1={optimal_f1:.4f}  Recall={optimal_recall:.4f}")
print(f"\n  The threshold shift captures more fraud (higher recall) at the")
print(f"  cost of more false alarms — the correct trade-off given our")
print(f"  asymmetric cost matrix (C_FN = {C_FN}×C_FP).")
print("\nRun next: python notebooks/06_optuna_hpo.py")
