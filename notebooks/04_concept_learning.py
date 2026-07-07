# %% [markdown]
# # Day 5 — Concept Learning: Find-S & Candidate Elimination
# **Run from project root :** `python notebooks/04_concept_learning.py`
# **Purpose :** Implement the two foundational concept-learning algorithms from
# Mitchell (1997) Chapter 2. Connect them to fraud detection as a motivating domain.
# These algorithms expose the core idea of inductive bias: every learning algorithm
# makes assumptions that guide how it generalises from training data to unseen examples.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

OUT = Path('outputs'); OUT.mkdir(exist_ok=True)
plt.rcParams.update({'figure.facecolor': 'white', 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10})

# %% [markdown]
# ## Domain Setup — Fraud Concept Learning
#
# We define a simplified fraud detection problem with 5 BINARY features.
# Real V1-V28 features are continuous and PCA-transformed, so we create a
# didactic binary proxy to illustrate the algorithms cleanly.
#
# | Feature | 0 | 1 |
# |---|---|---|
# | amount_large | ≤$500 | >$500 |
# | night_time   | 06:00-22:00 | 22:00-06:00 |
# | foreign_ip   | Domestic IP | Foreign IP |
# | new_device   | Known device | New device |
# | v14_low      | V14 ≥ -2 | V14 < -2 (high fraud signal) |

# %%
FEATURES = ['amount_large', 'night_time', 'foreign_ip', 'new_device', 'v14_low']
WILDCARD  = '?'   # Matches any value
NULL      = '∅'   # Matches nothing (most specific)

# Training examples: each row = [feature_0, ..., feature_4, label]
# label 1 = fraud, label 0 = legitimate
EXAMPLES = [
    ([1, 1, 1, 1, 1], 1),   # Ex 1 — fraud
    ([0, 0, 0, 0, 0], 0),   # Ex 2 — legit
    ([1, 1, 0, 1, 1], 1),   # Ex 3 — fraud
    ([1, 0, 0, 0, 0], 0),   # Ex 4 — legit
    ([0, 1, 1, 1, 1], 1),   # Ex 5 — fraud
    ([0, 0, 0, 0, 1], 0),   # Ex 6 — legit
]

print("Training examples:")
print(f"  {'Features':<50} Label")
print(f"  {str(FEATURES):<50}")
for i, (x, y) in enumerate(EXAMPLES):
    label = 'FRAUD' if y == 1 else 'legit'
    print(f"  Ex {i+1}: {str(x):<46} → {label}")

# %% [markdown]
# ## Algorithm 1 — Find-S
#
# **Core idea:** Start with the most specific hypothesis (rejects everything).
# Generalise it minimally each time a POSITIVE example is not covered.
# Negative examples are ignored.
#
# **Output:** The most specific hypothesis consistent with all positive examples.
#
# **Inductive bias:** Assumes the target concept is in the hypothesis space
# (conjunctions of feature constraints), and that the most specific such
# hypothesis is the correct one. This is a strong, optimistic bias.

# %%
def find_s(examples, n_features):
    """
    Find-S Algorithm (Mitchell, 1997).
    Returns the most specific hypothesis consistent with positive examples.
    """
    h = [NULL] * n_features   # Initialise: most specific — reject everything
    steps = []

    for x, y in examples:
        if y == 1:   # Only positive examples update h
            if all(v == NULL for v in h):
                h = list(x)   # First positive example: initialise to its values
            else:
                h = [WILDCARD if h[i] != x[i] else h[i] for i in range(n_features)]
            steps.append({'example': list(x), 'label': y, 'h': list(h)})

    return h, steps


h_final, find_s_steps = find_s(EXAMPLES, len(FEATURES))

print("\n" + "="*60)
print("FIND-S ALGORITHM — Step-by-Step")
print("="*60)
print(f"  Initial hypothesis h = {[NULL]*len(FEATURES)}")
print(f"  (Most specific: accepts NO examples)\n")

for i, step in enumerate(find_s_steps):
    print(f"  Step {i+1}: Positive example {step['example']}")
    print(f"           → Updated h = {step['h']}")

print(f"\n  FINAL HYPOTHESIS h = {h_final}")
print(f"\n  Interpretation:")
for fname, val in zip(FEATURES, h_final):
    if val == WILDCARD:
        print(f"    {fname:15} = ? (any value matches)")
    else:
        print(f"    {fname:15} = {val} (must equal {val})")
print(f"\n  This says: a transaction is FRAUD if:")
print(f"  → " + " AND ".join(f"{FEATURES[i]}={h_final[i]}"
                               for i in range(len(FEATURES)) if h_final[i] != WILDCARD))

# %% [markdown]
# ## Algorithm 2 — Candidate Elimination
#
# **Core idea:** Maintain the complete VERSION SPACE — all hypotheses
# consistent with the training examples. Bounded by:
# - S: most specific boundary (all positive examples are covered)
# - G: most general boundary (no negative examples are covered)
#
# **Output:** Both S and G boundaries after all examples.
#
# **Inductive bias:** Assumes the target concept is in the hypothesis space.
# Stronger guarantee than Find-S: outputs ALL consistent hypotheses, not just one.

# %%
def is_more_general_or_equal(h1, h2, n):
    """True if h1 is at least as general as h2 (h1 covers everything h2 covers)."""
    for i in range(n):
        if h1[i] != WILDCARD and h1[i] != h2[i]:
            return False
    return True

def covers(h, x, n):
    """True if hypothesis h covers example x."""
    return all(h[i] == WILDCARD or h[i] == x[i] for i in range(n))

def candidate_elimination(examples, n_features, feature_values):
    """
    Candidate Elimination Algorithm (Mitchell, 1997).
    Returns final S, G boundaries and step history.
    """
    S = [[NULL]  * n_features]   # Most specific boundary
    G = [[WILDCARD] * n_features]  # Most general boundary
    history = [{'step': 0, 'example': None, 'label': None,
                'S': [s[:] for s in S], 'G': [g[:] for g in G]}]

    for step_num, (x, y) in enumerate(examples, 1):
        if y == 1:   # Positive example
            # Remove from G any hypothesis that doesn't cover x
            G = [g for g in G if covers(g, x, n_features)]

            # Generalise hypotheses in S that don't cover x
            new_S = []
            for s in S:
                if not covers(s, x, n_features):
                    for i in range(n_features):
                        if s[i] != x[i]:
                            gen = list(s)
                            gen[i] = WILDCARD if s[i] == NULL else WILDCARD
                            if any(is_more_general_or_equal(g, gen, n_features) for g in G):
                                new_S.append(gen)
                else:
                    new_S.append(s)
            S = new_S if new_S else [list(x)]

        else:   # Negative example
            # Remove from S any hypothesis that covers x
            S = [s for s in S if not covers(s, x, n_features)]

            # Specialise hypotheses in G that cover x
            new_G = []
            for g in G:
                if covers(g, x, n_features):
                    for i in range(n_features):
                        for v in feature_values[i]:
                            if v != x[i]:
                                spec = list(g)
                                spec[i] = v
                                if (any(is_more_general_or_equal(spec, s, n_features) for s in S)
                                        and not covers(spec, x, n_features)):
                                    new_G.append(spec)
                else:
                    new_G.append(g)
            G = new_G if new_G else G

        history.append({'step': step_num, 'example': list(x), 'label': y,
                        'S': [s[:] for s in S], 'G': [g[:] for g in G]})

    return S, G, history


# Feature values for specialisation step (binary: 0 or 1)
feature_values = [[0, 1]] * len(FEATURES)
S_final, G_final, ce_history = candidate_elimination(EXAMPLES, len(FEATURES), feature_values)

print("\n" + "="*60)
print("CANDIDATE ELIMINATION — Step-by-Step")
print("="*60)
print(f"  Initial S = {[[NULL]*len(FEATURES)]}  (most specific)")
print(f"  Initial G = {[[WILDCARD]*len(FEATURES)]}  (most general)\n")

for record in ce_history[1:]:
    label = 'FRAUD' if record['label'] == 1 else 'legit'
    print(f"  Step {record['step']}: {label} example {record['example']}")
    print(f"    S = {record['S']}")
    print(f"    G = {record['G']}\n")

print(f"FINAL VERSION SPACE:")
print(f"  S (most specific) = {S_final}")
print(f"  G (most general)  = {G_final}")

# %% [markdown]
# ## Plot — Version Space Convergence

# %%
print("\nPlotting version space convergence...")
n_steps   = len(ce_history)
s_sizes   = [len(r['S']) for r in ce_history]
g_sizes   = [len(r['G']) for r in ce_history]
step_nums = [r['step'] for r in ce_history]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Candidate Elimination — Version Space Convergence', fontsize=13, fontweight='bold')

# Size of boundaries over steps
ax = axes[0]
ax.plot(step_nums, s_sizes, 'o-', color='#E24B4A', lw=2, label='|S| boundary size', ms=7)
ax.plot(step_nums, g_sizes, 's-', color='#378ADD', lw=2, label='|G| boundary size', ms=7)
ax.set_xlabel('Training example (step)')
ax.set_ylabel('Number of hypotheses in boundary')
ax.set_title('Version Space Boundary Sizes')
ax.legend(); ax.set_xticks(step_nums)
labels = ['init'] + [f"Ex{i} {'(+)' if y else '(-)'}" for i, (x,y) in enumerate(EXAMPLES, 1)]
ax.set_xticklabels(labels, rotation=25, fontsize=8)

# Final hypothesis grid
ax = axes[1]
ax.axis('off')
headers = ['Algorithm', 'Final Hypothesis', 'Meaning']
rows = [
    ['Find-S', str(h_final), 'Most specific consistent hypothesis'],
    ['C.E. — S', str(S_final[0] if S_final else '(none)'), 'Most specific boundary'],
    ['C.E. — G', str(G_final[0] if G_final else '(none)'), 'Most general boundary'],
]
table = ax.table(cellText=rows, colLabels=headers, loc='center', cellLoc='left')
table.auto_set_font_size(False); table.set_fontsize(9)
table.scale(1, 2.2)
ax.set_title('Final Hypotheses Summary', fontweight='bold')

plt.tight_layout()
plt.savefig(OUT / '04_concept_learning.png', dpi=150, bbox_inches='tight')
plt.show(); print("Saved: outputs/04_concept_learning.png")

# %% [markdown]
# ## Limitations & Inductive Bias Analysis

# %%
print("\n" + "="*65)
print("INDUCTIVE BIAS — Find-S vs Candidate Elimination")
print("="*65)
print("""
  Find-S
  ──────
  Bias 1: The target concept is in the hypothesis space H.
  Bias 2: The most specific consistent hypothesis is correct.
  Problem: Ignores negative examples entirely. A single
           mislabelled positive example destroys the hypothesis.
  Real fraud relevance: Cannot handle noise — real fraud data is messy.

  Candidate Elimination
  ─────────────────────
  Bias 1: The target concept is in the hypothesis space H.
  Strength: Maintains ALL consistent hypotheses (not just one).
  New example classification: if all hypotheses agree → definitive answer.
                              if they disagree → 'unknown'.
  Problem: Hypothesis space must be finite and correctly structured.
           Cannot represent continuous fraud features directly.

  Why modern ML replaced both
  ──────────────────────────
  Both assume a perfect, noise-free Boolean feature space.
  Real fraud features are continuous, noisy, and high-dimensional (PCA).
  Random Forest (Day 3) solves this by relaxing the Boolean structure
  (axis-aligned splits on continuous features) and handling noise via
  ensemble averaging — a much weaker, more practical inductive bias.
""")
print("Run next: python notebooks/05_ann_bayesian.py")
