import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
print("=" * 40)
print("ENVIRONMENT VERIFICATION")
print("=" * 40)
# Test pandas
df = pd.read_csv('data/creditcard.csv')
print(f" Dataset loaded : {df.shape[0]:,} rows")
# Test numpy
arr = np.array([1, 2, 3, 4, 5])
print(f" NumPy works : mean = {arr.mean()}")
# Test matplotlib — save a chart
plt.figure(figsize=(6, 3))
plt.bar(['Legitimate', 'Fraud'], df['Class'].value_counts().values,
 color=['#378ADD', '#E24B4A'])
plt.title('Quick Sanity Check Chart')
plt.tight_layout()
plt.savefig('outputs/verify_chart.png')
print(f" Chart saved : outputs/verify_chart.png")
print("\nAll checks passed. You are ready to begin Day 1.")