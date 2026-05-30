import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

np.random.seed(42)

# ----------------------------
# 1. Baseline / reference data
# ----------------------------
n = 5000

reference = pd.DataFrame({
    "age": np.random.normal(loc=40, scale=10, size=n).clip(18, 80),
    "income": np.random.normal(loc=70000, scale=15000, size=n).clip(20000, 200000),
    "transactions": np.random.poisson(lam=5, size=n),
    "region": np.random.choice(["North", "South", "East", "West"], size=n, p=[0.25, 0.25, 0.25, 0.25])
})

# -----------------------------------
# 2. New data with synthetic drift
# -----------------------------------
current = pd.DataFrame({
    "age": np.random.normal(loc=47, scale=10, size=n).clip(18, 80),
    "income": np.random.normal(loc=82000, scale=22000, size=n).clip(20000, 200000),
    "transactions": np.random.poisson(lam=8, size=n),
    "region": np.random.choice(["North", "South", "East", "West"], size=n, p=[0.10, 0.20, 0.50, 0.20])
})

# ----------------------------
# 3. Save datasets to CSV
# ----------------------------
reference.to_csv("reference_data.csv", index=False)
current.to_csv("current_data.csv", index=False)

print("Datasets saved to CSV!")

# ----------------------------
# 4. Drift metrics (KS test)
# ----------------------------
numeric_cols = ["age", "income", "transactions"]

drift_results = []

for col in numeric_cols:
    stat, p_value = ks_2samp(reference[col], current[col])
    drift_results.append({
        "feature": col,
        "ks_statistic": stat,
        "p_value": p_value
    })

drift_df = pd.DataFrame(drift_results)

# Save drift results
drift_df.to_csv("drift_metrics.csv", index=False)

print("\nDrift metrics saved to drift_metrics.csv")