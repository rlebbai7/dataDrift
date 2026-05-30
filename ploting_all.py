import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# 1. Read CSV files
# ----------------------------
reference = pd.read_csv("reference_data.csv")
current = pd.read_csv("current_data.csv")

# ----------------------------
# 2. Columns
# ----------------------------
numeric_cols = ["age", "income", "transactions"]

# ----------------------------
# 3. Create combined plots
# ----------------------------
fig, axes = plt.subplots(3, len(numeric_cols), figsize=(18, 12))

# Row 1: Histogram + KDE
for i, col in enumerate(numeric_cols):
    sns.histplot(reference[col], color="blue", label="Reference", kde=True,
                 stat="density", bins=40, ax=axes[0, i])
    sns.histplot(current[col], color="red", label="Current", kde=True,
                 stat="density", bins=40, ax=axes[0, i])
    
    axes[0, i].set_title(f"Distribution: {col}")
    axes[0, i].legend()

# Row 2: Box plots
for i, col in enumerate(numeric_cols):
    sns.boxplot(data=[reference[col], current[col]], ax=axes[1, i])
    axes[1, i].set_xticklabels(["Reference", "Current"])
    axes[1, i].set_title(f"Box Plot: {col}")

# Row 3: Categorical drift (region)
ref_region = reference["region"].value_counts(normalize=True)
cur_region = current["region"].value_counts(normalize=True)

df_cat = pd.DataFrame({
    "Reference": ref_region,
    "Current": cur_region
}).fillna(0)

df_cat.plot(kind="bar", ax=axes[2, 0])
axes[2, 0].set_title("Region Drift")
axes[2, 0].set_ylabel("Proportion")

# Hide unused plots
for j in range(1, len(numeric_cols)):
    axes[2, j].axis("off")

# ----------------------------
# 4. Save output
# ----------------------------
plt.tight_layout()
plt.savefig("drift_analysis_all_plots.png", dpi=300)
plt.show()