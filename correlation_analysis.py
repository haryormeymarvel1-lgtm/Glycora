import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the prepared questionnaire dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

print("CORRELATION ANALYSIS")
print("=" * 50)

# Calculate Spearman correlations
correlation = data.corr(method="spearman")

# Examine relationships with the target variable
target_correlation = correlation["Diabetes_binary"].drop(
    "Diabetes_binary"
).sort_values(ascending=False)

print("\nQUESTIONNAIRE FEATURES CORRELATED WITH DIABETES STATUS:")
print(target_correlation.round(3))

# Create correlation heatmap
plt.figure(figsize=(15, 12))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    linewidths=0.3
)

plt.title("Correlation Heatmap of Questionnaire Features")
plt.tight_layout()

# Save heatmap
plt.savefig(
    "results/correlation_heatmap.png",
    dpi=300
)

plt.show()

# Save correlation values
target_correlation.to_csv(
    "results/target_correlations.csv"
)

print("\nCORRELATION ANALYSIS COMPLETED!")
print("Heatmap saved in results folder.")
print("Correlation values saved in results folder.")