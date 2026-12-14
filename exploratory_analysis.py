import pandas as pd
import matplotlib.pyplot as plt

# Load the prepared questionnaire dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

# Display general dataset information
print("EXPLORATORY DATA ANALYSIS")
print("=" * 45)

print("\nDataset dimensions:")
print(data.shape)

print("\nDataset summary:")
print(data.describe())

# Examine diabetes status distribution
print("\nDiabetes Status Distribution:")
print(data["Diabetes_binary"].value_counts())

print("\nDiabetes Status Percentages:")
print(data["Diabetes_binary"].value_counts(normalize=True) * 100)

# Create a diabetes status chart
plt.figure(figsize=(8, 5))

data["Diabetes_binary"].value_counts().sort_index().plot(
    kind="bar",
    color=["steelblue", "orange"]
)

plt.title("Distribution of Diabetes Status")
plt.xlabel("Diabetes Status (0 = No reported diabetes, 1 = Prediabetes or diabetes)")
plt.ylabel("Number of Respondents")
plt.xticks(rotation=0)
plt.tight_layout()

# Save chart
plt.savefig("results/diabetes_distribution.png")

# Display chart
plt.show()

print("\nAnalysis completed successfully!")
print("Chart saved in the results folder.")