import pandas as pd
import matplotlib.pyplot as plt

# Load the prepared dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

target = "Diabetes_binary"

# Select questionnaire-based Yes/No features
binary_features = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk"
]

print("QUESTIONNAIRE FEATURE RELATIONSHIPS")
print("=" * 50)

# Calculate diabetes-status rates for each response
results = []

for feature in binary_features:

    grouped = data.groupby(feature)[target].agg(
        ["count", "mean"]
    )

    for response, row in grouped.iterrows():

        results.append({
            "Feature": feature,
            "Response": "Yes" if response == 1 else "No",
            "Respondents": int(row["count"]),
            "Class_1_Rate": round(row["mean"] * 100, 2)
        })

# Convert results to a dataframe
results_df = pd.DataFrame(results)

print("\nBINARY FEATURE ANALYSIS")
print(results_df.to_string(index=False))

# Compare respondents answering Yes
yes_results = results_df[
    results_df["Response"] == "Yes"
].sort_values("Class_1_Rate")

# Create a chart
plt.figure(figsize=(10, 7))

plt.barh(
    yes_results["Feature"],
    yes_results["Class_1_Rate"]
)

plt.title("Reported Diabetes Status Rate by Questionnaire Response")
plt.xlabel("Class 1 Rate (%)")
plt.ylabel("Questionnaire Feature")

plt.tight_layout()

plt.savefig(
    "results/feature_relationships.png",
    dpi=300
)

plt.show()

# Examine categorical questionnaire features
categorical_features = [
    "Age",
    "GenHlth",
    "Education",
    "Income"
]

print("\nCATEGORICAL FEATURE ANALYSIS")

for feature in categorical_features:

    print("\nFeature:", feature)

    summary = data.groupby(feature)[target].agg(
        Respondents="count",
        Class_1_Rate="mean"
    )

    summary["Class_1_Rate"] *= 100

    print(summary.round(2))

print("\nFEATURE RELATIONSHIP ANALYSIS COMPLETED!")
