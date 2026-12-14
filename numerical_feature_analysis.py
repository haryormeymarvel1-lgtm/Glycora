import pandas as pd
import matplotlib.pyplot as plt

# Load the prepared questionnaire dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

# Numerical questionnaire features
features = ["BMI", "MentHlth", "PhysHlth"]

print("NUMERICAL FEATURE ANALYSIS")
print("=" * 50)

# Compare numerical features across diabetes classes
for feature in features:

    print("\nFEATURE:", feature)
    print("-" * 40)

    summary = data.groupby("Diabetes_binary")[feature].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )

    print(summary.round(2))

    # Create boxplot
    plt.figure(figsize=(8, 5))

    data.boxplot(
        column=feature,
        by="Diabetes_binary"
    )

    plt.title(f"{feature} Distribution by Diabetes Status")
    plt.suptitle("")
    plt.xlabel("Diabetes Status (0 or 1)")
    plt.ylabel(feature)

    plt.tight_layout()

    # Save chart
    plt.savefig(
        f"results/{feature}_comparison.png",
        dpi=300
    )

    plt.show()

print("\nNUMERICAL FEATURE ANALYSIS COMPLETED!")