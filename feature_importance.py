import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load training dataset to obtain feature names
train_data = pd.read_csv("data/train_dataset.csv")

X_train = train_data.drop(columns=["Diabetes_binary"])

features = X_train.columns.tolist()

# Load trained models
random_forest = joblib.load(
    "models/random_forest_model.joblib"
)

xgboost = joblib.load(
    "models/xgboost_model.joblib"
)

# Extract feature importance scores
rf_importance = random_forest.feature_importances_
xgb_importance = xgboost.feature_importances_

# Create comparison dataframe
importance_data = pd.DataFrame({
    "Feature": features,
    "Random_Forest": rf_importance,
    "XGBoost": xgb_importance
})

# Convert importance scores into percentages
importance_data["Random_Forest"] *= 100
importance_data["XGBoost"] *= 100

# Display Random Forest importance
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 50)

print(
    importance_data[
        ["Feature", "Random_Forest"]
    ].sort_values(
        by="Random_Forest",
        ascending=False
    ).round(3).to_string(index=False)
)

# Display XGBoost importance
print("\nXGBOOST FEATURE IMPORTANCE")
print("=" * 50)

print(
    importance_data[
        ["Feature", "XGBoost"]
    ].sort_values(
        by="XGBoost",
        ascending=False
    ).round(3).to_string(index=False)
)

# Save feature importance results
importance_data.to_csv(
    "results/feature_importance_comparison.csv",
    index=False
)

# Create visual comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 9))

# Random Forest chart
rf_sorted = importance_data.sort_values(
    by="Random_Forest"
)

axes[0].barh(
    rf_sorted["Feature"],
    rf_sorted["Random_Forest"]
)

axes[0].set_title("Random Forest Feature Importance")
axes[0].set_xlabel("Importance (%)")

# XGBoost chart
xgb_sorted = importance_data.sort_values(
    by="XGBoost"
)

axes[1].barh(
    xgb_sorted["Feature"],
    xgb_sorted["XGBoost"]
)

axes[1].set_title("XGBoost Feature Importance")
axes[1].set_xlabel("Importance (%)")

plt.tight_layout()

# Save charts
plt.savefig(
    "results/feature_importance_comparison.png",
    dpi=300
)

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("Results saved in the results folder.")