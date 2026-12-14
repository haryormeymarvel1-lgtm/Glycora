import pandas as pd
import joblib

from pathlib import Path

# Load synthetic questionnaire responses
data = pd.read_csv(
    "data/synthetic_nigerian_questionnaire_responses.csv"
)

# Load the final trained model package
final_model = joblib.load(
    "models/final_diabetes_model.joblib"
)

# Retrieve model components
random_forest = final_model["random_forest"]
xgboost = final_model["xgboost"]

weights = final_model["weights"]
threshold = final_model["threshold"]

feature_columns = final_model["feature_columns"]

# Verify required input features
missing_features = [
    feature for feature in feature_columns
    if feature not in data.columns
]

if missing_features:
    raise ValueError(
        f"Missing required features: {missing_features}"
    )

# Arrange questionnaire inputs in the correct order
X = data[feature_columns].copy()

# Check for missing values
if X.isnull().sum().sum() > 0:
    raise ValueError("Missing values detected in input data.")

# Generate Random Forest probabilities
rf_probabilities = (
    random_forest.predict_proba(X)[:, 1]
)

# Generate XGBoost probabilities
xgb_probabilities = (
    xgboost.predict_proba(X)[:, 1]
)

# Combine probabilities
ensemble_probabilities = (
    weights[0] * rf_probabilities
    + weights[1] * xgb_probabilities
)

# Generate model classifications
predictions = (
    ensemble_probabilities >= threshold
).astype(int)

# Create prediction results
results = data.copy()

results["Model_Probability"] = ensemble_probabilities
results["Model_Prediction"] = predictions

# Generate descriptive prediction labels
results["Prediction_Label"] = results[
    "Model_Prediction"
].map({
    0: "Class 0",
    1: "Class 1"
})

# Create results folder
Path("results").mkdir(exist_ok=True)

# Save prediction results
output_path = (
    "results/synthetic_prediction_results.csv"
)

results.to_csv(output_path, index=False)

# Display summary
print("SYNTHETIC PREDICTION TEST COMPLETED")
print("=" * 50)

print("Total synthetic responses:", len(data))
print("Input features:", len(feature_columns))

print("\nPrediction distribution:")
print(results["Prediction_Label"].value_counts())

print("\nPrediction percentages:")
print(
    results["Prediction_Label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nAverage model probability:")
print(
    round(
        results["Model_Probability"].mean(),
        4
    )
)

print("\nFirst five predictions:")
print(
    results[
        [
            "Model_Probability",
            "Model_Prediction",
            "Prediction_Label"
        ]
    ].head()
)

print("\nResults saved successfully!")
print("Location:", output_path)

print("\nIMPORTANT:")
print("These are simulated questionnaire responses.")
print("Predictions are not confirmed medical diagnoses.")