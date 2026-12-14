import joblib
import pandas as pd
from pathlib import Path

# Ensure the models directory exists
Path("models").mkdir(exist_ok=True)

# Load the retrained Random Forest model
random_forest = joblib.load(
    "models/random_forest_final.joblib"
)

# Load the retrained XGBoost model
xgboost = joblib.load(
    "models/xgboost_final.joblib"
)

# Define the questionnaire input features
feature_columns = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]

# Define ensemble weights
random_forest_weight = 0.5
xgboost_weight = 0.5

# Selected classification threshold
threshold = 0.50

# Create final model package
final_model = {
    "random_forest": random_forest,
    "xgboost": xgboost,
    "weights": [
        random_forest_weight,
        xgboost_weight
    ],
    "threshold": threshold,
    "feature_columns": feature_columns,
    "model_name": "Random Forest + XGBoost Ensemble"
}

# Save final model package
joblib.dump(
    final_model,
    "models/final_diabetes_model.joblib"
)

# Display preparation information
print("FINAL MODEL PREPARATION COMPLETED")
print("=" * 50)

print("Selected model: Random Forest + XGBoost")

print("Random Forest weight:",
      random_forest_weight)

print("XGBoost weight:",
      xgboost_weight)

print("Classification threshold:", threshold)

print("Number of input features:",
      len(feature_columns))

print("\nFinal model package saved successfully!")

print("Location: models/final_diabetes_model.joblib")