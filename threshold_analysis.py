import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

# Load validation dataset
validation_data = pd.read_csv(
    "data/validation_final.csv"
)

# Separate inputs and target
X_val = validation_data.drop(
    columns=["Diabetes_binary"]
)

y_val = validation_data["Diabetes_binary"]

# Load trained models
logistic_model = joblib.load(
    "models/logistic_regression_final.joblib"
)

decision_tree = joblib.load(
    "models/decision_tree_final.joblib"
)

random_forest = joblib.load(
    "models/random_forest_final.joblib"
)

xgboost = joblib.load(
    "models/xgboost_final.joblib"
)

# Load preprocessing transformer
preprocessor = joblib.load(
    "models/preprocessor_final.joblib"
)

# Transform validation data for Logistic Regression
X_val_scaled = preprocessor.transform(X_val)

# Generate prediction probabilities
model_probabilities = {
    "Logistic Regression":
        logistic_model.predict_proba(X_val_scaled)[:, 1],

    "Decision Tree":
        decision_tree.predict_proba(X_val)[:, 1],

    "Random Forest":
        random_forest.predict_proba(X_val)[:, 1],

    "XGBoost":
        xgboost.predict_proba(X_val)[:, 1]
}

# Create Random Forest + XGBoost ensemble
model_probabilities["RF + XGBoost Ensemble"] = (
    0.5 * model_probabilities["Random Forest"]
    + 0.5 * model_probabilities["XGBoost"]
)

# Thresholds to investigate
thresholds = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

print("CLASSIFICATION THRESHOLD ANALYSIS")
print("=" * 55)

for model_name, probabilities in model_probabilities.items():

    print("\nMODEL:", model_name)
    print("-" * 45)

    for threshold in thresholds:

        # Generate predictions
        predictions = (
            probabilities >= threshold
        ).astype(int)

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        # Calculate metrics
        accuracy = accuracy_score(
            y_val, predictions
        )

        precision = precision_score(
            y_val, predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val, predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val, predictions,
            zero_division=0
        )

        specificity = tn / (tn + fp)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "Specificity": specificity,
            "True_Positive": tp,
            "False_Positive": fp,
            "True_Negative": tn,
            "False_Negative": fn
        })

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f} | "
            f"F1: {f1:.3f}"
        )

# Convert results into a DataFrame
results_df = pd.DataFrame(results)

# Save all threshold results
results_df.to_csv(
    "results/threshold_analysis_results.csv",
    index=False
)

# Find the highest F1 threshold for each model
best_results = (
    results_df.loc[
        results_df.groupby("Model")["F1_Score"].idxmax()
    ]
    .sort_values("F1_Score", ascending=False)
)

print("\nBEST F1-SCORE THRESHOLD FOR EACH MODEL")
print("=" * 60)

print(
    best_results[
        ["Model", "Threshold", "Precision",
         "Recall", "F1_Score", "Specificity"]
    ].round(4).to_string(index=False)
)

# Save best threshold results
best_results.to_csv(
    "results/best_model_thresholds.csv",
    index=False
)

print("\nTHRESHOLD ANALYSIS COMPLETED!")
print("All results saved in the results folder.")