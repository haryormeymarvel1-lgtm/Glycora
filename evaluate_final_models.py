import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Create results folder if necessary
Path("results").mkdir(exist_ok=True)

# Load validation dataset
validation_data = pd.read_csv(
    "data/validation_final.csv"
)

# Separate questionnaire inputs and target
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

# Load fitted preprocessing transformer
preprocessor = joblib.load(
    "models/preprocessor_final.joblib"
)

# Transform validation data for Logistic Regression
X_val_scaled = preprocessor.transform(X_val)

# Generate prediction probabilities
probabilities = {
    "Logistic Regression": (
        logistic_model.predict_proba(X_val_scaled)[:, 1]
    ),

    "Decision Tree": (
        decision_tree.predict_proba(X_val)[:, 1]
    ),

    "Random Forest": (
        random_forest.predict_proba(X_val)[:, 1]
    ),

    "XGBoost": (
        xgboost.predict_proba(X_val)[:, 1]
    )
}

# Combine Random Forest and XGBoost probabilities
probabilities["RF + XGBoost Ensemble"] = (
    0.5 * probabilities["Random Forest"]
    + 0.5 * probabilities["XGBoost"]
)

# Evaluate each model
results = []

print("FINAL MODEL VALIDATION")
print("=" * 55)

print("Validation records:", len(X_val))
print("Input features:", X_val.shape[1])

for name, probs in probabilities.items():

    # Apply standard classification threshold
    predictions = (probs >= 0.5).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_val, probs)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4)
    })

    # Display individual model results
    print("\n" + "=" * 55)
    print(name.upper())

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))


# Create comparison table
comparison = pd.DataFrame(results)

# Save comparison results
comparison.to_csv(
    "results/final_model_validation_comparison.csv",
    index=False
)

print("\n" + "=" * 55)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 55)

print(comparison.to_string(index=False))

print("\nVALIDATION COMPARISON COMPLETED!")
print(
    "Results saved to: "
    "results/final_model_validation_comparison.csv"
)