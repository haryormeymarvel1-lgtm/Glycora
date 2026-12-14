import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load testing dataset
test_data = pd.read_csv("data/test_dataset.csv")

# Separate inputs and target
X_test = test_data.drop(columns=["Diabetes_binary"])
y_test = test_data["Diabetes_binary"]

# Load trained models
random_forest = joblib.load(
    "models/random_forest_model.joblib"
)

xgboost = joblib.load(
    "models/xgboost_model.joblib"
)

print("COMBINING RANDOM FOREST AND XGBOOST")
print("=" * 50)

# Obtain prediction probabilities
rf_probabilities = random_forest.predict_proba(X_test)[:, 1]

xgb_probabilities = xgboost.predict_proba(X_test)[:, 1]

# Combine probabilities using equal weights
ensemble_probabilities = (
    0.5 * rf_probabilities +
    0.5 * xgb_probabilities
)

# Convert probabilities into class predictions
predictions = (
    ensemble_probabilities >= 0.5
).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, ensemble_probabilities
)

# Display results
print("\nENSEMBLE MODEL EVALUATION")
print("=" * 45)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_test, predictions)

print("\nCONFUSION MATRIX")
print(cm)

# Generate confusion matrix chart
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Random Forest + XGBoost Ensemble")
plt.tight_layout()

plt.savefig(
    "results/ensemble_confusion_matrix.png",
    dpi=300
)

plt.show()

# Save ensemble components and weights
joblib.dump(
    {
        "random_forest": random_forest,
        "xgboost": xgboost,
        "weights": [0.5, 0.5],
        "threshold": 0.5
    },
    "models/ensemble_model.joblib"
)

print("\nEnsemble model saved successfully!")
print("Location: models/ensemble_model.joblib")

print("\nENSEMBLE EVALUATION COMPLETED!")