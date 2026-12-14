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
    ConfusionMatrixDisplay,
    confusion_matrix
)

# Load testing dataset
test_data = pd.read_csv("data/test_dataset.csv")

# Separate questionnaire inputs and target
X_test = test_data.drop(columns=["Diabetes_binary"])
y_test = test_data["Diabetes_binary"]

# Load trained Random Forest model
model = joblib.load(
    "models/random_forest_model.joblib"
)

# Generate predictions
predictions = model.predict(X_test)

# Generate prediction probabilities
probabilities = model.predict_proba(X_test)[:, 1]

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

roc_auc = roc_auc_score(y_test, probabilities)

# Display evaluation results
print("RANDOM FOREST EVALUATION")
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

# Generate confusion matrix chart
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/random_forest_confusion_matrix.png",
    dpi=300
)

plt.show()

# Display confusion matrix values
print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, predictions))

print("\nRandom Forest evaluation completed successfully!")