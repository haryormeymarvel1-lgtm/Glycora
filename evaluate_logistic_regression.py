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
    ConfusionMatrixDisplay
)

# Load testing dataset
test_data = pd.read_csv("data/test_dataset.csv")

# Separate questionnaire inputs and target
X_test = test_data.drop(columns=["Diabetes_binary"])
y_test = test_data["Diabetes_binary"]

# Load the fitted preprocessing transformer
preprocessor = joblib.load("models/preprocessor.joblib")

# Load the trained Logistic Regression model
model = joblib.load(
    "models/logistic_regression_model.joblib"
)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Generate predictions
predictions = model.predict(X_test_processed)

# Generate prediction probabilities
probabilities = model.predict_proba(X_test_processed)[:, 1]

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

# Display results
print("LOGISTIC REGRESSION EVALUATION")
print("=" * 45)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Generate confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/logistic_regression_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nCONFUSION MATRIX")
from sklearn.metrics import confusion_matrix

print(confusion_matrix(y_test, predictions))

print("\nEvaluation completed successfully!")