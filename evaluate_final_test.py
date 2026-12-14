import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load final testing dataset
test_data = pd.read_csv("data/test_final.csv")

# Load the final model package
final_model = joblib.load(
    "models/final_diabetes_model.joblib"
)

# Retrieve model components
random_forest = final_model["random_forest"]
xgboost = final_model["xgboost"]

weights = final_model["weights"]
threshold = final_model["threshold"]

feature_columns = final_model["feature_columns"]

# Separate questionnaire inputs and target
X_test = test_data[feature_columns]
y_test = test_data["Diabetes_binary"]

# Generate prediction probabilities
rf_probabilities = random_forest.predict_proba(X_test)[:, 1]

xgb_probabilities = xgboost.predict_proba(X_test)[:, 1]

# Combine prediction probabilities
ensemble_probabilities = (
    weights[0] * rf_probabilities
    + weights[1] * xgb_probabilities
)

# Generate final predictions
predictions = (
    ensemble_probabilities >= threshold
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

# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

specificity = tn / (tn + fp)

# Display evaluation results
print("FINAL DIABETES MODEL EVALUATION")
print("=" * 50)

print("Selected Model: Random Forest + XGBoost Ensemble")
print("Testing records:", len(X_test))
print("Input features:", len(feature_columns))
print("Classification threshold:", threshold)

print("\nPERFORMANCE METRICS")
print("-" * 40)

print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"F1-Score:    {f1:.4f}")
print(f"ROC-AUC:     {roc_auc:.4f}")
print(f"Specificity: {specificity:.4f}")

# Display classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Display confusion matrix
print("\nCONFUSION MATRIX")

cm = confusion_matrix(y_test, predictions)

print(cm)

# Generate confusion matrix chart
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Final Diabetes Model Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/final_diabetes_confusion_matrix.png",
    dpi=300
)

plt.show()

# Save evaluation metrics
results = pd.DataFrame([{
    "Model": "Random Forest + XGBoost Ensemble",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "Specificity": specificity,
    "True_Negative": tn,
    "False_Positive": fp,
    "False_Negative": fn,
    "True_Positive": tp
}])

results.to_csv(
    "results/final_diabetes_model_evaluation.csv",
    index=False
)

print("\nFinal evaluation completed successfully!")
print("Evaluation metrics saved in results folder.")