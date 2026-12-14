import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression

# Load the new training dataset
train_data = pd.read_csv("data/train_final.csv")

# Separate inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Load the new fitted preprocessing transformer
preprocessor = joblib.load(
    "models/preprocessor_final.joblib"
)

# Transform training inputs
X_train_processed = preprocessor.transform(X_train)

# Create Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    solver="lbfgs",
    random_state=42
)

# Train the model
print("Training final Logistic Regression model...")

model.fit(X_train_processed, y_train)

# Save the retrained model
joblib.dump(
    model,
    "models/logistic_regression_final.joblib"
)

# Display training information
print("\nFINAL LOGISTIC REGRESSION TRAINING COMPLETED")
print("=" * 50)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: Logistic Regression")
print("Class weighting: Balanced")
print("Model classes:", model.classes_)

print("\nFinal model saved successfully!")
print("Location: models/logistic_regression_final.joblib")