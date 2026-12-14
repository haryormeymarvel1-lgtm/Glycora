import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression

# Load training and testing datasets
train_data = pd.read_csv("data/train_dataset.csv")

# Separate training inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Load the fitted preprocessing transformer
preprocessor = joblib.load("models/preprocessor.joblib")

# Transform the training inputs
X_train_processed = preprocessor.transform(X_train)

# Create the Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    solver="lbfgs",
    random_state=42
)

# Train the model
print("Training Logistic Regression model...")

model.fit(X_train_processed, y_train)

# Save the trained model
joblib.dump(
    model,
    "models/logistic_regression_model.joblib"
)

# Display training information
print("\nLOGISTIC REGRESSION TRAINING COMPLETED")
print("=" * 45)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: Logistic Regression")
print("Class weighting: Balanced")

print("\nModel classes:", model.classes_)

print("\nTrained model saved successfully!")
print("Location: models/logistic_regression_model.joblib")