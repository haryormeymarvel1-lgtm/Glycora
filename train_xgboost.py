import pandas as pd
import joblib

from xgboost import XGBClassifier

# Load the training questionnaire dataset
train_data = pd.read_csv("data/train_dataset.csv")

# Separate input features and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Calculate class imbalance ratio
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

# Create XGBoost model
model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

# Train the model
print("Training XGBoost model...")

model.fit(X_train, y_train)

# Save the trained model
joblib.dump(
    model,
    "models/xgboost_model.joblib"
)

# Display training information
print("\nXGBOOST TRAINING COMPLETED")
print("=" * 45)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: XGBoost")
print("Number of boosting rounds:", model.n_estimators)
print("Maximum tree depth:", model.max_depth)
print("Learning rate:", model.learning_rate)
print("Class imbalance weight:", round(scale_pos_weight, 3))

print("\nModel classes:", model.classes_)

print("\nTrained model saved successfully!")
print("Location: models/xgboost_model.joblib")