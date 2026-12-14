import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier

# Load the training questionnaire dataset
train_data = pd.read_csv("data/train_dataset.csv")

# Separate input features and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Create the Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    min_samples_leaf=100,
    class_weight="balanced",
    random_state=42
)

# Train the model
print("Training Decision Tree model...")

model.fit(X_train, y_train)

# Save the trained model
joblib.dump(
    model,
    "models/decision_tree_model.joblib"
)

# Display training information
print("\nDECISION TREE TRAINING COMPLETED")
print("=" * 45)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: Decision Tree")
print("Maximum tree depth:", model.get_depth())
print("Number of leaf nodes:", model.get_n_leaves())
print("Class weighting: Balanced")

print("\nModel classes:", model.classes_)

print("\nTrained model saved successfully!")
print("Location: models/decision_tree_model.joblib")