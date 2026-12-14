import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier

# Load the new training dataset
train_data = pd.read_csv("data/train_final.csv")

# Separate questionnaire inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    min_samples_leaf=100,
    class_weight="balanced",
    random_state=42
)

# Train the model
print("Training final Decision Tree model...")

model.fit(X_train, y_train)

# Save the retrained model
joblib.dump(
    model,
    "models/decision_tree_final.joblib"
)

# Display training information
print("\nFINAL DECISION TREE TRAINING COMPLETED")
print("=" * 50)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: Decision Tree")
print("Maximum tree depth:", model.get_depth())
print("Number of leaf nodes:", model.get_n_leaves())
print("Class weighting: Balanced")

print("\nModel classes:", model.classes_)

print("\nFinal model saved successfully!")
print("Location: models/decision_tree_final.joblib")