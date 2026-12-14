import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

# Load the new training dataset
train_data = pd.read_csv("data/train_final.csv")

# Separate questionnaire inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=50,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Train the model
print("Training final Random Forest model...")

model.fit(X_train, y_train)

# Save the retrained model
joblib.dump(
    model,
    "models/random_forest_final.joblib"
)

# Display training information
print("\nFINAL RANDOM FOREST TRAINING COMPLETED")
print("=" * 50)

print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Algorithm: Random Forest")
print("Number of trees:", model.n_estimators)
print("Maximum tree depth:", model.max_depth)
print("Class weighting: Balanced Subsample")

print("\nModel classes:", model.classes_)

print("\nFinal model saved successfully!")
print("Location: models/random_forest_final.joblib")