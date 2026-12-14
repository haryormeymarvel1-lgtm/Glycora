import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load the prepared questionnaire dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

# Separate questionnaire inputs and target
X = data.drop(columns=["Diabetes_binary"])
y = data["Diabetes_binary"]

# Group identical questionnaire response profiles
groups = pd.factorize(
    X.astype(str).agg("|".join, axis=1)
)[0]

# Create a stratified group splitter
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Generate training and testing indices
train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

# Create training and testing datasets
X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

# Combine inputs and target for saving
train_data = X_train.copy()
train_data["Diabetes_binary"] = y_train.values

test_data = X_test.copy()
test_data["Diabetes_binary"] = y_test.values

# Save the datasets
train_data.to_csv("data/train_dataset.csv", index=False)
test_data.to_csv("data/test_dataset.csv", index=False)

# Display splitting results
print("DATASET SPLITTING COMPLETED")
print("=" * 45)

print("\nTraining dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)

print("\nTraining percentage:",
      round(len(train_data) / len(data) * 100, 2), "%")

print("Testing percentage:",
      round(len(test_data) / len(data) * 100, 2), "%")

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True).mul(100).round(2))

print("\nTesting class distribution:")
print(y_test.value_counts(normalize=True).mul(100).round(2))

# Verify that identical input profiles do not cross splits
train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])

print("\nOverlapping questionnaire profiles:",
      len(train_groups.intersection(test_groups)))

print("\nDataset splitting finished successfully!")