import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load the complete modelling dataset
data = pd.read_csv("data/diabetes_modeling_dataset.csv")

# Separate questionnaire inputs and target
X = data.drop(columns=["Diabetes_binary"])
y = data["Diabetes_binary"]

# Group identical questionnaire response profiles
groups = pd.factorize(
    pd.MultiIndex.from_frame(X)
)[0]

print("CREATING FINAL DATASET SPLITS")
print("=" * 45)

# First split: 80% remaining, 20% final testing
outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

remaining_idx, test_idx = next(
    outer_split.split(X, y, groups)
)

# Prepare remaining 80% of records
X_remaining = X.iloc[remaining_idx].reset_index(drop=True)
y_remaining = y.iloc[remaining_idx].reset_index(drop=True)
groups_remaining = groups[remaining_idx]

# Second split: 70% training, 10% validation overall
inner_split = StratifiedGroupKFold(
    n_splits=8,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    inner_split.split(
        X_remaining,
        y_remaining,
        groups_remaining
    )
)

# Create the three datasets
train_data = X_remaining.iloc[train_idx].copy()
train_data["Diabetes_binary"] = y_remaining.iloc[train_idx].values

validation_data = X_remaining.iloc[val_idx].copy()
validation_data["Diabetes_binary"] = y_remaining.iloc[val_idx].values

test_data = X.iloc[test_idx].copy()
test_data["Diabetes_binary"] = y.iloc[test_idx].values

# Reset indexes
train_data.reset_index(drop=True, inplace=True)
validation_data.reset_index(drop=True, inplace=True)
test_data.reset_index(drop=True, inplace=True)

# Save datasets
train_data.to_csv("data/train_final.csv", index=False)
validation_data.to_csv("data/validation_final.csv", index=False)
test_data.to_csv("data/test_final.csv", index=False)

# Check for overlapping questionnaire profiles
train_groups = set(groups_remaining[train_idx])
val_groups = set(groups_remaining[val_idx])
test_groups = set(groups[test_idx])

train_val_overlap = len(train_groups & val_groups)
train_test_overlap = len(train_groups & test_groups)
val_test_overlap = len(val_groups & test_groups)

# Display results
print("\nDATASET SIZES")

print("Training:", train_data.shape)
print("Validation:", validation_data.shape)
print("Final testing:", test_data.shape)

print("\nDATASET PERCENTAGES")

for name, dataset in [
    ("Training", train_data),
    ("Validation", validation_data),
    ("Final testing", test_data)
]:
    percentage = len(dataset) / len(data) * 100
    print(f"{name}: {percentage:.2f}%")

print("\nCLASS DISTRIBUTION")

for name, dataset in [
    ("Training", train_data),
    ("Validation", validation_data),
    ("Final testing", test_data)
]:
    print(f"\n{name}:")
    print(
        dataset["Diabetes_binary"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

print("\nQUESTIONNAIRE PROFILE OVERLAP")

print("Training-validation:", train_val_overlap)
print("Training-testing:", train_test_overlap)
print("Validation-testing:", val_test_overlap)

print("\nFINAL DATASET SPLITTING COMPLETED!")