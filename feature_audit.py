import pandas as pd

# Load our original dataset
data = pd.read_csv("data/diabetes_questionnaire_raw.csv")

# Define the 21 questionnaire-based input features
features = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]

target = "Diabetes_binary"

print("QUESTIONNAIRE FEATURE AUDIT")
print("=" * 45)

# Check that all required columns exist
missing_columns = [
    col for col in features + [target]
    if col not in data.columns
]

print("\nMissing columns:", missing_columns)

print("Number of input features:", len(features))

# Check binary features
binary_features = [
    "HighBP", "HighChol", "CholCheck",
    "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
    target
]

print("\nBINARY FEATURE VALIDATION")

for col in binary_features:
    invalid = set(data[col].unique()) - {0, 1}

    if invalid:
        print(f"{col}: INVALID values {invalid}")
    else:
        print(f"{col}: PASS")

# Check categorical and numerical ranges
ranges = {
    "BMI": (12, 98),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8)
}

print("\nVALUE RANGE VALIDATION")

for col, (minimum, maximum) in ranges.items():
    valid = data[col].between(minimum, maximum).all()

    if valid:
        print(f"{col}: PASS")
    else:
        print(f"{col}: INVALID VALUES FOUND")

# Check missing values
print("\nTOTAL MISSING VALUES:")
print(data[features + [target]].isnull().sum().sum())

# Check duplicate records without deleting them
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# Confirm dataset dimensions
print("\nFINAL DATASET DIMENSIONS:")
print(data.shape)

print("\nFEATURE AUDIT COMPLETED!")