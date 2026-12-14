import pandas as pd

# Load the original questionnaire dataset
data = pd.read_csv("data/diabetes_questionnaire_raw.csv")

# Select the 21 questionnaire-based input features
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

# Select the target variable
target = "Diabetes_binary"

# Separate inputs and target
X = data[features]
y = data[target]

# Combine them into a modelling dataset
model_data = pd.concat([X, y], axis=1)

# Save the prepared dataset
model_data.to_csv(
    "data/diabetes_modeling_dataset.csv",
    index=False
)

# Display preparation results
print("DATASET PREPARATION COMPLETED")
print("=" * 40)

print("Input features:", X.shape[1])
print("Target variable:", target)
print("Total records:", len(model_data))
print("Dataset dimensions:", model_data.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nSaved to: data/diabetes_modeling_dataset.csv")