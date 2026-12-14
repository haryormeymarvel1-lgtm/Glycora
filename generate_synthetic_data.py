import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible random generator
rng = np.random.default_rng(42)

# Number of synthetic respondents
N = 1000

# Helper function for probabilities
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Generate age categories using CDC-compatible codes
age = rng.choice(
    np.arange(1, 14),
    size=N,
    p=[
        0.12, 0.12, 0.11, 0.10,
        0.10, 0.09, 0.08, 0.07,
        0.06, 0.05, 0.04, 0.03, 0.03
    ]
)

# Sex: 0 = Female, 1 = Male
sex = rng.binomial(1, 0.5, N)

# Generate BMI
bmi = np.rint(
    rng.normal(
        24.5 + 0.8 * sex + 0.15 * age,
        4.5,
        N
    )
).clip(12, 60).astype(int)

# High blood pressure
high_bp = rng.binomial(
    1,
    sigmoid(-2.7 + 0.22 * (age - 1) + 0.04 * (bmi - 25))
)

# High cholesterol
high_chol = rng.binomial(
    1,
    sigmoid(
        -2.0 + 0.12 * (age - 1)
        + 0.05 * (bmi - 25)
        + 0.7 * high_bp
    )
)

# Cholesterol check
chol_check = rng.binomial(
    1,
    sigmoid(1.2 + 0.18 * (age - 1) + 0.2 * high_chol)
)

# Smoking history
smoker = rng.binomial(
    1,
    np.clip(0.06 + 0.08 * sex + 0.01 * (age >= 7), 0, 1)
)

# Stroke history
stroke = rng.binomial(
    1,
    sigmoid(-4.8 + 0.24 * (age - 1) + 0.6 * high_bp)
)

# Heart disease history
heart_disease = rng.binomial(
    1,
    sigmoid(
        -4.1 + 0.21 * (age - 1)
        + 0.7 * high_bp
        + 0.5 * high_chol
    )
)

# Physical activity
phys_activity = rng.binomial(
    1,
    sigmoid(1.3 - 0.12 * (age - 1) - 0.04 * (bmi - 25))
)

# Fruit consumption
fruits = rng.binomial(
    1,
    sigmoid(0.6 - 0.02 * (bmi - 25))
)

# Vegetable consumption
veggies = rng.binomial(
    1,
    sigmoid(0.8 - 0.02 * (bmi - 25))
)

# Heavy alcohol consumption
heavy_alcohol = rng.binomial(
    1,
    0.04 + 0.07 * sex
)

# Healthcare coverage indicator
any_healthcare = rng.binomial(
    1,
    0.60,
    N
)

# Unable to see doctor because of cost
no_doc_cost = rng.binomial(
    1,
    0.18,
    N
)

# General health: 1 = Excellent, 5 = Poor
health_score = (
    2.1
    + 0.35 * high_bp
    + 0.30 * high_chol
    + 0.25 * heart_disease
    + 0.15 * (bmi > 30)
    + 0.08 * (age - 1)
    + rng.normal(0, 0.9, N)
)

gen_health = np.rint(
    health_score
).clip(1, 5).astype(int)

# Mental health days: 0 to 30
mental_health = np.where(
    rng.random(N) < (0.65 - 0.08 * (gen_health - 1)),
    0,
    rng.integers(1, 31, N)
)

# Physical health days: 0 to 30
physical_health = np.where(
    rng.random(N) < (0.70 - 0.10 * (gen_health - 1)),
    0,
    rng.integers(1, 31, N)
)

# Difficulty walking
diff_walk = rng.binomial(
    1,
    sigmoid(
        -4.0 + 0.5 * (gen_health - 1)
        + 0.05 * (bmi - 25)
        + 0.12 * (age - 1)
        + 0.8 * high_bp
    )
)

# Education category: CDC-compatible codes 1 to 6
education = rng.choice(
    np.arange(1, 7),
    size=N,
    p=[0.02, 0.05, 0.10, 0.25, 0.28, 0.30]
)

# Income category: CDC-compatible codes 1 to 8
income = rng.choice(
    np.arange(1, 9),
    size=N,
    p=[0.05, 0.07, 0.10, 0.12, 0.15, 0.16, 0.17, 0.18]
)

# Assemble the 21 questionnaire features
data = pd.DataFrame({
    "HighBP": high_bp,
    "HighChol": high_chol,
    "CholCheck": chol_check,
    "BMI": bmi,
    "Smoker": smoker,
    "Stroke": stroke,
    "HeartDiseaseorAttack": heart_disease,
    "PhysActivity": phys_activity,
    "Fruits": fruits,
    "Veggies": veggies,
    "HvyAlcoholConsump": heavy_alcohol,
    "AnyHealthcare": any_healthcare,
    "NoDocbcCost": no_doc_cost,
    "GenHlth": gen_health,
    "MentHlth": mental_health,
    "PhysHlth": physical_health,
    "DiffWalk": diff_walk,
    "Sex": sex,
    "Age": age,
    "Education": education,
    "Income": income
})

# Create data folder if necessary
Path("data").mkdir(exist_ok=True)

# Save synthetic questionnaire responses
output_path = (
    "data/synthetic_nigerian_questionnaire_responses.csv"
)

data.to_csv(output_path, index=False)

# Display generation summary
print("SYNTHETIC DATA GENERATION COMPLETED")
print("=" * 50)

print("Number of synthetic respondents:", len(data))
print("Number of input features:", len(data.columns))

print("\nGender distribution:")
print(data["Sex"].map({
    0: "Female",
    1: "Male"
}).value_counts())

print("\nAge category distribution:")
print(data["Age"].value_counts().sort_index())

print("\nFirst five synthetic responses:")
print(data.head())

print("\nMissing values:", data.isnull().sum().sum())

print("\nSynthetic dataset saved successfully!")
print("Location:", output_path)