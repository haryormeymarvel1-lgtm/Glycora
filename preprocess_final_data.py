import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

# Load the new training and validation datasets
train_data = pd.read_csv("data/train_final.csv")
validation_data = pd.read_csv("data/validation_final.csv")

# Separate questionnaire inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

X_validation = validation_data.drop(
    columns=["Diabetes_binary"]
)
y_validation = validation_data["Diabetes_binary"]

# Features that require scaling
scaled_features = [
    "BMI",
    "MentHlth",
    "PhysHlth",
    "GenHlth",
    "Age",
    "Education",
    "Income"
]

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), scaled_features)
    ],
    remainder="passthrough",
    verbose_feature_names_out=False
)

# Fit using training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation data
X_validation_processed = preprocessor.transform(
    X_validation
)

# Retrieve feature names
feature_names = preprocessor.get_feature_names_out()

# Convert processed data into DataFrames
X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_validation_processed = pd.DataFrame(
    X_validation_processed,
    columns=feature_names
)

# Restore target columns for convenience
X_train_processed["Diabetes_binary"] = y_train.values

X_validation_processed["Diabetes_binary"] = (
    y_validation.values
)

# Save processed datasets
X_train_processed.to_csv(
    "data/train_final_processed.csv",
    index=False
)

X_validation_processed.to_csv(
    "data/validation_final_processed.csv",
    index=False
)

# Save the fitted preprocessing transformer
joblib.dump(
    preprocessor,
    "models/preprocessor_final.joblib"
)

# Display results
print("FINAL DATA PREPROCESSING COMPLETED")
print("=" * 45)

print("\nTraining dataset:", X_train_processed.shape)

print("Validation dataset:", X_validation_processed.shape)

print("\nNumber of input features:", len(feature_names))

print(
    "\nTraining missing values:",
    X_train_processed.isnull().sum().sum()
)

print(
    "Validation missing values:",
    X_validation_processed.isnull().sum().sum()
)

print("\nFinal preprocessing transformer saved!")
print("Location: models/preprocessor_final.joblib")

print("\nProcessed datasets saved successfully!")