import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

# Load training and testing datasets
train_data = pd.read_csv("data/train_dataset.csv")
test_data = pd.read_csv("data/test_dataset.csv")

# Separate inputs and target
X_train = train_data.drop(columns=["Diabetes_binary"])
y_train = train_data["Diabetes_binary"]

X_test = test_data.drop(columns=["Diabetes_binary"])
y_test = test_data["Diabetes_binary"]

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

# Transform testing data using the same fitted scaler
X_test_processed = preprocessor.transform(X_test)

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Convert processed data into DataFrames
X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Save processed datasets
X_train_processed.to_csv(
    "data/X_train_processed.csv",
    index=False
)

X_test_processed.to_csv(
    "data/X_test_processed.csv",
    index=False
)

# Save the fitted preprocessing transformer
joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

# Display results
print("DATA PREPROCESSING COMPLETED")
print("=" * 45)

print("\nTraining data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)

print("\nNumber of input features:", len(feature_names))

print("\nTraining missing values:")
print(X_train_processed.isnull().sum().sum())

print("\nTesting missing values:")
print(X_test_processed.isnull().sum().sum())

print("\nPreprocessing transformer saved successfully!")
print("Processed datasets saved successfully!")