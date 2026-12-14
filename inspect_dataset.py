import pandas as pd

# Load our downloaded dataset
data = pd.read_csv("data/diabetes_questionnaire_raw.csv")

# Display dataset size
print("DATASET SIZE:")
print(data.shape)

# Display all column names
print("\nALL DATASET COLUMNS:")

for number, column in enumerate(data.columns, 1):
    print(f"{number}. {column}")

# Display data types
print("\nDATA TYPES:")
print(data.dtypes)

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Check the target variable
print("\nDIABETES CLASS DISTRIBUTION:")
print(data["Diabetes_binary"].value_counts())