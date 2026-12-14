import pandas as pd

# Load dataset
data = pd.read_csv("data/diabetes_questionnaire_raw.csv")

# Examine income responses
income_counts = data["Income"].value_counts().sort_index()

print("INCOME RESPONSE VALUES:")
print(income_counts)

print("\nTOTAL INCOME RECORDS:")
print(income_counts.sum())

print("\nTOTAL DATASET RECORDS:")
print(len(data))

print("\nUNIQUE INCOME VALUES:")
print(sorted(data["Income"].unique()))

print("\nMISSING INCOME VALUES:")
print(data["Income"].isnull().sum())