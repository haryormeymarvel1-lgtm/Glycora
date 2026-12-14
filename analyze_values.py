import pandas as pd

# Load the questionnaire dataset
data = pd.read_csv("data/diabetes_questionnaire_raw.csv")

print("QUESTIONNAIRE RESPONSE ANALYSIS")

# Examine each input feature
for column in data.columns:

    # Skip the target variable
    if column == "Diabetes_binary":
        continue

    print("\n" + "=" * 45)
    print(f"FEATURE: {column}")

    unique_values = data[column].nunique()

    print("Number of unique values:", unique_values)

    if unique_values <= 20:

        print("\nResponse value distribution:")
        print(data[column].value_counts().sort_index())

    else:

        print("\nNumerical summary:")
        print(data[column].describe())

        print("\n10 most common responses:")
        print(data[column].value_counts().head(10))

print("\nANALYSIS COMPLETED!")