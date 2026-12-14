import pandas as pd

files = [
    "train_final.csv",
    "validation_final.csv",
    "test_final.csv"
]

for filename in files:

    data = pd.read_csv("data/" + filename)

    print("\n", filename)
    print("-" * 40)

    print("Records:", len(data))

    print("\nTarget distribution:")
    print(data["Diabetes_binary"].value_counts().sort_index())

    print("\nTarget percentages:")
    print(
        data["Diabetes_binary"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

    print("\nMissing target values:",
          data["Diabetes_binary"].isnull().sum())