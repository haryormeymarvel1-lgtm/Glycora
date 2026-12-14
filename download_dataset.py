from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Download the CDC Diabetes Health Indicators dataset
print("Downloading diabetes questionnaire dataset...")

dataset = fetch_ucirepo(id=891)

# Separate the input features and target
X = dataset.data.features
y = dataset.data.targets

# Combine them into one dataframe
data = pd.concat([X, y], axis=1)

# Save the dataset inside our data folder
output_path = Path("data/diabetes_questionnaire_raw.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

data.to_csv(output_path, index=False)

# Display download information
print("\nDownload successful!")
print("Dataset shape:", data.shape)

print("\nDataset columns:")
print(data.columns.tolist())

print("\nFirst five records:")
print(data.head())