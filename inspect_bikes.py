
import pandas as pd

# Load bike dataset
df = pd.read_csv("datasets/bikes.csv")

print("\nBIKE DATASET")
print("-" * 40)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)
