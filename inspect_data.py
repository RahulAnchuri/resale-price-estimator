
import pandas as pd

electronics = pd.read_csv("datasets/used_device_data.csv")

print("ELECTRONICS DATASET")

print("\nFIRST 5 RECORDS:")
print(electronics.head())

print("\nCOLUMN NAMES:")
print(electronics.columns)

print("\nDATASET SIZE:")
print(electronics.shape)

print("\nMISSING VALUES:")
print(electronics.isnull().sum())
import pandas as pd

data = pd.read_csv("datasets/used_device_data.csv")

print(data[["normalized_used_price", "normalized_new_price"]].head(10))