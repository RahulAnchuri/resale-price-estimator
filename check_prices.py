import pandas as pd

data = pd.read_csv("datasets/used_device_data.csv")

print("\nUSED PRICE AND NEW PRICE:")
print(data[["normalized_used_price", "normalized_new_price"]].head(10).to_string(index=False))

print("\nPRICE COLUMN INFORMATION:")
print(data[["normalized_used_price", "normalized_new_price"]].describe())
