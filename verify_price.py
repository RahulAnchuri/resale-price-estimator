import pandas as pd
import numpy as np

data = pd.read_csv("datasets/used_device_data.csv")

data["calculated_used_price"] = np.exp(data["normalized_used_price"])

print("\nPRICE COMPARISON:")

print(data[[
    "normalized_used_price",
    "normalized_new_price",
    "calculated_used_price"
]].head(10).to_string(index=False))

print("\nCalculated price range:")
print(data["calculated_used_price"].describe())