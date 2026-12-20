
import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load dataset
data = pd.read_csv("datasets/vehicles.csv")

# 2. Select input columns
features = [
    "brand",
    "model",
    "vehicle_age",
    "km_driven",
    "seller_type",
    "fuel_type",
    "transmission_type",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

target = "selling_price"

# 3. Convert numeric columns
numeric_columns = [
    "vehicle_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

for col in numeric_columns:
    data[col] = (
        data[col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.extract(r"([-+]?\d*\.?\d+)")[0]
    )
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Convert selling price
data[target] = pd.to_numeric(
    data[target].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

# Remove records without a valid selling price
data = data.dropna(subset=[target])
data = data[data[target] > 0]

X = data[features]
y = data[target]

# 4. Separate categorical and numerical columns
categorical_columns = [
    "brand", "model", "seller_type",
    "fuel_type", "transmission_type"
]

# 5. Create preprocessing pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 6. Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train model
print("Training vehicle model...")
model.fit(X_train, y_train)

# 9. Test model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL RESULTS")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))

# 10. Save trained model
joblib.dump(model, "models/vehicle_model.pkl")

print("\nVehicle model saved successfully!")
