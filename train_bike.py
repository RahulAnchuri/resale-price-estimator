
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("Loading bike dataset...")

# Load dataset
df = pd.read_csv("datasets/bikes.csv")

# Remove rows without a selling price
df = df.dropna(subset=["Selling_Price"])

# Input features
X = df[
    [
        "Brand",
        "Model",
        "Year",
        "Seller_Type",
        "Owner",
        "KM_Driven",
        "Ex_Showroom_Price"
    ]
]

# Target
y = pd.to_numeric(df["Selling_Price"], errors="coerce")

# Remove invalid target values
valid_rows = y.notna() & (y > 0)
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Feature types
categorical_features = [
    "Brand",
    "Model",
    "Seller_Type",
    "Owner"
]

numerical_features = [
    "Year",
    "KM_Driven",
    "Ex_Showroom_Price"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numerical_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

# Machine learning model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining bike model...")

# Train
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nBIKE MODEL RESULTS")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 4))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/bike_model.pkl")

print("\nBike model saved successfully!")
