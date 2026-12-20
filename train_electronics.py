
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load electronics dataset
data = pd.read_csv("datasets/used_device_data.csv")

# 2. Select input features
features = [
    "device_brand",
    "os",
    "screen_size",
    "4g",
    "5g",
    "rear_camera_mp",
    "front_camera_mp",
    "internal_memory",
    "ram",
    "battery",
    "weight",
    "release_year",
    "days_used"
]

target = "normalized_used_price"

X = data[features]
y = data[target]

# 3. Separate numerical and categorical columns
numeric_columns = [
    "screen_size",
    "rear_camera_mp",
    "front_camera_mp",
    "internal_memory",
    "ram",
    "battery",
    "weight",
    "release_year",
    "days_used"
]

categorical_columns = [
    "device_brand",
    "os",
    "4g",
    "5g"
]

# 4. Handle missing values
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 5. Preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 6. Create Machine Learning model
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
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 8. Train model
print("Training electronics model...")

model.fit(X_train, y_train)

# 9. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nELECTRONICS MODEL RESULTS")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Mean Absolute Error:", round(mae, 4))
print("R2 Score:", round(r2, 4))

# 10. Save model
joblib.dump(model, "models/electronics_model.pkl")

print("\nElectronics model saved successfully!")
