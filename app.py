
from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
from datetime import datetime

app = Flask(__name__)


# =====================================
# LOAD MACHINE LEARNING MODELS
# =====================================

car_model = joblib.load("models/vehicle_model_compressed.pkl")
bike_model = joblib.load("models/bike_model.pkl")
electronics_model = joblib.load("models/electronics_model.pkl")


# =====================================
# LOAD VEHICLE DATASETS
# =====================================

car_data = pd.read_csv("datasets/vehicles.csv")
bike_data = pd.read_csv("datasets/Bikes.csv")


# Get car brands and models
car_models = {}

for brand in car_data["brand"].dropna().unique():

    models = car_data[
        car_data["brand"] == brand
    ]["model"].dropna().unique().tolist()

    car_models[brand] = sorted(models)


# Get bike brands and models
bike_models = {}

for brand in bike_data["Brand"].dropna().unique():

    models = bike_data[
        bike_data["Brand"] == brand
    ]["Model"].dropna().unique().tolist()

    bike_models[brand] = sorted(models)


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================
# CAR AND BIKE PRICE PREDICTION
# =====================================

@app.route("/vehicle", methods=["GET", "POST"])
def vehicle():

    if request.method == "POST":

        vehicle_type = request.form.get("vehicle_type")
        brand = request.form.get("brand")
        model_name = request.form.get("model")

        year = int(request.form.get("year"))
        km_driven = float(request.form.get("km_driven"))

        owner = request.form.get("owner")

        current_year_value = datetime.now().year

        # -----------------------------
        # CAR PREDICTION
        # -----------------------------

        if vehicle_type == "car":

            fuel_type = request.form.get("fuel_type")
            transmission = request.form.get("transmission_type")

            input_data = pd.DataFrame([{

                "brand": brand,
                "model": model_name,
                "vehicle_age": current_year_value - year,
                "km_driven": km_driven,
                "seller_type": np.nan,
                "fuel_type": fuel_type,
                "transmission_type": transmission,
                "mileage": np.nan,
                "engine": np.nan,
                "max_power": np.nan,
                "seats": np.nan

            }])

            prediction = car_model.predict(input_data)[0]

        # -----------------------------
        # BIKE PREDICTION
        # -----------------------------

        elif vehicle_type == "bike":

            input_data = pd.DataFrame([{

                "Brand": brand,
                "Model": model_name,
                "Year": year,
                "Seller_Type": np.nan,
                "Owner": owner,
                "KM_Driven": km_driven,
                "Ex_Showroom_Price": np.nan

            }])

            prediction = bike_model.predict(input_data)[0]

        else:

            return "Invalid vehicle type", 400

        return render_template(
            "result.html",
            price=round(prediction, 2)
        )

    # Display vehicle form
    return render_template(
        "vehicle.html",
        car_models=car_models,
        bike_models=bike_models
    )


# =====================================
# ELECTRONICS PRICE PREDICTION
# =====================================

@app.route("/electronics", methods=["GET", "POST"])
def electronics():

    if request.method == "POST":

        network = request.form.get("network")

        current_year_value = datetime.now().year

        input_data = pd.DataFrame([{

            "device_brand": request.form.get("device_brand"),
            "os": request.form.get("os"),

            "screen_size": 6.0,

            "4g": "yes",

            "5g": "yes" if network == "5g" else "no",

            "rear_camera_mp": float(
                request.form.get("rear_camera_mp")
            ),

            "front_camera_mp": np.nan,

            "internal_memory": float(
                request.form.get("internal_memory")
            ),

            "ram": float(
                request.form.get("ram")
            ),

            "battery": float(
                request.form.get("battery")
            ),

            "weight": np.nan,

            "release_year": current_year_value,

            "days_used": float(
                request.form.get("days_used")
            )

        }])

        # Predict normalized resale price
        prediction = electronics_model.predict(input_data)[0]

        # Convert logarithmic price to approximate INR
        price_eur = np.exp(prediction)

        eur_to_inr = 98.813

        price_inr = price_eur * eur_to_inr

        return render_template(
            "electronics_result.html",
            price=round(price_inr)
        )

    return render_template("electronics.html")


# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(debug=True)
