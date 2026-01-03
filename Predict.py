import joblib
import json
import pandas as pd

# === Load model and feature info ===
MODEL_PATH = "house_pricing_model/house_price_model.pkl"
FEATURES_PATH = "house_pricing_model/feature_columns.json"

pipe = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r") as f:
    feature_info = json.load(f)

categorical_cols = feature_info["categorical_cols"]
boolean_cols = feature_info["boolean_cols"]
numeric_cols = feature_info["numeric_cols"]

# === Ask user for inputs ===
print("Enter property details for prediction:\n")

prop_type = input("Type (e.g. Detached Duplex): ")
city = input("City (e.g. Ikeja): ")
currency = input("Currency (e.g. NGN): ")
price_range = input("Price range (low/mid/high/luxury): ")
area = input("Area / Neighborhood: ")

serviced = input("Serviced? (yes/no): ").lower() == "yes"
newly_built = input("Newly Built? (yes/no): ").lower() == "yes"
furnished = input("Furnished? (yes/no): ").lower() == "yes"

bedrooms = int(input("Number of Bedrooms: "))
bathrooms = int(input("Number of Bathrooms: "))
toilets = int(input("Number of Toilets: "))

# === Build property dictionary ===
new_property = {
    "Type": prop_type,
    "City": city,
    "Currency": currency,
    "Price range": price_range,
    "Area / Neighborhood": area,
    "Serviced": serviced,
    "Newly Built": newly_built,
    "Furnished": furnished,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Toilets": toilets
}

# === Convert to DataFrame ===
X_new = pd.DataFrame([new_property], columns=categorical_cols + boolean_cols + numeric_cols)

# === Predict ===
predicted_price = pipe.predict(X_new)[0]
print(f"\nPredicted Price: {predicted_price:.2f}")
