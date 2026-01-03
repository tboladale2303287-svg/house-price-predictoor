from flask import Flask, request, jsonify, render_template
import joblib, json, pandas as pd

pipe = joblib.load("house_pricing_model/house_price_model.pkl")
with open("house_pricing_model/feature_columns.json") as f:
    feature_info = json.load(f)

categorical_cols = feature_info["categorical_cols"]
boolean_cols = feature_info["boolean_cols"]
numeric_cols = feature_info["numeric_cols"]

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("form.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form.to_dict()

    # Convert checkboxes to booleans
    for col in boolean_cols:
        data[col] = col in data

    # Convert numbers
    for col in numeric_cols:
        data[col] = int(data.get(col, 0))

    X_new = pd.DataFrame([data], columns=categorical_cols + boolean_cols + numeric_cols)
    price = pipe.predict(X_new)[0]

    # Format nicely
    if price >= 1_000_000:
        display = f"₦{price/1_000_000:.2f} million"
    elif price >= 1_000:
        display = f"₦{price/1_000:.2f} thousand"
    else:
        display = f"₦{price:.2f}"

    return f"<h2>Predicted Price: {display}</h2>"
