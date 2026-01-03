import os, json, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# === Model save paths ===
MODEL_DIR = "house_pricing_model"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "house_price_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

# === Load Excel file ===
DATA_PATH = os.path.join("data", "house_prices.xlsx")
df = pd.read_excel(DATA_PATH, engine="openpyxl")

# Clean column names
df.columns = df.columns.str.strip()

# === Rename columns to match desired names ===
df = df.rename(columns={
    "Title": "Type",
    "Location": "City",
    "Neighborhood": "Area / Neighborhood"
})

# === Convert Price to numeric ===
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# === Create Price range column ===
def categorize_price(p):
    if pd.isna(p):
        return None
    if p < 50000:
        return "low"
    elif p < 150000:
        return "mid"
    elif p < 300000:
        return "high"
    else:
        return "luxury"

df["Price range"] = df["Price"].apply(categorize_price)

# === Clean Toilets column (extract digits) ===
df["Toilets"] = df["Toilets"].astype(str).str.extract(r'(\d+)').astype(float)

# === Convert boolean-like columns to True/False ===
for col in ["Serviced","Newly Built","Furnished"]:
    df[col] = df[col].astype(str).str.strip().str.lower().isin(["true","yes","1"])

# === Relaxed cleaning: only drop rows missing critical fields ===
# Only drop rows missing the most critical fields
required_cols = ["Price","Type","City"]
df = df.dropna(subset=required_cols)

# Fill missing numeric values with 0
df["Bedrooms"] = pd.to_numeric(df["Bedrooms"], errors="coerce").fillna(0)
df["Bathrooms"] = pd.to_numeric(df["Bathrooms"], errors="coerce").fillna(0)
df["Toilets"] = pd.to_numeric(df["Toilets"], errors="coerce").fillna(0)

# Fill missing categorical values with "Unknown"
for col in ["Currency","Price range","Area / Neighborhood"]:
    df[col] = df[col].fillna("Unknown")


# === Feature sets ===
categorical_cols = ["Type","City","Currency","Price range","Area / Neighborhood"]
boolean_cols = ["Serviced","Newly Built","Furnished"]
numeric_cols = ["Bedrooms","Bathrooms","Toilets"]

X = df[categorical_cols + boolean_cols + numeric_cols]
y = df["Price"].astype(float)

# === Train/validation split ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# === Preprocessing ===
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("bool", "passthrough", boolean_cols),
    ("num", "passthrough", numeric_cols),
])

# === Model pipeline ===
model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
pipe = Pipeline([("prep", preprocess), ("rf", model)])

# === Train ===
pipe.fit(X_train, y_train)
preds = pipe.predict(X_val)
mae = mean_absolute_error(y_val, preds)
print(f"Validation MAE: {mae:.2f}")

# === Save model + feature info ===
joblib.dump(pipe, MODEL_PATH)
with open(FEATURES_PATH, "w") as f:
    json.dump({
        "categorical_cols": categorical_cols,
        "boolean_cols": boolean_cols,
        "numeric_cols": numeric_cols,
        "target": "Price"
    }, f)

print(f"Saved model to {MODEL_PATH} and feature spec to {FEATURES_PATH}")
