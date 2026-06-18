from fastapi import FastAPI
import pandas as pd
import joblib
from datetime import datetime
import csv
from pathlib import Path

app = FastAPI(
    title="Crude Oil Forecast API",
    version="1.0.0"
)

# -------------------------
# LOAD MODELS ON STARTUP
# -------------------------
hgb_model = joblib.load("models/brent_model.pkl")
xgb_model = joblib.load("models/brent_xgb_model.pkl")

# -------------------------
# HOME
# -------------------------
@app.get("/")
def home():
    return {
        "message": "Brent Crude Forecast API Running"
    }

# -------------------------
# PREDICT ENDPOINT
# -------------------------
@app.get("/predict")
def predict(model: str = "hgb"):

    # -------------------------
    # LOAD LATEST DATA
    # -------------------------
    df = pd.read_parquet(
        "data/processed/brent_features.parquet"
    )

    latest = df.iloc[[-1]]

    X = latest.drop(
        columns=["Date", "target"]
    )

    # -------------------------
    # SELECT MODEL
    # -------------------------
    if model == "xgb":
        selected_model = xgb_model
        model_name = "XGBoost"
    else:
        selected_model = hgb_model
        model_name = "HistGradientBoosting"

    # -------------------------
    # PREDICT
    # -------------------------
    forecast = selected_model.predict(X)[0]
    forecast = round(float(forecast), 2)

    # -------------------------
    # SAVE PREDICTION HISTORY (NEW)
    # -------------------------
    log_file = Path("data/predictions.csv")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # create file with header if not exists
    if not log_file.exists():
        with open(log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "model", "forecast"])

    # append data
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now(),
            model_name,
            forecast
        ])

    # -------------------------
    # RESPONSE
    # -------------------------
    return {
        "forecast": forecast,
        "model": model_name,
        "horizon": "T+1"
    }