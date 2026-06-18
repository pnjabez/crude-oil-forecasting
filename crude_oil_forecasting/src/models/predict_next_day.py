import pandas as pd
import joblib

model = joblib.load(
    "models/brent_model.pkl"
)

df = pd.read_parquet(
    "data/processed/brent_features.parquet"
)

latest = df.iloc[[-1]]

X = latest.drop(
    columns=["Date", "target"]
)

prediction = model.predict(X)

print(
    f"Next Day Brent Forecast: ${prediction[0]:.2f}"
)