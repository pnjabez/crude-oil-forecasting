import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

df = pd.read_parquet(
    "data/processed/brent_features.parquet"
)

X = df.drop(
    columns=["Date", "target"]
)

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    shuffle=False,
    test_size=0.2
)

model = HistGradientBoostingRegressor(
    random_state=42
)

model.fit(
    X_train,
    y_train
)

preds = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    preds
)

print("MAE:", mae)

Path("models").mkdir(
    exist_ok=True
)

joblib.dump(
    model,
    "models/brent_model.pkl"
)