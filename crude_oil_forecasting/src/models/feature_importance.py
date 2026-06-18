import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_parquet(
    "data/processed/brent_features.parquet"
)

X = df.drop(columns=["Date", "target"])
y = df["target"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print(importance.head(15))