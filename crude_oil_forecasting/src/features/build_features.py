import pandas as pd
from pathlib import Path

from ta.momentum import RSIIndicator
from ta.trend import MACD

INPUT_FILE = Path("data/raw/brent_daily.csv")
OUTPUT_FILE = Path("data/processed/brent_features.parquet")

df = pd.read_csv(INPUT_FILE)

# -----------------------
# Close price
# -----------------------
df["Close"] = df["Close"].astype(float)

# -----------------------
# Lag Features
# -----------------------
for lag in [1, 3, 5, 7, 14, 30]:
    df[f"lag_{lag}"] = df["Close"].shift(lag)

# -----------------------
# Rolling Mean
# -----------------------
for window in [7, 14, 30]:
    df[f"rolling_mean_{window}"] = df["Close"].rolling(window).mean()

# -----------------------
# Rolling Std
# -----------------------
for window in [7, 14, 30]:
    df[f"rolling_std_{window}"] = df["Close"].rolling(window).std()

# -----------------------
# Date Features
# -----------------------
df["Date"] = pd.to_datetime(df["Date"])

df["month"] = df["Date"].dt.month
df["quarter"] = df["Date"].dt.quarter
df["day_of_week"] = df["Date"].dt.dayofweek

# -----------------------
# Returns
# -----------------------
df["return_1"] = df["Close"].pct_change(1)
df["return_7"] = df["Close"].pct_change(7)

# -----------------------
# Momentum
# -----------------------
df["momentum_7"] = df["Close"] - df["Close"].shift(7)

# -----------------------
# Volatility
# -----------------------
df["volatility_7"] = df["Close"].pct_change().rolling(7).std()

# -----------------------
# Moving Average
# -----------------------
df["sma_7"] = df["Close"].rolling(7).mean()

# -----------------------
# RSI (NEW)
# -----------------------
df["rsi_14"] = RSIIndicator(close=df["Close"], window=14).rsi()

# -----------------------
# MACD (NEW)
# -----------------------
macd = MACD(close=df["Close"])
df["macd"] = macd.macd()
df["macd_signal"] = macd.macd_signal()
df["macd_diff"] = macd.macd_diff()

# -----------------------
# Target
# -----------------------
df["target"] = df["Close"].shift(-1)

# -----------------------
# Clean
# -----------------------
df = df.dropna()

# -----------------------
# Save
# -----------------------
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(OUTPUT_FILE, index=False)

print(df.head())
print(df.shape)