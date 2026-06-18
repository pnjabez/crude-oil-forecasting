import yfinance as yf
from pathlib import Path

SAVE_PATH = Path("data/raw")
SAVE_PATH.mkdir(parents=True, exist_ok=True)

df = yf.download(
    "BZ=F",
    start="2007-01-01",
    auto_adjust=True
)

# Flatten MultiIndex columns
if hasattr(df.columns, "droplevel"):
    df.columns = df.columns.droplevel(1)

df.reset_index(inplace=True)

df.to_csv(
    SAVE_PATH / "brent_daily.csv",
    index=False
)

print(df.head())
print(df.shape)