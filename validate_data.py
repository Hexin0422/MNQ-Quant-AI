
import pandas as pd

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 2. Basic information
print("===== MNQ DATA QUALITY REPORT =====")
print("Start date:", df.index.min())
print("End date:", df.index.max())
print("Total observations:", len(df))

# 3. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 4. Check duplicate dates
print("\nDuplicate dates:")
print(df.index.duplicated().sum())

# 5. Check date order
print("\nChronological order:")
print(df.index.is_monotonic_increasing)

# 6. Check invalid prices
invalid = df[
    (df["High"] < df["Low"]) |
    (df["High"] < df["Close"]) |
    (df["High"] < df["Open"]) |
    (df["Low"] > df["Close"]) |
    (df["Low"] > df["Open"]) |
    (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
]

print("\nInvalid price records:", len(invalid))

# 7. Check trading volume
print("Negative volume:", (df["Volume"] < 0).sum())
print("Zero volume:", (df["Volume"] == 0).sum())

print("\nData quality check completed.")
