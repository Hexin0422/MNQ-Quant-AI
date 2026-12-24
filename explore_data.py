
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 2. Create output folder
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# 3. Plot historical closing prices
plt.figure(figsize=(14, 6))

plt.plot(
    df.index,
    df["Close"],
    color="royalblue",
    linewidth=1.2,
    label="MNQ Close Price"
)

# 4. Chart settings
plt.title("MNQ Historical Closing Prices")
plt.xlabel("Date")
plt.ylabel("Price (Index Points)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# 5. Save chart
plt.savefig(
    "reports/figures/MNQ_price.png",
    dpi=300
)

# 6. Display chart
plt.show()
