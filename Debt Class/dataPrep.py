import pandas as pd
import numpy as np

df = pd.read_csv("Debt Class/hdfc_liquid_last_10_years.csv", parse_dates=['date'])
df = df.sort_values('date')

# Convert daily NAV to monthly NAV (last available NAV each month)
monthly = (
    df.set_index('date')
      .resample('M')
      .last()
      .dropna()
)

# Monthly returns (%)
monthly['Return'] = monthly['nav'].pct_change() * 100
monthly.dropna(inplace=True)

monthly.to_csv("Debt Class/hdfc_liquid_last_10_years_monthly.csv", index=False)