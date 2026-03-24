import pandas as pd
import numpy as np

monthly = pd.read_csv("hdfc_liquid_last_10_years_monthly.csv")

# Lagged returns
monthly['Lag_Return_3M'] = monthly['Return'].shift(3)
monthly['Lag_Return_6M'] = monthly['Return'].shift(6)

# Rolling mean (carry / accrual)
monthly['Rolling_Mean_6M'] = monthly['Return'].rolling(6).mean()

# Rolling volatility (risk proxy)
monthly['Rolling_Vol_6M'] = monthly['Return'].rolling(6).std()
monthly['Rolling_Vol_12M'] = monthly['Return'].rolling(12).std()

monthly['Target_Return'] = (
    monthly['Return'].shift(-1) +
    monthly['Return'].shift(-2) +
    monthly['Return'].shift(-3)
) / 3

monthly.dropna(inplace=True)

monthly.to_csv("hdfc_liquid_last_10_years_monthly_features.csv", index=False)