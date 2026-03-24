import requests
import pandas as pd

url = "https://api.mfapi.in/mf/119551"  # HDFC Liquid Fund
data = requests.get(url).json()

df = pd.DataFrame(data['data'])

df['date'] = pd.to_datetime(df['date'], dayfirst=True)
df['nav'] = df['nav'].astype(float)

# sort ascending
df = df.sort_values('date')

# keep last 10 years only
cutoff_date = df['date'].max() - pd.DateOffset(years=10)
df_10y = df[df['date'] >= cutoff_date]

df_10y.to_csv("hdfc_liquid_last_10_years.csv", index=False)
