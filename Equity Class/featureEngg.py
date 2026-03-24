import pandas as pd

df = pd.read_csv("nifty50_monthly_cleaned.csv")

#Monthly Returns
df['Returns'] = df['Adj_close'].pct_change()

# Lagged returns
for lag in [1,3,6,12]:
    df[f'Lag_Return_{lag}M'] = df['Returns'].shift(lag)

# Rolling means on returns
for window in [3,6,12]:
    df[f'Rolling_Mean_{window}M'] = df['Returns'].rolling(window).mean()
    df[f'Rolling_Vol_{window}M'] = df['Returns'].rolling(window).std()

# Target variable
df['Target_Return'] = df['Returns'].shift(-1)

df.dropna(inplace=True)

df.to_csv("nifty50_eda.csv", index=False) 
print("Features added successfully!") 
print(df.head()) 
print(f"\nTotal rows: {len(df)}") 
print(f"Columns: {list(df.columns)}")

newdf=pd.read_csv("nifty50_eda.csv")
newdf.drop(columns=["Date","Adj_close","Close","High","Low","Open","Volume","Returns"],inplace=True)
newdf.to_csv("nifty50_eda_cleaned.csv", index=False)