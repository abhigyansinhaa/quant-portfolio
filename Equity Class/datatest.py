import pandas as pd

df = pd.read_csv("nifty50_monthly_cleaned.csv")

# Check current dtype of Date column
print("Current Date dtype:", df['Date'].dtype)
print("\nSample Date values:")
print(df['Date'].head())

# Convert to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Verify conversion
print("\nAfter conversion:")
print("Date dtype:", df['Date'].dtype)
print(df['Date'].head())