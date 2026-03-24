import yfinance as yf

ticker = "^NSEI"  # NIFTY 50
data = yf.download(
    ticker,
    start="2015-01-01",
    interval="1mo",
    auto_adjust=False  # Keep Adj Close column separate
)

data.to_csv("nifty50_monthly.csv")
print(data.head())