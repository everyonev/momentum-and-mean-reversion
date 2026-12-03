import yfinance as yf, pandas as pd


tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]

px = yf.download(tickers, start = "2007-01-01", auto_adjust = True)["Close"]
px = px.dropna()
px.to_csv("~/momentum-and-mean-reversion/data/prices.csv")
print(px)