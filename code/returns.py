import pandas as pd


def load_prices():
    return pd.read_csv("~/momentum-and-mean-reversion/data/prices.csv", index_col = 0, parse_dates = True)


def returns():
    px = load_prices()
    rets = px.pct_change().dropna()
    return rets

def cummulative(rets):
    cumm = (1+rets).cumprod()
    return cumm

