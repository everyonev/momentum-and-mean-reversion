import pandas as pd
import matplotlib.pyplot as plt

def load_prices():
    # index_col = 0 makes the first column, the dates, the row index instead of an ordinary column. Each row then is a date, and each column is one ETF's price.
    # parse_dates = True turns that index from text like "2007-01-03" into real datetimes. Without it, things like .resample("M") for month-end rebalancing, slicing with prices["2000"], and date-aware plots won't work. 
    return pd.read_csv("~/momentum-and-mean-reversion/data/prices.csv", index_col = 0, parse_dates = True)

def returns():
    px = load_prices()
    rets = px.pct_change().dropna()
    #pct_change() returns a DataFrame with the same shape as prices, where each cell is that day's simple return: (today's price − yesterday's price) / yesterday's price, or p_t / p_{t-1} − 1.
    return rets

def cummulative(rets):
    cumm = (1+rets).cumprod()
    return cumm

def volatility(rets):
    return rets.std()*(252**0.5) #std() is the standard deviation

def correlationMatrix(rets):
    return rets.corr().round(2)

rets = returns()
cum = cummulative(rets)
vol = volatility(rets)
cor = correlationMatrix(rets)


#cum.plot(figsize=(10, 5), logy=True)
#plt.show()


