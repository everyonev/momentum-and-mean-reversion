import pandas as pd


def load_prices():
    # index_col = 0 makes the first column, the dates, the row index instead of an ordinary column. Each row then is a date, and each column is one ETF's price.
    # parse_dates = True turns that index from text like "2007-01-03" into real datetimes. Without it, things like .resample("M") for month-end rebalancing, slicing with prices["2000"], and date-aware plots won't work. 
    return pd.read_csv("~/momentum-and-mean-reversion/data/prices.csv", index_col = 0, parse_dates = True)


px = load_prices()


#12-1 signal: the return over the past 12 months, skipping the most recent month. The skipped month avoids short-term reversal noise. One month is about 21 trading days and 12 months about 252.
#Hold an ETF (equal weight among those held) if its signal is positive, otherwise hold cash for that slot.
mom = px.shift(21)/px.shift(252) - 1

#Rebalance once a month, on the last trading day of each month
#groupby groups the rows by a label, the label being px.index.to_period(), which basically removes the days and keeps only the last day of the month as the representative (tail(1))

month_end = px.groupby(px.index.to_period("M")).tail(1).index
sig = mom.loc[month_end]


w = (sig > 0).astype(float) 

#w.sum(axis=1) adds the weights across ETFs, giving one total per date. 
# .replace(0, nan) swaps a total of 0 for NaN. That happens when no ETF has positive momentum and nothing is held. Dividing by 0 would give inf, while dividing by NaN gives NaN.
#w.div(..., axis=0) divides each row by its own total. axis=0 lines the totals up with the rows, not the columns.
#.fillna(0) turns those NaN rows into all-zero weights, meaning 100% in cash.

w = w.div(w.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0)

#reindex(px.index) puts the monthly rows onto every trading day, with NaN on the days in between.
#.ffill() copies each month-end's weights forward until the next rebalance, so you hold the position all month.
#.fillna(0) puts you in cash for the days before the first signal, during the first 12 months of warm-up.

w = w.reindex(px.index).ffill().fillna(0) 