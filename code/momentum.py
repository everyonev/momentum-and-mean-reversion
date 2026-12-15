import pandas as pd
import returns
import matplotlib.pyplot as plt
import numpy as np

def load_prices():
    # index_col = 0 makes the first column, the dates, the row index instead of an ordinary column. Each row then is a date, and each column is one ETF's price.
    # parse_dates = True turns that index from text like "2007-01-03" into real datetimes. Without it, things like .resample("M") for month-end rebalancing, slicing with prices["2000"], and date-aware plots won't work. 
    return pd.read_csv("~/momentum-and-mean-reversion/data/prices.csv", index_col = 0, parse_dates = True)


px = load_prices()

S = 21
M = 6
L = S*M
#12-1 signal: the return over the past 12 months, skipping the most recent month. The skipped month avoids short-term reversal noise. One month is about 21 trading days and 12 months about 252.
#Hold an ETF (equal weight among those held) if its signal is positive, otherwise hold cash for that slot.
mom = px.shift(S)/px.shift(L) - 1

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


def run(w,bps = 0.0):
    """
    Daily NET return of a strategy, given its target weights.

    INPUTS
      w   : DataFrame (dates x ETFs) of weights decided at each day's CLOSE,
            already held between rebalances (output of the weights step).
            w[i,t] = fraction of wealth in ETF i, decided with prices up to t.
      bps : trading cost per unit of turnover, in basis points
            (1 bp = 0.01% = 1e-4). 0 = frictionless.

    STEPS (i = ETF, t = day, r[i,t] = P[i,t]/P[i,t-1] - 1)
      1. w_eff[i,t] = w[i,t-1]                       w.shift(1)
         Weights decided at close t-1 are what we HOLD during day t.
         w[t] uses the close of t, which also ends r[t], so using w[t]
         against r[t] would be look-ahead bias.
         .reindex(rets.index): align rows with the returns.
         .fillna(0): no position (cash) where nothing is known yet.

      2. gross[t] = sum_i w_eff[i,t] * r[i,t]
         Portfolio return before costs (weighted average of ETF returns).

      3. TO[t] = sum_i |w_eff[i,t] - w_eff[i,t-1]|
         Fraction of the portfolio traded. 0 except on the day after a
         rebalance; ranges from 0 to 2 (a full switch sells 1 and buys 1).
         Computed on w_eff, so the cost of trading at close t-1 is
         charged on day t, the same day the new weights start earning.

      4. net[t] = gross[t] - (bps / 1e4) * TO[t]
         Linear cost: (cost per euro traded) x (share of wealth traded).
         /1e4 because bps -> % is /100 and % -> decimal is /100.

    RETURNS
      Series of daily net returns. Wealth: (1 + run(w, bps)).cumprod()
    """
    rets = returns.returns()
    w_eff = w.shift(1).reindex(rets.index).fillna(0)
    gross = (w_eff * rets).sum(axis=1)
    turnover = w_eff.diff().abs().sum(axis=1) 
    return gross - turnover * bps / 1e4 


#for bps in [0, 10, 20, 30]:
    #r = run(w, bps)
    #(1 + r).cumprod().plot(label=f"{bps} bps")
#plt.legend()
#plt.show()

def stats(r, rf=0.0):
    """
    Performance summary of a daily return series r (e.g. output of run()).
    rf = annual risk-free rate as a decimal (0.05 = 5%), assumed constant.

    CAGR   = V_T^(252/T) - 1, V_T = prod(1 + r_t)   constant yearly growth rate
    Vol    = std(r) * sqrt(252)                     annualised volatility
    Sharpe = (mean(r) - rf/252) / std(r) * sqrt(252) excess return per unit of risk
    MaxDD  = min_t (V_t / max_{s<=t} V_s - 1)       worst peak-to-trough loss (<= 0)

    sqrt(252): means scale with T, std with sqrt(T) (independent days).
    """
    ann = 252
    cagr = (1 + r).prod() ** (ann / len(r)) - 1
    vol = r.std() * ann**0.5
    sharpe = (r.mean() - rf/ann) / r.std() * ann**0.5
    cum = (1 + r).cumprod()
    mdd = (cum / cum.cummax() - 1).min()
    return dict(CAGR=cagr, Vol=vol, Sharpe=sharpe, MaxDD=mdd)


rets = returns.returns()

#print(pd.DataFrame({"mom_10bps": stats(run(w, 10)), "SPY": stats(rets["SPY"]), "AVG": stats(rets.mean(axis=1))}).round(3),)




# ---------------------------------------------------------------
# Strategy = rule with parameters  theta = (L, S, freq),  cost c fixed.
#   w_tau = f_theta(prices up to tau)   -> weights still update monthly
#
# Split time:  D = 2007..2016 (design),  T = 2017..today (test)
#   theta* = argmax_{theta in Theta} SR_D(theta)
#            chosen on D ONLY; Theta = every variant tried (log it).
#            Main result: standard 12-1 rule.
#   SR_T(theta*) computed ONCE with theta* frozen.
#
# Why: the best of many tries on D is optimistically biased
#   (E[SR_D(theta*)] >= true SR). T took no part in the choice,
#   so SR_T(theta*) is an honest estimate. Changing theta after
#   seeing T makes T part of the design and destroys the check.
#
# Weights are computed on the full history so the 12-month
# lookback is warmed up in Jan 2017. That's not look-ahead,
# because w_tau uses only prices <= tau.
# ---------------------------------------------------------------
#cut = "2016-12-31"
#r = run(w, 10)
#print(pd.DataFrame({"design": stats(r.loc[:cut]), "test": stats(r.loc[cut:])}).round(3))

rf_annual = 0.01

m  = (1 + run(w, 10).loc["2008":]).resample("ME").prod() - 1         #starts at 2008 because I need a year of past prices to compute the signal
ex = m - rf_annual / 12
rng = np.random.default_rng(0)                          # seed: reproducible
samples = rng.choice(ex.values, size=(5000, len(ex)))   # 5000 x N
sh = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * 12**0.5
print(np.percentile(sh, [5, 50, 95]).round(2))