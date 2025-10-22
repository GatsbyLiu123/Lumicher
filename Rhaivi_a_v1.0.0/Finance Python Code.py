# pip install yfinance pandas matplotlib python-dateutil

import sys
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


def ttm_eps_from_quarterlies(ticker_obj: yf.Ticker) -> pd.Series:
    """
    Build a TTM EPS time series from Yahoo's quarterly financials.
    We sum the last 4 quarters of Net Income and divide by shares outstanding.
    Shares outstanding is taken as the latest available (approximation).
    """
    qfin = ticker_obj.quarterly_financials  # rows = line items, cols = period end (Timestamp)
    if qfin is None or qfin.empty:
        raise ValueError("No quarterly financials available.")

    if "Net Income" not in qfin.index:
        # Some tickers label as 'Net Income Applicable To Common Shares'
        candidates = [i for i in qfin.index if "Net Income" in i]
        if candidates:
            ni_row = candidates[0]
        else:
            raise ValueError("Couldn't find Net Income in quarterly financials.")
    else:
        ni_row = "Net Income"

    net_income_q = qfin.loc[ni_row].sort_index()  # ascending by date
    if net_income_q.isna().all():
        raise ValueError("Quarterly Net Income is all NaN.")

    # Build TTM net income by rolling sum of last 4 quarters
    ni_ttm = net_income_q.rolling(window=4, min_periods=4).sum()

    # Shares outstanding (approximate as latest)
    info = ticker_obj.info or {}
    shares_out = info.get("sharesOutstanding")
    if not shares_out or shares_out <= 0:
        # Try fast_info
        try:
            shares_out = int(ticker_obj.fast_info.get("shares_outstanding"))
        except Exception:
            shares_out = None
    if not shares_out or shares_out <= 0:
        raise ValueError("Shares outstanding unavailable to compute EPS.")

    eps_ttm = ni_ttm / shares_out
    eps_ttm.name = "EPS_TTM"
    return eps_ttm


def pe_series(ticker: str, years: int = 5) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: ['Close', 'EPS_TTM', 'PE']
    indexed by Date, for the past `years` years.
    """
    tk = yf.Ticker(ticker)

    # Price history (use daily, include a small buffer before 5y for interpolation/forward-fill)
    end = datetime.utcnow().date()
    start = end - relativedelta(years=years, months=3)
    px = tk.history(start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(), auto_adjust=False)
    if px is None or px.empty:
        raise ValueError("No price history returned.")
    px = px[["Close"]].copy()

    # Build TTM EPS (quarterly points) and forward-fill to trading days
    eps_ttm_q = ttm_eps_from_quarterlies(tk)
    # Convert to a Series with Date index (normalize timestamps)
    eps_ttm_q.index = pd.to_datetime(eps_ttm_q.index).date
    eps_df = eps_ttm_q.to_frame()
    eps_df.index = pd.to_datetime(eps_df.index)

    # Reindex EPS onto trading days and forward-fill until next report
    df = px.join(eps_df, how="left")
    df["EPS_TTM"] = df["EPS_TTM"].ffill()

    # Compute P/E; drop where EPS <= 0 (meaningful P/E undefined)
    df["PE"] = df["Close"] / df["EPS_TTM"]
    df.loc[(df["EPS_TTM"] <= 0) | (df["EPS_TTM"].isna()), "PE"] = pd.NA

    # Limit strictly to last `years` years
    hard_start = end - relativedelta(years=years)
    df = df[df.index >= pd.to_datetime(hard_start)]

    return df


def plot_pe(df: pd.DataFrame, ticker: str, logscale: bool = False):
    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df["PE"].astype(float))
    plt.title(f"{ticker} P/E (TTM) – Last 5 Years")
    plt.xlabel("Date")
    plt.ylabel("P/E (Price / TTM EPS)")
    if logscale:
        plt.yscale("log")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Usage:
    #   python pe_chart.py AAPL        -> linear scale
    #   python pe_chart.py AAPL --log  -> log scale
    if len(sys.argv) < 2:
        print("Usage: python pe_chart.py <TICKER> [--log]")
        sys.exit(1)
    ticker = sys.argv[1].upper()
    use_log = ("--log" in sys.argv)

    df = pe_series(ticker, years=5)
    # Optional: print latest metrics
    latest = df.dropna(subset=["PE"]).iloc[-1]
    print(f"{ticker} latest close: {latest['Close']:.2f}, TTM EPS (approx): {latest['EPS_TTM']:.4f}, P/E: {latest['PE']:.2f}")

    plot_pe(df, ticker, logscale=use_log)
