import json
import os
import urllib.request
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf

# yfinance uses "BTC-USD" for Bitcoin
TICKERS = [
    "QQQ", "IWM", "SPY", "AAPL", "MSFT", "XLE", "XLF", "TLT", "DIA",
    "UNH", "BTC-USD", "NVDA", "INTC", "PFE", "TGT", "REMX", "GLD", "SLV",
]

RSI_PERIOD = 14
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
LOOKBACK_BARS = 60

OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def find_pivots(values: pd.Series, left: int, right: int, mode: str) -> list[int]:
    arr = values.to_numpy()
    pivots = []
    for i in range(left, len(arr) - right):
        window = arr[i - left : i + right + 1]
        if mode == "high" and arr[i] == window.max() and (window == arr[i]).sum() == 1:
            pivots.append(i)
        elif mode == "low" and arr[i] == window.min() and (window == arr[i]).sum() == 1:
            pivots.append(i)
    return pivots


def to_2h(df_1h: pd.DataFrame) -> pd.DataFrame:
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    cols = {k: v for k, v in agg.items() if k in df_1h.columns}
    df_2h = df_1h.resample("2h").agg(cols).dropna()
    return df_2h


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < RSI_PERIOD + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df = df.dropna(subset=["RSI"]).reset_index()
    time_col = df.columns[0]

    signals = []

    # Bearish divergence: Higher High in price, Lower High in RSI
    highs = find_pivots(df["High"], PIVOT_LEFT, PIVOT_RIGHT, mode="high")
    if len(highs) >= 2:
        p1, p2 = highs[-2], highs[-1]
        if p2 - p1 <= LOOKBACK_BARS:
            price1, price2 = float(df.loc[p1, "High"]), float(df.loc[p2, "High"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
            if price2 > price1 and rsi2 < rsi1:
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BEARISH",
                    "pivot_1_time": str(df.loc[p1, time_col])[:16],
                    "pivot_1_price": round(price1, 2),
                    "pivot_1_rsi": round(rsi1, 2),
                    "pivot_2_time": str(df.loc[p2, time_col])[:16],
                    "pivot_2_price": round(price2, 2),
                    "pivot_2_rsi": round(rsi2, 2),
                })

    # Bullish divergence: Lower Low in price
