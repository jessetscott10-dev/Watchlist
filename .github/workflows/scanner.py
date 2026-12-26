import json
import os
from dataclasses import dataclass
from urllib import request

import numpy as np
import pandas as pd
import yfinance as yf

WATCHLIST_PATH = "watchlist.txt"
STATE_PATH = "state/seen_signals.json"
OUT_CSV = "output/rsi_divergences.csv"
DEFAULT_TICKERS = ["QQQ", "IWM", "DIA", "SPY", "MSFT", "MU"]


@dataclass
class Signal:
    ticker: str
    timeframe: str
    kind: str  # BULLISH_DIV | BEARISH_DIV
    bar_time: str
    price: float
    rsi: float

    @property
    def key(self) -> str:
        return f"{self.ticker}|{self.timeframe}|{self.kind}|{self.bar_time}"


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def to_2h(df_1h: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, day_df in df_1h.groupby(df_1h.index.date):
        day_df = day_df.sort_index()
        if day_df.empty:
            continue
        grp = np.arange(len(day_df)) // 2
        agg = day_df.groupby(grp).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )
        starts = [day_df.index[grp == k][0] for k in agg.index]
        agg.index = pd.DatetimeIndex(starts, tz=df_1h.index.tz)
        frames.append(agg)

    if not frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    return pd.concat(frames).sort_index()


def find_pivots(series: np.ndarray, left: int = 3, right: int = 3):
    highs, lows = [], []
    n = len(series)
    for i in range(left, n - right):
        window = series[i - left : i + right + 1]
        val = series[i]
        if val == np.max(window) and np.sum(window == val) == 1:
            highs.append(i)
        if val == np.min(window) and np.sum(window == val) == 1:
            lows.append(i)
    return highs, lows


def detect_divergences(ticker: str, tf_label: str, df: pd.DataFrame, lookback_bars: int = 60) -> list[Signal]:
    if len(df) < 40:
        return []

    df = df.copy()
    df["rsi"] = wilder_rsi(df["Close"], 14)
    df = df.dropna(subset=["rsi"]).iloc[-lookback_bars:]
    if len(df) < 15:
        return []

    lows = df["Low"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    rsi = df["rsi"].to_numpy(dtype=float)
    idx = df.index

    price_highs, _ = find_pivots(highs, left=3, right=3)
    _, price_lows = find_pivots(lows, left=3, right=3)

    signals: list[Signal] = []

    if len(price_lows) >= 2:
        i1, i2 = price_lows[-2], price_lows[-1]
        if (i2 - i1) >= 4 and lows[i2] < lows[i1] and rsi[i2] > rsi[i1]:
            signals.append(
                Signal(
                    ticker=ticker,
                    timeframe=tf_label,
                    kind="BULLISH_DIV",
                    bar_time=idx[i2].strftime("%Y-%m-%d %H:%M %Z"),
                    price=round(float(lows[i2]), 2),
                    rsi=round(float(rsi[i2]), 1),
                )
            )

    if len(price_highs) >= 2:
        i1, i2 = price_highs[-2], price_highs[-1]
        if (i2 - i1) >= 4 and highs[i2] > highs[i1] and rsi[i2] < rsi[i1]:
            signals.append(
                Signal(
                    ticker=ticker,
                    timeframe=tf_label,
                    kind="BEARISH_DIV",
                    bar_time=idx[i2].strftime("%Y-%m-%d %H:%M %Z"),
                    price=round(float(highs[i2]), 2),
                    rsi=round(float(rsi[i2]), 1),
                )
            )

    return signals


def fetch_1h(ticker: str) -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period="2mo", interval="1h", auto_adjust=True)
    except Exception as exc:
        print(f"[WARN] {ticker}: fetch failed ({exc})")
        return pd.DataFrame()

    if df is None or df.empty:
        print(f"[WARN] {ticker}: empty 1H dataframe")
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(df.columns):
        print(f"[WARN] {ticker}: missing columns {required - set(df.columns)}")
        return pd.DataFrame()

    if "Volume" not in df.columns:
        df["Volume"] = 0

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert("America/New_York")
    df = df.between_time("09:30", "15:59").dropna(subset=["Close"]).sort_index()
    print(f"[OK] {ticker}: {len(df)} 1H bars")
    return df


def load_watchlist() -> list[str]:
    if not os.path.exists(WATCHLIST_PATH):
        return DEFAULT_TICKERS
    with open(WATCHLIST_PATH, encoding="utf-8") as f:
        tickers = [line.strip().upper() for line in f if line.strip() and not line.startswith("#")]
    return tickers or DEFAULT_TICKERS


def load_seen() -> set[str]:
    if not os.path.exists(STATE_PATH):
        return set()
    with open(STATE_PATH, encoding="utf-8") as f:
        return set(json.load(f))


def save_seen(seen: set[str]) -> None:
    parent = os.path.dirname(STATE_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(seen), f, indent=2)


def post_webhook(new_signals: list[Signal]) -> None:
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if not webhook_url or not new_signals:
        return

    lines = ["**New 1H/2H RSI Divergences**"]
    for s in new_signals:
        tag = "BULL" if s.kind == "BULLISH_DIV" else "BEAR"
        lines.append(f"{tag} | **{s.ticker}** ({s.timeframe}) | Price: {s.price} | RSI: {s.rsi} | `{s.bar_time}`")
    content = "\n".join(lines)

    payload = {"content": content, "text": content}
    req = request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "rsi-div-scanner/1.0"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=15):
            pass
    except Exception as exc:
        print(f"[WARN] webhook post failed: {exc}")


def main():
    tickers = load_watchlist()
    seen = load_seen()
    all_signals: list[Signal] = []

    for t in tickers:
        df_1h = fetch_1h(t)
        if df_1h.empty:
            continue
        all_signals.extend(detect_divergences(t, "1H", df_1h))
        df_2h = to_2h(df_1h)
        all_signals.extend(detect_divergences(t, "2H", df_2h))

    new_signals = [s for s in all_signals if s.key not in seen]
    for s in new_signals:
        seen.add(s.key)

    out_dir = os.path.dirname(OUT_CSV)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cols = ["ticker", "timeframe", "kind", "bar_time", "price", "rsi"]
    out = pd.DataFrame([s.__dict__ for s in all_signals], columns=cols)
    out.to_csv(OUT_CSV, index=False)

    save_seen(seen)
    post_webhook(new_signals)

    if new_signals:
        print("=== NEW SIGNALS ===")
        print(pd.DataFrame([s.__dict__ for s in new_signals], columns=cols).to_string(index=False))
    else:
        print("No new 1H/2H RSI divergences found.")


if __name__ == "__main__":
    main()
