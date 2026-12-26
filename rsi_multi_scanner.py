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

    # Bullish divergence: Lower Low in price, Higher Low in RSI
    lows = find_pivots(df["Low"], PIVOT_LEFT, PIVOT_RIGHT, mode="low")
    if len(lows) >= 2:
        p1, p2 = lows[-2], lows[-1]
        if p2 - p1 <= LOOKBACK_BARS:
            price1, price2 = float(df.loc[p1, "Low"]), float(df.loc[p2, "Low"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
            if price2 < price1 and rsi2 > rsi1:
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BULLISH",
                    "pivot_1_time": str(df.loc[p1, time_col])[:16],
                    "pivot_1_price": round(price1, 2),
                    "pivot_1_rsi": round(rsi1, 2),
                    "pivot_2_time": str(df.loc[p2, time_col])[:16],
                    "pivot_2_price": round(price2, 2),
                    "pivot_2_rsi": round(rsi2, 2),
                })

    return signals


def load_seen() -> set:
    if os.path.exists(SEEN_FILE):
        with open(SEEN_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_seen(seen: set) -> None:
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(seen), f, indent=2)


def send_discord(message: str) -> None:
    url = os.environ.get("WEBHOOK_URL", "").strip()
    if not url:
        return
    # Discord caps messages at 2000 chars
    chunks = [message[i : i + 1900] for i in range(0, len(message), 1900)]
    for chunk in chunks:
        payload = json.dumps({"content": chunk}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=15):
            pass


def main() -> None:
    os.makedirs("output", exist_ok=True)
    seen = load_seen()
    all_signals = []
    new_signals = []

    for ticker in TICKERS:
        # 1H & 2H data
        df_1h = yf.download(ticker, period="60d", interval="1h", progress=False, auto_adjust=False)
        if not df_1h.empty:
            df_1h = normalize_df(df_1h)
            all_signals.extend(check_divergences(ticker, "1H", df_1h))
            df_2h = to_2h(df_1h)
            all_signals.extend(check_divergences(ticker, "2H", df_2h))

        # 1D data
        df_1d = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=False)
        if not df_1d.empty:
            df_1d = normalize_df(df_1d)
            all_signals.extend(check_divergences(ticker, "1D", df_1d))

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for s in all_signals:
        s["scanned_at"] = now_utc
        sig_id = f"{s['ticker']}_{s['timeframe']}_{s['signal']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
        s["is_new"] = sig_id not in seen
        if s["is_new"]:
            new_signals.append(s)
            seen.add(sig_id)

    # Always write CSV so an artifact is available every run
    if all_signals:
        df_out = pd.DataFrame(all_signals)
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(all_signals)} active divergence(s) ({len(new_signals)} new):\n")
        print(df_out[["ticker", "timeframe", "signal", "pivot_2_time", "pivot_2_price", "pivot_2_rsi", "is_new"]].to_string(index=False))
    else:
        pd.DataFrame(columns=["ticker", "timeframe", "signal", "pivot_1_time", "pivot_1_price", "pivot_1_rsi", "pivot_2_time", "pivot_2_price", "pivot_2_rsi", "scanned_at", "is_new"]).to_csv(OUTPUT_CSV, index=False)
        print("No active RSI divergences detected.")

    if new_signals:
        lines = [f"**New RSI Divergences ({now_utc})**"]
        for s in new_signals:
            tag = "BULLISH" if s["signal"] == "BULLISH" else "BEARISH"
            lines.append(
                f"- **{s['ticker']} ({s['timeframe']}) {tag}**: "
                f"${s['pivot_1_price']} (RSI {s['pivot_1_rsi']}) → ${s['pivot_2_price']} (RSI {s['pivot_2_rsi']}) [{s['pivot_2_time']}]"
            )
        send_discord("\n".join(lines))
        save_seen(seen)


if __name__ == "__main__":
    main()
