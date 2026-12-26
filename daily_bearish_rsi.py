import os
import json
import urllib.request
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf

TICKERS = ["QQQ", "IWM", "DIA", "SPY", "MSFT", "MU"]
RSI_PERIOD = 14
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
LOOKBACK_BARS = 60  # max bars between the two swing highs
OUTPUT_CSV = "output/daily_bearish_rsi.csv"
SEEN_FILE = "seen_daily_bearish.json"


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def find_swing_highs(highs: pd.Series, left: int, right: int) -> list[int]:
    pivots = []
    values = highs.values
    for i in range(left, len(values) - right):
        window = values[i - left : i + right + 1]
        if values[i] == max(window) and list(window).count(values[i]) == 1:
            pivots.append(i)
    return pivots


def load_seen() -> set:
    if os.path.exists(SEEN_FILE):
        with open(SEEN_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_seen(seen: set) -> None:
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(seen), f, indent=2)


def send_webhook(message: str) -> None:
    url = os.environ.get("WEBHOOK_URL", "").strip()
    if not url:
        return
    payload = json.dumps({"content": message}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=15):
        pass


def scan_ticker(ticker: str) -> dict | None:
    df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df = df.dropna().reset_index()

    pivots = find_swing_highs(df["High"], PIVOT_LEFT, PIVOT_RIGHT)
    if len(pivots) < 2:
        return None

    # Compare the two most recent confirmed swing highs
    p1, p2 = pivots[-2], pivots[-1]
    if p2 - p1 > LOOKBACK_BARS:
        return None

    price1, price2 = float(df.loc[p1, "High"]), float(df.loc[p2, "High"])
    rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

    # Bearish divergence: Higher High in price, Lower High in RSI
    if price2 > price1 and rsi2 < rsi1:
        date1 = str(df.loc[p1, "Date"])[:10]
        date2 = str(df.loc[p2, "Date"])[:10]
        return {
            "ticker": ticker,
            "signal": "Daily Bearish RSI Divergence",
            "pivot_1_date": date1,
            "pivot_1_high": round(price1, 2),
            "pivot_1_rsi": round(rsi1, 2),
            "pivot_2_date": date2,
            "pivot_2_high": round(price2, 2),
            "pivot_2_rsi": round(rsi2, 2),
            "detected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        }
    return None


def main() -> None:
    os.makedirs("output", exist_ok=True)
    seen = load_seen()
    alerts = []

    for ticker in TICKERS:
        result = scan_ticker(ticker)
        if not result:
            continue
        signal_id = f"{result['ticker']}_{result['pivot_1_date']}_{result['pivot_2_date']}"
        if signal_id not in seen:
            alerts.append(result)
            seen.add(signal_id)

    if alerts:
        pd.DataFrame(alerts).to_csv(OUTPUT_CSV, index=False)
        lines = ["**Daily Bearish RSI Divergence Alert**"]
        for a in alerts:
            lines.append(
                f"- **{a['ticker']}**: High ${a['pivot_1_high']} ({a['pivot_1_date']}, RSI {a['pivot_1_rsi']}) "
                f"→ ${a['pivot_2_high']} ({a['pivot_2_date']}, RSI {a['pivot_2_rsi']})"
            )
        msg = "\n".join(lines)
        print(msg)
        send_webhook(msg)
        save_seen(seen)
    else:
        print("No new daily bearish RSI divergences detected.")


if __name__ == "__main__":
    main()
