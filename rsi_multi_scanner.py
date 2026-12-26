import json
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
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

# Critical extreme filters
OVERBOUGHT_RSI = 68.0
OVERSOLD_RSI = 32.0
MIN_RSI_GAP = 3.0
MAX_BARS_SINCE_P2 = 6    # Drops any signal older than 6 bars
REQUIRE_TURN_BACK = True

# BOS & OBV confirmation settings
REQUIRE_BOTH = False     # False = require BOS OR OBV | True = require BOTH BOS AND OBV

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


def compute_obv(df: pd.DataFrame) -> pd.Series:
    if "Volume" not in df.columns:
        return pd.Series(0.0, index=df.index)
    direction = df["Close"].diff().fillna(0).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (direction * df["Volume"].fillna(0)).cumsum()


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
    return df_1h.resample("2h").agg(cols).dropna()


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def check_bos_obv(
    df: pd.DataFrame, p1: int, p2: int, current_price: float, direction: str
) -> tuple[bool, bool, str]:
    bos_ok = False
    obv_ok = False

    if p2 - p1 > 1:
        between = df.iloc[p1 + 1 : p2]
        if direction == "bear":
            interim_low = float(between["Low"].min())
            bos_ok = current_price < interim_low
        else:
            interim_high = float(between["High"].max())
            bos_ok = current_price > interim_high

    obv1 = float(df.loc[p1, "OBV"])
    obv2 = float(df.loc[p2, "OBV"])
    if direction == "bear":
        obv_ok = obv2 < obv1
    else:
        obv_ok = obv2 > obv1

    tags = []
    if bos_ok:
        tags.append("BOS")
    if obv_ok:
        tags.append("OBV")
    label = "+".join(tags) if tags else "None"
    return bos_ok, obv_ok, label


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < RSI_PERIOD + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df["OBV"] = compute_obv(df)
    df = df.dropna(subset=["RSI"]).reset_index()
    time_col = df.columns[0]

    last_idx = len(df) - 1
    current_rsi = float(df.loc[last_idx, "RSI"])
    current_price = float(df.loc[last_idx, "Close"])

    signals = []

    # 1. CRITICAL BEARISH DIVERGENCE (SHORT SETUP)
    highs = find_pivots(df["High"], PIVOT_LEFT, PIVOT_RIGHT, mode="high")
    if len(highs) >= 2:
        p1, p2 = highs[-2], highs[-1]
        bars_since_p2 = last_idx - p2
        if p2 - p1 <= LOOKBACK_BARS and bars_since_p2 <= MAX_BARS_SINCE_P2:
            price1, price2 = float(df.loc[p1, "High"]), float(df.loc[p2, "High"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_higher_high = price2 > price1
            is_lower_rsi = (rsi1 - rsi2) >= MIN_RSI_GAP
            is_extreme = rsi1 >= OVERBOUGHT_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi < rsi2)

            if is_higher_high and is_lower_rsi and is_extreme and is_turning:
                bos_ok, obv_ok, conf_label = check_bos_obv(df, p1, p2, current_price, "bear")
                passed = (bos_ok and obv_ok) if REQUIRE_BOTH else (bos_ok or obv_ok)
                if passed:
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": "BEARISH (SHORT)",
                        "confirmations": conf_label,
                        "pivot_1_time": str(df.loc[p1, time_col])[:16],
                        "pivot_1_price": round(price1, 2),
                        "pivot_1_rsi": round(rsi1, 2),
                        "pivot_2_time": str(df.loc[p2, time_col])[:16],
                        "pivot_2_price": round(price2, 2),
                        "pivot_2_rsi": round(rsi2, 2),
                        "current_price": round(current_price, 2),
                        "current_rsi": round(current_rsi, 2),
                        "bars_since_p2": bars_since_p2,
                    })

    # 2. CRITICAL BULLISH DIVERGENCE (LONG SETUP)
    lows = find_pivots(df["Low"], PIVOT_LEFT, PIVOT_RIGHT, mode="low")
    if len(lows) >= 2:
        p1, p2 = lows[-2], lows[-1]
        bars_since_p2 = last_idx - p2
        if p2 - p1 <= LOOKBACK_BARS and bars_since_p2 <= MAX_BARS_SINCE_P2:
            price1, price2 = float(df.loc[p1, "Low"]), float(df.loc[p2, "Low"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_lower_low = price2 < price1
            is_higher_rsi = (rsi2 - rsi1) >= MIN_RSI_GAP
            is_extreme = rsi1 <= OVERSOLD_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi > rsi2)

            if is_lower_low and is_higher_rsi and is_extreme and is_turning:
                bos_ok, obv_ok, conf_label = check_bos_obv(df, p1, p2, current_price, "bull")
                passed = (bos_ok and obv_ok) if REQUIRE_BOTH else (bos_ok or obv_ok)
                if passed:
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": "BULLISH (LONG)",
                        "confirmations": conf_label,
                        "pivot_1_time": str(df.loc[p1, time_col])[:16],
                        "pivot_1_price": round(price1, 2),
                        "pivot_1_rsi": round(rsi1, 2),
                        "pivot_2_time": str(df.loc[p2, time_col])[:16],
                        "pivot_2_price": round(price2, 2),
                        "pivot_2_rsi": round(rsi2, 2),
                        "current_price": round(current_price, 2),
                        "current_rsi": round(current_rsi, 2),
                        "bars_since_p2": bars_since_p2,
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


def send_email(subject: str, body: str) -> None:
    user = os.environ.get("EMAIL_USER", "").strip()
    password = os.environ.get("EMAIL_PASS", "").strip()
    to_addr = os.environ.get("EMAIL_TO", "").strip()
    if not (user and password and to_addr):
        print("EMAIL DEBUG: Missing EMAIL_USER, EMAIL_PASS, or EMAIL_TO secret.")
        return

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(user, password)
            smtp.send_message(msg)
        print(f"EMAIL DEBUG: Sent OK to {to_addr}.")
    except Exception as e:
        print(f"EMAIL DEBUG: Failed to send -> {e}")


def main() -> None:
    os.makedirs("output", exist_ok=True)
    seen = load_seen()
    all_signals = []
    new_signals = []

    for ticker in TICKERS:
        df_1h = yf.download(ticker, period="60d", interval="1h", progress=False, auto_adjust=False)
        if not df_1h.empty:
            df_1h = normalize_df(df_1h)
            all_signals.extend(check_divergences(ticker, "1H", df_1h))
            df_2h = to_2h(df_1h)
            all_signals.extend(check_divergences(ticker, "2H", df_2h))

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

    cols = [
        "ticker", "timeframe", "signal", "confirmations", "pivot_1_time", "pivot_1_price",
        "pivot_1_rsi", "pivot_2_time", "pivot_2_price", "pivot_2_rsi",
        "current_price", "current_rsi", "bars_since_p2", "scanned_at", "is_new",
    ]
    if all_signals:
        df_out = pd.DataFrame(all_signals)[cols]
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(all_signals)} CONFIRMED (BOS/OBV) divergence(s) ({len(new_signals)} new):\n")
        print(
            df_out[
                ["ticker", "timeframe", "signal", "confirmations", "pivot_1_rsi", "pivot_2_rsi", "current_rsi", "current_price", "bars_since_p2", "is_new"]
            ].to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print("No critical RSI divergences with BOS/OBV confirmation detected.")

    if new_signals:
        lines = [f"CRITICAL RSI Divergence Setups ({now_utc})\n"]
        for s in new_signals:
            lines.append(
                f"- {s['ticker']} ({s['timeframe']}) {s['signal']} [{s['confirmations']}]: "
                f"RSI {s['pivot_1_rsi']} -> {s['pivot_2_rsi']} -> Now {s['current_rsi']} | "
                f"Price ${s['pivot_2_price']} -> Now ${s['current_price']} ({s['bars_since_p2']} bars ago)"
            )
        send_email(
            subject=f"RSI Alert: {len(new_signals)} Confirmed Setup(s)",
            body="\n".join(lines),
        )
        save_seen(seen)
    else:
        print("EMAIL DEBUG: 0 new signals this run — no email sent.")


if __name__ == "__main__":
    main()
