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

# Confirmation indicator settings
EMA_FAST = 9
VOL_MA_PERIOD = 20
VOL_MULTIPLIER = 1.1     # Require volume >= 1.1x 20-bar average
MIN_CONFIRMATIONS = 2    # Set to 3 to require ALL three indicators to align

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


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df["EMA9"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = macd_line - signal_line

    if "Volume" in df.columns:
        df["VOL_MA"] = df["Volume"].rolling(VOL_MA_PERIOD).mean()
    else:
        df["VOL_MA"] = pd.NA
    return df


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


def check_confirmations(df: pd.DataFrame, direction: str) -> tuple[int, str]:
    last = df.iloc[-1]
    prev = df.iloc[-2]
    checks = []
    score = 0

    # 1. 9 EMA reclaim / loss
    if direction == "bull":
        ok = float(last["Close"]) > float(last["EMA9"])
    else:
        ok = float(last["Close"]) < float(last["EMA9"])
    if ok:
        score += 1
        checks.append("EMA9")

    # 2. MACD histogram turning in trade direction
    if direction == "bull":
        ok = float(last["MACD_HIST"]) > float(prev["MACD_HIST"])
    else:
        ok = float(last["MACD_HIST"]) < float(prev["MACD_HIST"])
    if ok:
        score += 1
        checks.append("MACD")

    # 3. Volume expansion above 20-bar average
    vol = last.get("Volume", pd.NA)
    vol_ma = last.get("VOL_MA", pd.NA)
    if pd.notna(vol) and pd.notna(vol_ma) and float(vol_ma) > 0:
        if float(vol) >= float(vol_ma) * VOL_MULTIPLIER:
            score += 1
            checks.append("VOL")

    return score, "+".join(checks) if checks else "None"


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < max(RSI_PERIOD, VOL_MA_PERIOD, 26) + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df = add_indicators(df)
    df = df.dropna(subset=["RSI", "EMA9", "MACD_HIST"]).reset_index()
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
                conf_score, conf_detail = check_confirmations(df, "bear")
                if conf_score >= MIN_CONFIRMATIONS:
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": "BEARISH (SHORT)",
                        "confirmations": f"{conf_score}/3 ({conf_detail})",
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
                conf_score, conf_detail = check_confirmations(df, "bull")
                if conf_score >= MIN_CONFIRMATIONS:
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": "BULLISH (LONG)",
                        "confirmations": f"{conf_score}/3 ({conf_detail})",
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
        print(f"Found {len(all_signals)} CONFIRMED CRITICAL divergence(s) ({len(new_signals)} new):\n")
        print(
            df_out[
                ["ticker", "timeframe", "signal", "confirmations", "pivot_1_rsi", "pivot_2_rsi", "current_rsi", "current_price", "bars_since_p2", "is_new"]
            ].to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print("No confirmed critical RSI divergences detected.")

    if new_signals:
        lines = [f"CONFIRMED CRITICAL RSI Divergence Setups ({now_utc})\n"]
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
