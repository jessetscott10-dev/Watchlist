import json
import os
import smtplib
from collections import defaultdict
from datetime import datetime, timezone
from email.message import EmailMessage
import pandas as pd
import yfinance as yf

TICKERS = [
    "QQQ", "IWM", "SPY", "AAPL", "MSFT", "XLE", "XLF", "TLT", "DIA",
    "UNH", "BTC-USD", "NVDA", "INTC", "PFE", "TGT", "REMX", "GLD", "SLV",
    "NOW", "USO", "AMD", "SNDK", "MU",
    "META", "NFLX", "JPM", "GOOGL", "AMZN", "NKE", "ORCL", "PLTR",
    "SPCX", "RKLB", "TTD", "MRK", "CAG", "KHC",
    "CLX", "PEP", "NOG", "FDX", "BA", "IIPR", "C", "HD",
    "CRM", "SNOW", "ACN", "IBM", "CELH", "LMT", "ADBE", "NVO",
    "MCD", "RBLX", "WMT", "POOL", "DE", "LULU", "DEO", "BABA",
]

RSI_PERIOD = 14
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
LOOKBACK_BARS = 60

# Balanced extreme RSI levels
OVERBOUGHT_RSI = 67.0    # Bearish: Pivot 1 must be at or above 67
OVERSOLD_RSI = 32.0      # Bullish: Pivot 1 must be at or below 32
MIN_RSI_GAP = 3.0        # Minimum RSI difference between Pivot 1 and Pivot 2
REQUIRE_TURN_BACK = True # Current RSI must be turning away from Pivot 2

# Moving average confirmation periods
MA_FAST = 5
MA_SLOW = 9

# Historical backtest look-ahead window (bars after a past Pivot 2)
FORWARD_BARS = 10

# Max age filter: 2 calendar days for intraday setups (change to 10.0 if desired)
MAX_DAYS_AFTER_P2 = 2.0

# Separate output & deduplication files so this won't collide with your swing report
OUTPUT_CSV = "output/rsi_divergences_intraday.csv"
SEEN_FILE = "seen_intraday_rsi.json"
TF_ORDER = {"15M": 0, "30M": 1, "45M": 2}


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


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


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    cols = {k: v for k, v in agg.items() if k in df.columns}
    return df.resample(rule).agg(cols).dropna()


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def ma_confirmation_label(price: float, ma5: float, ma9: float, direction: str) -> str:
    if direction == "bear":
        b5 = price < ma5
        b9 = price < ma9
        if b5 and b9:
            return f"BELOW {MA_FAST} & {MA_SLOW} (YES)"
        if b5:
            return f"BELOW {MA_FAST} only"
        if b9:
            return f"BELOW {MA_SLOW} only"
        return f"NO (above {MA_FAST} & {MA_SLOW})"
    else:
        a5 = price > ma5
        a9 = price > ma9
        if a5 and a9:
            return f"ABOVE {MA_FAST} & {MA_SLOW} (YES)"
        if a5:
            return f"ABOVE {MA_FAST} only"
        if a9:
            return f"ABOVE {MA_SLOW} only"
        return f"NO (below {MA_FAST} & {MA_SLOW})"


def bos_confirmation_label(df: pd.DataFrame, p1: int, p2: int, current_price: float, direction: str) -> str:
    """Checks if price has broken the minor swing point between Pivot 1 and Pivot 2."""
    if p2 - p1 < 2:
        return "N/A"
    between = df.iloc[p1 + 1 : p2]
    if direction == "bear":
        mid_low = float(between["Low"].min())
        if current_price < mid_low:
            return f"CONFIRMED (< ${mid_low:.2f})"
        return f"PENDING (Watch < ${mid_low:.2f})"
    else:
        mid_high = float(between["High"].max())
        if current_price > mid_high:
            return f"CONFIRMED (> ${mid_high:.2f})"
        return f"PENDING (Watch > ${mid_high:.2f})"


def vol_confirmation_label(df: pd.DataFrame, p1: int, p2: int, last_idx: int) -> str:
    """Checks for volume exhaustion at Pivot 2 and RVOL surge on the current bar."""
    if "Volume" not in df.columns or df["Volume"].isna().all():
        return "N/A"
    v1 = float(df.loc[p1, "Volume"])
    v2 = float(df.loc[p2, "Volume"])
    vol_ma20 = float(df.loc[max(0, last_idx - 19) : last_idx, "Volume"].mean())
    curr_vol = float(df.loc[last_idx, "Volume"])
    rvol = (curr_vol / vol_ma20) if vol_ma20 > 0 else 0.0

    exhausted = v2 < v1
    surge = rvol >= 1.2
    if exhausted and surge:
        return f"EXHAUST+SURGE (RVOL {rvol:.1f}x)"
    if exhausted:
        return f"EXHAUSTED (RVOL {rvol:.1f}x)"
    if surge:
        return f"SURGE (RVOL {rvol:.1f}x)"
    return f"NEUTRAL (RVOL {rvol:.1f}x)"


def candle_confirmation_label(df: pd.DataFrame, p2: int, last_idx: int, direction: str) -> str:
    """Checks for an engulfing, hammer (bull), or shooting star (bear) at or right after Pivot 2."""
    start = max(1, p2)
    end = min(last_idx, p2 + 2)
    for i in range(start, end + 1):
        o = float(df.loc[i, "Open"])
        h = float(df.loc[i, "High"])
        l = float(df.loc[i, "Low"])
        c = float(df.loc[i, "Close"])
        po = float(df.loc[i - 1, "Open"])
        pc = float(df.loc[i - 1, "Close"])
        body = abs(c - o)
        if body == 0:
            continue

        if direction == "bear":
            upper_wick = h - max(o, c)
            lower_wick = min(o, c) - l
            is_engulf = (c < o) and (pc > po) and (o >= pc) and (c <= po)
            is_star = (upper_wick >= 2 * body) and (lower_wick <= body * 0.6)
            if is_engulf:
                return "BEAR ENGULFING"
            if is_star:
                return "SHOOTING STAR"
        else:
            upper_wick = h - max(o, c)
            lower_wick = min(o, c) - l
            is_engulf = (c > o) and (pc < po) and (o <= pc) and (c >= po)
            is_hammer = (lower_wick >= 2 * body) and (upper_wick <= body * 0.6)
            if is_engulf:
                return "BULL ENGULFING"
            if is_hammer:
                return "HAMMER"
    return "NONE"


def calc_stop_and_rr(p2_price: float, current_price: float, target_price: float | None, atr: float, direction: str) -> tuple[str, str]:
    """Calculates Pivot 2 +/- 0.5*ATR(14) stop price and risk/reward ratio to target."""
    if direction == "bear":
        stop = p2_price + (0.5 * atr)
        risk = stop - current_price
        reward = (current_price - target_price) if target_price is not None else 0.0
    else:
        stop = p2_price - (0.5 * atr)
        risk = current_price - stop
        reward = (target_price - current_price) if target_price is not None else 0.0

    stop_str = f"${stop:.2f}"
    if target_price is None or risk <= 0 or reward <= 0:
        return stop_str, "N/A"
    return stop_str, f"{reward / risk:.2f}:1"


def calc_historical_stats(df: pd.DataFrame, direction: str, current_p2_close: float) -> tuple[str, float | None]:
    """Returns (formatted win % + target string, numeric target_price or None)."""
    price_col = "High" if direction == "bear" else "Low"
    mode = "high" if direction == "bear" else "low"
    pivots = find_pivots(df[price_col], PIVOT_LEFT, PIVOT_RIGHT, mode=mode)

    wins = 0
    total = 0
    win_moves = []
    max_p2_idx = len(df) - 1 - FORWARD_BARS

    for idx in range(1, len(pivots)):
        p1, p2 = pivots[idx - 1], pivots[idx]
        if p2 > max_p2_idx:
            break
        if p2 - p1 > LOOKBACK_BARS:
            continue

        price1, price2 = float(df.loc[p1, price_col]), float(df.loc[p2, price_col])
        rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

        if direction == "bear":
            valid = (price2 > price1) and ((rsi1 - rsi2) >= MIN_RSI_GAP) and (rsi1 >= OVERBOUGHT_RSI)
        else:
            valid = (price2 < price1) and ((rsi2 - rsi1) >= MIN_RSI_GAP) and (rsi1 <= OVERSOLD_RSI)

        if valid:
            entry_close = float(df.loc[p2, "Close"])
            if entry_close == 0:
                continue
            future_closes = df.loc[p2 + 1 : p2 + FORWARD_BARS, "Close"]
            total += 1
            if direction == "bear":
                best_close = float(future_closes.min())
                if best_close < entry_close:
                    wins += 1
                    win_moves.append((entry_close - best_close) / entry_close)
            else:
                best_close = float(future_closes.max())
                if best_close > entry_close:
                    wins += 1
                    win_moves.append((best_close - entry_close) / entry_close)

    if total == 0:
        return "N/A (0/0)", None

    pct = (wins / total) * 100.0
    if not win_moves:
        return f"{pct:.0f}% ({wins}/{total}) | Tgt: N/A", None

    avg_move = sum(win_moves) / len(win_moves)
    if direction == "bear":
        target_price = current_p2_close * (1 - avg_move)
        move_str = f"-{avg_move * 100:.2f}%"
    else:
        target_price = current_p2_close * (1 + avg_move)
        move_str = f"+{avg_move * 100:.2f}%"

    return f"{pct:.0f}% ({wins}/{total}) | Tgt: ${target_price:.2f} ({move_str})", target_price


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < max(RSI_PERIOD, MA_SLOW) + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df["MA5"] = df["Close"].rolling(MA_FAST).mean()
    df["MA9"] = df["Close"].rolling(MA_SLOW).mean()
    df["ATR"] = calc_atr(df, 14)
    df = df.dropna(subset=["RSI", "MA5", "MA9", "ATR"]).reset_index()
    time_col = df.columns[0]

    last_idx = len(df) - 1
    current_time = pd.Timestamp(df.loc[last_idx, time_col])
    current_rsi = float(df.loc[last_idx, "RSI"])
    current_price = float(df.loc[last_idx, "Close"])
    current_ma5 = float(df.loc[last_idx, "MA5"])
    current_ma9 = float(df.loc[last_idx, "MA9"])
    current_atr = float(df.loc[last_idx, "ATR"])

    signals = []

    # 1. BEARISH DIVERGENCE (SHORT SETUP) — checks last 2 consecutive pivot pairs
    highs = find_pivots(df["High"], PIVOT_LEFT, PIVOT_RIGHT, mode="high")
    for idx in range(len(highs) - 1, max(0, len(highs) - 3), -1):
        p1, p2 = highs[idx - 1], highs[idx]
        p2_time = pd.Timestamp(df.loc[p2, time_col])
        days_ago = (current_time - p2_time).total_seconds() / 86400.0

        if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= MAX_DAYS_AFTER_P2):
            price1, price2 = float(df.loc[p1, "High"]), float(df.loc[p2, "High"])
            p2_close = float(df.loc[p2, "Close"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_higher_high = price2 > price1
            is_lower_rsi = (rsi1 - rsi2) >= MIN_RSI_GAP
            is_extreme = rsi1 >= OVERBOUGHT_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi < rsi2)

            if is_higher_high and is_lower_rsi and is_extreme and is_turning:
                hist_stats, target_price = calc_historical_stats(df, "bear", p2_close)
                # Skip if price has already tagged the expected downward target after Pivot 2
                if target_price is not None and p2 < last_idx:
                    if float(df.loc[p2 + 1 :, "Low"].min()) <= target_price:
                        continue

                stop_price, rr_ratio = calc_stop_and_rr(price2, current_price, target_price, current_atr, "bear")
                pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BEARISH (SHORT)",
                    "hist_win_rate": hist_stats,
                    "bos_confirm": bos_confirmation_label(df, p1, p2, current_price, "bear"),
                    "vol_confirm": vol_confirmation_label(df, p1, p2, last_idx),
                    "candle_confirm": candle_confirmation_label(df, p2, last_idx, "bear"),
                    "stop_price": stop_price,
                    "rr_ratio": rr_ratio,
                    "ma_confirm": ma_confirmation_label(current_price, current_ma5, current_ma9, "bear"),
                    "pct_from_p2": f"{pct_from_p2:+.2f}%",
                    "pivot_1_time": str(df.loc[p1, time_col])[:16],
                    "pivot_1_price": round(price1, 2),
                    "pivot_1_rsi": round(rsi1, 2),
                    "pivot_2_time": str(df.loc[p2, time_col])[:16],
                    "pivot_2_price": round(price2, 2),
                    "pivot_2_rsi": round(rsi2, 2),
                    "current_price": round(current_price, 2),
                    "current_rsi": round(current_rsi, 2),
                    "ma5": round(current_ma5, 2),
                    "ma9": round(current_ma9, 2),
                    "days_ago": round(days_ago, 2),
                })
                break

    # 2. BULLISH DIVERGENCE (LONG SETUP) — checks last 2 consecutive pivot pairs
    lows = find_pivots(df["Low"], PIVOT_LEFT, PIVOT_RIGHT, mode="low")
    for idx in range(len(lows) - 1, max(0, len(lows) - 3), -1):
        p1, p2 = lows[idx - 1], lows[idx]
        p2_time = pd.Timestamp(df.loc[p2, time_col])
        days_ago = (current_time - p2_time).total_seconds() / 86400.0

        if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= MAX_DAYS_AFTER_P2):
            price1, price2 = float(df.loc[p1, "Low"]), float(df.loc[p2, "Low"])
            p2_close = float(df.loc[p2, "Close"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_lower_low = price2 < price1
            is_higher_rsi = (rsi2 - rsi1) >= MIN_RSI_GAP
            is_extreme = rsi1 <= OVERSOLD_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi > rsi2)

            if is_lower_low and is_higher_rsi and is_extreme and is_turning:
                hist_stats, target_price = calc_historical_stats(df, "bull", p2_close)
                # Skip if price has already tagged the expected upward target after Pivot 2
                if target_price is not None and p2 < last_idx:
                    if float(df.loc[p2 + 1 :, "High"].max()) >= target_price:
                        continue

                stop_price, rr_ratio = calc_stop_and_rr(price2, current_price, target_price, current_atr, "bull")
                pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BULLISH (LONG)",
                    "hist_win_rate": hist_stats,
                    "bos_confirm": bos_confirmation_label(df, p1, p2, current_price, "bull"),
                    "vol_confirm": vol_confirmation_label(df, p1, p2, last_idx),
                    "candle_confirm": candle_confirmation_label(df, p2, last_idx, "bull"),
                    "stop_price": stop_price,
                    "rr_ratio": rr_ratio,
                    "ma_confirm": ma_confirmation_label(current_price, current_ma5, current_ma9, "bull"),
                    "pct_from_p2": f"{pct_from_p2:+.2f}%",
                    "pivot_1_time": str(df.loc[p1, time_col])[:16],
                    "pivot_1_price": round(price1, 2),
                    "pivot_1_rsi": round(rsi1, 2),
                    "pivot_2_time": str(df.loc[p2, time_col])[:16],
                    "pivot_2_price": round(price2, 2),
                    "pivot_2_rsi": round(rsi2, 2),
                    "current_price": round(current_price, 2),
                    "current_rsi": round(current_rsi, 2),
                    "ma5": round(current_ma5, 2),
                    "ma9": round(current_ma9, 2),
                    "days_ago": round(days_ago, 2),
                })
                break

    return signals


def add_mtf_confluence(signals: list[dict]) -> None:
    grouped = defaultdict(set)
    for s in signals:
        grouped[(s["ticker"], s["signal"])].add(s["timeframe"])

    for s in signals:
        tfs = sorted(grouped[(s["ticker"], s["signal"])], key=lambda x: TF_ORDER.get(x, 99))
        s["confluence_count"] = len(tfs)
        if len(tfs) > 1:
            s["mtf_confluence"] = f"{len(tfs)}TF ({'+'.join(tfs)})"
        else:
            s["mtf_confluence"] = "1TF"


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
        try:
            df_15m = yf.download(ticker, period="30d", interval="15m", progress=False, auto_adjust=False)
            if not df_15m.empty:
                df_15m = normalize_df(df_15m)
                all_signals.extend(check_divergences(ticker, "15M", df_15m))
                all_signals.extend(check_divergences(ticker, "30M", resample_ohlcv(df_15m, "30min")))
                all_signals.extend(check_divergences(ticker, "45M", resample_ohlcv(df_15m, "45min")))
        except Exception as e:
            print(f"DOWNLOAD ERROR ({ticker} 15M): {e}")

    add_mtf_confluence(all_signals)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for s in all_signals:
        s["scanned_at"] = now_utc
        sig_id = f"{s['ticker']}_{s['timeframe']}_{s['signal']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
        s["is_new"] = sig_id not in seen
        if s["is_new"]:
            new_signals.append(s)
            seen.add(sig_id)

    cols = [
        "ticker", "timeframe", "signal", "mtf_confluence", "hist_win_rate",
        "bos_confirm", "vol_confirm", "candle_confirm", "stop_price", "rr_ratio",
        "ma_confirm", "pct_from_p2", "pivot_1_time", "pivot_1_price",
        "pivot_1_rsi", "pivot_2_time", "pivot_2_price", "pivot_2_rsi",
        "current_price", "current_rsi", "ma5", "ma9", "days_ago",
        "scanned_at", "is_new",
    ]
    if all_signals:
        df_out = pd.DataFrame(all_signals).sort_values(
            by=["confluence_count", "days_ago"], ascending=[False, True]
        )[cols]
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(all_signals)} INTRADAY (15M/30M/45M) divergence(s) within {MAX_DAYS_AFTER_P2} days ({len(new_signals)} new):\n")
        print(
            df_out[
                ["ticker", "timeframe", "signal", "mtf_confluence", "hist_win_rate", "bos_confirm", "vol_confirm", "candle_confirm", "stop_price", "rr_ratio", "ma_confirm", "pct_from_p2", "days_ago", "is_new"]
            ].to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print(f"No intraday (15M/30M/45M) RSI divergences (>= {OVERBOUGHT_RSI} / <= {OVERSOLD_RSI}) found within {MAX_DAYS_AFTER_P2} days.")

    if new_signals:
        new_signals.sort(key=lambda x: (-x["confluence_count"], x["days_ago"]))
        lines = [f"INTRADAY (15M/30M/45M) RSI Divergence Setups ({now_utc})\n"]
        for s in new_signals:
            lines.append(
                f"- {s['ticker']} ({s['timeframe']}) {s['signal']} [{s['mtf_confluence']}] | "
                f"Win/Tgt: {s['hist_win_rate']} | BOS: {s['bos_confirm']} | "
                f"Vol: {s['vol_confirm']} | Candle: {s['candle_confirm']} | "
                f"Stop: {s['stop_price']} | R:R {s['rr_ratio']} | "
                f"MA: {s['ma_confirm']} | Dist P2: {s['pct_from_p2']} | "
                f"RSI {s['pivot_1_rsi']} -> {s['pivot_2_rsi']} -> Now {s['current_rsi']} | "
                f"Price ${s['pivot_2_price']} -> Now ${s['current_price']} ({s['days_ago']}d ago)"
            )
        send_email(
            subject=f"Intraday RSI Alert (15M/30M/45M): {len(new_signals)} New Setup(s)",
            body="\n".join(lines),
        )
        save_seen(seen)
    else:
        print("EMAIL DEBUG: 0 new intraday signals this run — no email sent.")


if __name__ == "__main__":
    main()
