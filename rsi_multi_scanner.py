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
    "UNH", "BTC-USD", "ETH-USD", "SOL-USD", "NVDA", "INTC", "PFE", "TGT", "REMX", "GLD", "SLV",
    "NOW", "USO", "AMD", "SNDK", "MU",
    "META", "NFLX", "JPM", "GOOGL", "AMZN", "NKE", "ORCL", "PLTR",
    "SPCX", "RKLB", "TTD", "MRK", "CAG", "KHC",
    "CLX", "PEP", "NOG", "FDX", "BA", "IIPR", "C", "HD",
    "CRM", "SNOW", "ACN", "IBM", "CELH", "LMT", "ADBE", "NVO",
    "MCD", "RBLX", "WMT", "POOL", "DE", "LULU", "DEO", "BABA", "ANT",
    "NBIS", "BE", "CRWV", "^VIX",
    "REFI", "RKT", "HYG", "JNK", "DX-Y.NYB", "CVX", "MO", "COST",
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

# Max age filters
MAX_DAYS_AFTER_P2 = 10.0   # For 30M, 1H, 2H, 4H, 1D
MAX_WEEKS_AFTER_P2 = 10.0  # For 1W (10 weeks = 70 calendar days)

OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"
TF_ORDER = {"30M": 0, "1H": 1, "2H": 2, "4H": 3, "1D": 4, "1W": 5}

_options_cache: dict[str, str] = {}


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


def get_options_projection(ticker: str, current_price: float, direction: str) -> str:
    """Pulls nearest-expiry major call/put strikes, ATM expected move, IV, and flow alignment."""
    cache_key = f"{ticker}_{direction}"
    if cache_key in _options_cache:
        return _options_cache[cache_key]

    try:
        tk = yf.Ticker(ticker)
        expiries = tk.options
        if not expiries:
            _options_cache[cache_key] = "N/A (No Options)"
            return _options_cache[cache_key]

        chain = tk.option_chain(expiries[0])
        calls = chain.calls.copy()
        puts = chain.puts.copy()
        if calls.empty or puts.empty:
            _options_cache[cache_key] = "N/A"
            return _options_cache[cache_key]

        calls["volume"] = calls["volume"].fillna(0)
        puts["volume"] = puts["volume"].fillna(0)

        call_vol = calls["volume"].sum()
        put_vol = puts["volume"].sum()
        pc_vol = (put_vol / call_vol) if call_vol > 0 else 0.0

        c_col = "volume" if call_vol > 0 else "openInterest"
        p_col = "volume" if put_vol > 0 else "openInterest"
        top_call_strike = float(calls.sort_values(c_col, ascending=False).iloc[0]["strike"])
        top_put_strike = float(puts.sort_values(p_col, ascending=False).iloc[0]["strike"])

        atm_call = calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]]
        atm_put = puts.iloc[(puts["strike"] - current_price).abs().argsort()[:1]]

        call_iv = float(atm_call["impliedVolatility"].values[0]) * 100.0
        put_iv = float(atm_put["impliedVolatility"].values[0]) * 100.0
        atm_iv = (call_iv + put_iv) / 2.0

        call_mid = float((atm_call["bid"].values[0] + atm_call["ask"].values[0]) / 2.0) or float(atm_call["lastPrice"].values[0])
        put_mid = float((atm_put["bid"].values[0] + atm_put["ask"].values[0]) / 2.0) or float(atm_put["lastPrice"].values[0])
        exp_move = call_mid + put_mid
        exp_pct = (exp_move / current_price) * 100.0 if current_price > 0 else 0.0

        if direction == "bear":
            if pc_vol >= 1.2:
                align = "ALIGNED (Bear Flow)"
            elif 0 < pc_vol <= 0.8:
                align = "AGAINST (Call Flow)"
            else:
                align = "MIXED"
        else:
            if 0 < pc_vol <= 0.8:
                align = "ALIGNED (Bull Flow)"
            elif pc_vol >= 1.2:
                align = "AGAINST (Put Flow)"
            else:
                align = "MIXED"

        summary = (
            f"{align} | IV {atm_iv:.1f}% | Exp ±${exp_move:.2f} (±{exp_pct:.1f}%) | "
            f"P/C Vol {pc_vol:.2f} | C:${top_call_strike:.0f} / P:${top_put_strike:.0f}"
        )
        _options_cache[cache_key] = summary
        return summary
    except Exception:
        _options_cache[cache_key] = "N/A"
        return _options_cache[cache_key]


def format_age_label(days_ago: float, timeframe: str) -> str:
    """Shows weeks ago for 1W and days ago for all other timeframes."""
    if timeframe == "1W":
        return f"{days_ago / 7.0:.1f}w ago"
    return f"{days_ago:.1f}d ago"


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < max(RSI_PERIOD, MA_SLOW) + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df["MA5"] = df["Close"].rolling(MA_FAST).mean()
    df["MA9"] = df["Close"].rolling(MA_SLOW).mean()
    df = df.dropna(subset=["RSI", "MA5", "MA9"]).reset_index()
    time_col = df.columns[0]

    last_idx = len(df) - 1
    current_time = pd.Timestamp(df.loc[last_idx, time_col])
    current_rsi = float(df.loc[last_idx, "RSI"])
    current_price = float(df.loc[last_idx, "Close"])
    current_ma5 = float(df.loc[last_idx, "MA5"])
    current_ma9 = float(df.loc[last_idx, "MA9"])

    max_days = (MAX_WEEKS_AFTER_P2 * 7.0) if timeframe == "1W" else MAX_DAYS_AFTER_P2
    signals = []

    # 1. BEARISH DIVERGENCE (SHORT SETUP) — checks last 2 consecutive pivot pairs
    highs = find_pivots(df["High"], PIVOT_LEFT, PIVOT_RIGHT, mode="high")
    for idx in range(len(highs) - 1, max(0, len(highs) - 3), -1):
        p1, p2 = highs[idx - 1], highs[idx]
        p2_time = pd.Timestamp(df.loc[p2, time_col])
        days_ago = (current_time - p2_time).total_seconds() / 86400.0

        if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= max_days):
            price1, price2 = float(df.loc[p1, "High"]), float(df.loc[p2, "High"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_higher_high = price2 > price1
            is_lower_rsi = (rsi1 - rsi2) >= MIN_RSI_GAP
            is_extreme = rsi1 >= OVERBOUGHT_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi < rsi2)

            if is_higher_high and is_lower_rsi and is_extreme and is_turning:
                pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BEARISH (SHORT)",
                    "bos_confirm": bos_confirmation_label(df, p1, p2, current_price, "bear"),
                    "vol_confirm": vol_confirmation_label(df, p1, p2, last_idx),
                    "options_flow": get_options_projection(ticker, current_price, "bear"),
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
                    "days_ago": round(days_ago, 1),
                    "age_label": format_age_label(days_ago, timeframe),
                })
                break

    # 2. BULLISH DIVERGENCE (LONG SETUP) — checks last 2 consecutive pivot pairs
    lows = find_pivots(df["Low"], PIVOT_LEFT, PIVOT_RIGHT, mode="low")
    for idx in range(len(lows) - 1, max(0, len(lows) - 3), -1):
        p1, p2 = lows[idx - 1], lows[idx]
        p2_time = pd.Timestamp(df.loc[p2, time_col])
        days_ago = (current_time - p2_time).total_seconds() / 86400.0

        if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= max_days):
            price1, price2 = float(df.loc[p1, "Low"]), float(df.loc[p2, "Low"])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])

            is_lower_low = price2 < price1
            is_higher_rsi = (rsi2 - rsi1) >= MIN_RSI_GAP
            is_extreme = rsi1 <= OVERSOLD_RSI
            is_turning = (not REQUIRE_TURN_BACK) or (current_rsi > rsi2)

            if is_lower_low and is_higher_rsi and is_extreme and is_turning:
                pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                signals.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "signal": "BULLISH (LONG)",
                    "bos_confirm": bos_confirmation_label(df, p1, p2, current_price, "bull"),
                    "vol_confirm": vol_confirmation_label(df, p1, p2, last_idx),
                    "options_flow": get_options_projection(ticker, current_price, "bull"),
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
                    "days_ago": round(days_ago, 1),
                    "age_label": format_age_label(days_ago, timeframe),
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
            df_30m = yf.download(ticker, period="60d", interval="30m", progress=False, auto_adjust=False)
            if not df_30m.empty:
                df_30m = normalize_df(df_30m)
                all_signals.extend(check_divergences(ticker, "30M", df_30m))
                all_signals.extend(check_divergences(ticker, "1H", resample_ohlcv(df_30m, "1h")))
                all_signals.extend(check_divergences(ticker, "2H", resample_ohlcv(df_30m, "2h")))
                all_signals.extend(check_divergences(ticker, "4H", resample_ohlcv(df_30m, "4h")))
        except Exception as e:
            print(f"DOWNLOAD ERROR ({ticker} 30M): {e}")

        try:
            df_1d = yf.download(ticker, period="3y", interval="1d", progress=False, auto_adjust=False)
            if not df_1d.empty:
                df_1d = normalize_df(df_1d)
                all_signals.extend(check_divergences(ticker, "1D", df_1d))
                all_signals.extend(check_divergences(ticker, "1W", resample_ohlcv(df_1d, "W-FRI")))
        except Exception as e:
            print(f"DOWNLOAD ERROR ({ticker} 1D/1W): {e}")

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
        "ticker", "timeframe", "signal", "mtf_confluence",
        "bos_confirm", "vol_confirm", "options_flow", "ma_confirm", "pct_from_p2",
        "pivot_1_time", "pivot_1_price", "pivot_1_rsi", "pivot_2_time",
        "pivot_2_price", "pivot_2_rsi", "current_price", "current_rsi",
        "ma5", "ma9", "days_ago", "age_label", "scanned_at", "is_new",
    ]
    if all_signals:
        df_out = pd.DataFrame(all_signals).sort_values(
            by=["days_ago", "confluence_count"], ascending=[True, False]
        )[cols]
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(all_signals)} divergence(s) (max {int(MAX_DAYS_AFTER_P2)}d / {int(MAX_WEEKS_AFTER_P2)}w for 1W, {len(new_signals)} new):\n")
        print(
            df_out[
                ["ticker", "timeframe", "signal", "mtf_confluence", "bos_confirm", "vol_confirm", "options_flow", "ma_confirm", "pct_from_p2", "age_label", "is_new"]
            ].to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print(f"No RSI divergences (>= {OVERBOUGHT_RSI} / <= {OVERSOLD_RSI}) found within {int(MAX_DAYS_AFTER_P2)}d / {int(MAX_WEEKS_AFTER_P2)}w (1W).")

    if new_signals:
        new_signals.sort(key=lambda x: (x["days_ago"], -x["confluence_count"]))
        lines = [f"BALANCED RSI Divergence Setups ({now_utc}) — Max {int(MAX_DAYS_AFTER_P2)}d / {int(MAX_WEEKS_AFTER_P2)}w (1W)\n"]
        for s in new_signals:
            lines.append(
                f"- {s['ticker']} ({s['timeframe']}) {s['signal']} [{s['mtf_confluence']}] | "
                f"BOS: {s['bos_confirm']} | Vol: {s['vol_confirm']} | "
                f"Opts: {s['options_flow']} | MA: {s['ma_confirm']} | Dist P2: {s['pct_from_p2']} | "
                f"RSI {s['pivot_1_rsi']} -> {s['pivot_2_rsi']} -> Now {s['current_rsi']} | "
                f"Price ${s['pivot_2_price']} -> Now ${s['current_price']} ({s['age_label']})"
            )
        send_email(
            subject=f"RSI Alert: {len(new_signals)} New Setup(s)",
            body="\n".join(lines),
        )
        save_seen(seen)
    else:
        print("EMAIL DEBUG: 0 new signals this run — no email sent.")


if __name__ == "__main__":
    main()
