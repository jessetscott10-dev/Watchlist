import json
import math
import os
import re
import smtplib
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from email.message import EmailMessage
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf

TICKERS = [
    # Original watchlist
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
    # 20 High-Liquidity Options Additions
    "TSLA", "AVGO", "QCOM", "MRVL", "PANW",
    "COIN", "MSTR", "HOOD", "SOFI", "XYZ",
    "BAC", "GS", "V", "XOM", "CVNA",
    "LLY", "MRNA", "NOC", "IBIT", "SMH",
]

SECTOR_NAMES = {
    "XLK": "Tech", "XLF": "Fin", "XLV": "Health", "XLE": "Energy",
    "XLY": "ConsDisc", "XLP": "Staples", "XLI": "Indus", "XLB": "Matls",
    "XLC": "Comm", "XLRE": "REIT",
}

TICKER_SECTOR = {
    # Tech (XLK)
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "INTC": "XLK", "NOW": "XLK",
    "AMD": "XLK", "SNDK": "XLK", "MU": "XLK", "ORCL": "XLK", "PLTR": "XLK",
    "CRM": "XLK", "SNOW": "XLK", "ACN": "XLK", "IBM": "XLK", "ADBE": "XLK",
    "NBIS": "XLK", "CRWV": "XLK",
    "AVGO": "XLK", "QCOM": "XLK", "MRVL": "XLK", "PANW": "XLK", "MSTR": "XLK",
    # Comm Services (XLC)
    "META": "XLC", "NFLX": "XLC", "GOOGL": "XLC", "TTD": "XLC", "RBLX": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY", "NKE": "XLY", "HD": "XLY", "MCD": "XLY", "POOL": "XLY",
    "LULU": "XLY", "BABA": "XLY", "TSLA": "XLY", "CVNA": "XLY",
    # Consumer Staples (XLP)
    "TGT": "XLP", "CAG": "XLP", "KHC": "XLP", "CLX": "XLP", "PEP": "XLP",
    "CELH": "XLP", "WMT": "XLP", "DEO": "XLP", "MO": "XLP", "COST": "XLP",
    # Healthcare (XLV)
    "UNH": "XLV", "PFE": "XLV", "MRK": "XLV", "NVO": "XLV", "LLY": "XLV", "MRNA": "XLV",
    # Financials (XLF)
    "JPM": "XLF", "C": "XLF", "RKT": "XLF", "REFI": "XLF",
    "COIN": "XLF", "HOOD": "XLF", "SOFI": "XLF", "XYZ": "XLF",
    "BAC": "XLF", "GS": "XLF", "V": "XLF",
    # Energy (XLE)
    "NOG": "XLE", "CVX": "XLE", "XOM": "XLE",
    # Industrials (XLI)
    "RKLB": "XLI", "FDX": "XLI", "BA": "XLI", "LMT": "XLI", "DE": "XLI", "BE": "XLI", "NOC": "XLI",
    # Real Estate (XLRE)
    "IIPR": "XLRE",
}

RSI_PERIOD = 14
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
LOOKBACK_BARS = 60

# Balanced extreme RSI levels
OVERBOUGHT_RSI = 67.0
OVERSOLD_RSI = 32.0
MIN_RSI_GAP = 3.0
REQUIRE_TURN_BACK = True

MA_FAST = 5
MA_SLOW = 9

MAX_DAYS_AFTER_P2 = 10.0
MAX_WEEKS_AFTER_P2 = 10.0

RISK_FREE_RATE = 0.04

# Liquidity, Rate-Limit & Backtest guardrails
MAX_SPREAD_PCT = 10.0
MIN_OPEN_INTEREST = 100
MIN_DTE_FLOOR = 10          # Prevents 4 DTE Theta traps on intraday setups
MIN_BACKTEST_SAMPLES = 3
HIDE_ILLIQUID_PLAYS = True  # Drops Wide Sprd / Low OI rows from CSV & alerts
REQUEST_SLEEP_SEC = 0.35    # Throttle guard between tickers
RETRY_SLEEP_SEC = 2.0       # Wait before retrying a failed/empty options call

BACKTEST_FWD_BARS = {
    "30M": 12,
    "1H":  12,
    "2H":  10,
    "4H":  10,
    "1D":  10,
    "1W":  8,
}

TF_TARGET_DTE = {
    "30M": 14,
    "1H":  21,
    "2H":  28,
    "4H":  38,
    "1D":  52,
    "1W":  120,
}

TF_DTE_LABEL = {
    "30M": "10-18 DTE",
    "1H":  "14-28 DTE",
    "2H":  "21-35 DTE",
    "4H":  "30-45 DTE",
    "1D":  "45-60 DTE",
    "1W":  "90-180 DTE",
}

NO_EARNINGS_TICKERS = {
    "QQQ", "IWM", "SPY", "XLE", "XLF", "TLT", "DIA", "REMX", "GLD", "SLV",
    "USO", "SPCX", "HYG", "JNK", "BTC-USD", "ETH-USD", "SOL-USD", "^VIX", "DX-Y.NYB",
    "IBIT", "SMH",
}

OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"
TF_ORDER = {"30M": 0, "1H": 1, "2H": 2, "4H": 3, "1D": 4, "1W": 5}

_options_cache: dict[str, dict] = {}
_chain_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
_expiries_cache: dict[str, tuple[str, ...]] = {}
_earnings_date_cache: dict[str, date | None] = {}
_earnings_info_cache: dict[tuple[str, int], tuple[str, bool]] = {}
_sector_trend_cache: dict[str, str] = {}
_daily_df_cache: dict[str, pd.DataFrame] = {}
_spy_ret_20d: float | None = None


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(S: float, K: float, T: float, iv: float, opt_type: str = "call", r: float = RISK_FREE_RATE) -> dict[str, float]:
    if S <= 0 or K <= 0 or T <= 0 or iv <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * iv * iv) * T) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    pdf_d1 = _norm_pdf(d1)
    gamma = pdf_d1 / (S * iv * sqrt_t)
    vega = (S * pdf_d1 * sqrt_t) / 100.0
    if opt_type == "call":
        delta = _norm_cdf(d1)
        theta = (-(S * pdf_d1 * iv) / (2.0 * sqrt_t) - r * K * math.exp(-r * T) * _norm_cdf(d2)) / 365.0
    else:
        delta = _norm_cdf(d1) - 1.0
        theta = (-(S * pdf_d1 * iv) / (2.0 * sqrt_t) + r * K * math.exp(-r * T) * _norm_cdf(-d2)) / 365.0
    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def _fmt_greeks(g: dict[str, float]) -> str:
    return f"Δ {g['delta']:.2f} / Θ {g['theta']:+.2f} / ν {g['vega']:.2f}"


def get_quote_status() -> str:
    """Flags whether US equity options quotes are LIVE, AFTER-HOURS, or WEEKEND STALE."""
    try:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return "UNKNOWN"
    if now_et.weekday() >= 5:
        return "WEEKEND STALE"
    minutes = now_et.hour * 60 + now_et.minute
    if 9 * 60 + 30 <= minutes <= 16 * 60:
        return "LIVE"
    return "AFTER-HOURS"


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def calc_atr(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < period + 2:
        return 0.0
    h = df["High"]
    l = df["Low"]
    prev_c = df["Close"].shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    val = tr.rolling(period).mean().iloc[-1]
    return float(val) if pd.notna(val) else 0.0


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
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    cols = {k: v for k, v in agg.items() if k in df.columns}
    return df.resample(rule).agg(cols).dropna()


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def get_iv_rank_proxy(df_1d: pd.DataFrame | None, current_iv_pct: float | None) -> tuple[float | None, str]:
    """Ranks current ATM IV (%) against the ticker's 52-week HV20 min/max range."""
    if df_1d is None or df_1d.empty or len(df_1d) < 60 or current_iv_pct is None or current_iv_pct <= 0:
        return None, "N/A"
    close = df_1d["Close"].tail(260)
    log_ret = close.pct_change().apply(lambda x: math.log1p(x) if pd.notna(x) and x > -1 else float("nan"))
    hv20 = log_ret.rolling(20).std() * math.sqrt(252) * 100.0
    hv20 = hv20.dropna()
    if hv20.empty:
        return None, "N/A"
    hv_min, hv_max = float(hv20.min()), float(hv20.max())
    if hv_max <= hv_min:
        return None, "N/A"
    ivr = ((current_iv_pct - hv_min) / (hv_max - hv_min)) * 100.0
    ivr = max(0.0, min(100.0, ivr))
    if ivr < 30.0:
        lbl = f"{ivr:.0f} (CHEAP - Long Opt)"
    elif ivr >= 70.0:
        lbl = f"{ivr:.0f} (RICH - Spread/Wait)"
    else:
        lbl = f"{ivr:.0f} (MID)"
    return round(ivr, 1), lbl


def get_rs_vs_spy(df_1d: pd.DataFrame | None, direction: str) -> tuple[float | None, str]:
    """20-day Relative Strength vs. SPY."""
    global _spy_ret_20d
    if df_1d is None or df_1d.empty or len(df_1d) < 22 or _spy_ret_20d is None:
        return None, "N/A"
    c = df_1d["Close"]
    stk_ret = ((float(c.iloc[-1]) - float(c.iloc[-21])) / float(c.iloc[-21])) * 100.0
    rs = stk_ret - _spy_ret_20d
    if direction == "bull":
        tag = "Leader" if rs >= 1.5 else ("Lagging" if rs <= -1.5 else "Inline")
    else:
        tag = "Weak" if rs <= -1.5 else ("Strong" if rs >= 1.5 else "Inline")
    return round(rs, 1), f"{rs:+.1f}% ({tag})"


def get_sr_context(
    df_1d: pd.DataFrame | None, current_price: float, direction: str, be_pct: float | None = None
) -> tuple[str, float | None]:
    if df_1d is None or df_1d.empty or len(df_1d) < 30 or current_price <= 0:
        return "N/A", None

    recent = df_1d.tail(180).copy()
    highs = find_pivots(recent["High"], left=4, right=4, mode="high")
    lows = find_pivots(recent["Low"], left=4, right=4, mode="low")

    levels = []
    for idx in highs:
        levels.append((float(recent["High"].iloc[idx]), "Res"))
    for idx in lows:
        levels.append((float(recent["Low"].iloc[idx]), "Sup"))

    h_arr = recent["High"].to_numpy()
    l_arr = recent["Low"].to_numpy()
    for i in range(1, len(recent)):
        if h_arr[i] < l_arr[i - 1] and l_arr[i - 1] > current_price:
            levels.append((float(l_arr[i - 1]), "GapFill"))
        elif l_arr[i] > h_arr[i - 1] and h_arr[i - 1] < current_price:
            levels.append((float(h_arr[i - 1]), "GapFill"))

    if current_price < 50:
        step = 5.0
    elif current_price < 200:
        step = 10.0
    elif current_price < 500:
        step = 25.0
    else:
        step = 50.0

    if direction == "bull":
        rnd = math.ceil((current_price + 0.01) / step) * step
        levels.append((rnd, "Round"))
        candidates = [(p, lbl) for p, lbl in levels if p > current_price * 1.003]
        if not candidates:
            return "CLEAR (Blue Sky)", None
        nearest_p, nearest_lbl = min(candidates, key=lambda x: x[0])
        dist_pct = ((nearest_p - current_price) / current_price) * 100.0
        wall = (be_pct is not None and dist_pct < abs(be_pct)) or dist_pct < 1.5
        flag = "WALL! " if wall else "CLEAR "
        return f"{flag}({nearest_lbl} ${nearest_p:.2f}, +{dist_pct:.1f}%)", nearest_p
    else:
        rnd = math.floor((current_price - 0.01) / step) * step
        levels.append((rnd, "Round"))
        candidates = [(p, lbl) for p, lbl in levels if p < current_price * 0.997]
        if not candidates:
            return "CLEAR (No Floor)", None
        nearest_p, nearest_lbl = max(candidates, key=lambda x: x[0])
        dist_pct = ((current_price - nearest_p) / current_price) * 100.0
        wall = (be_pct is not None and dist_pct < abs(be_pct)) or dist_pct < 1.5
        flag = "WALL! " if wall else "CLEAR "
        return f"{flag}({nearest_lbl} ${nearest_p:.2f}, -{dist_pct:.1f}%)", nearest_p


def _prob_of_touch(current_price: float, target_price: float, dte: int, iv_pct: float | None) -> int | None:
    """Calculates % probability that spot touches target_price before expiry (based on IV & DTE)."""
    if current_price <= 0 or target_price <= 0 or dte <= 0 or not iv_pct or iv_pct <= 0:
        return None
    if target_price == current_price:
        return 100
    sigma = iv_pct / 100.0
    t = max(dte, 1) / 365.0
    denom = sigma * math.sqrt(t)
    if denom <= 0:
        return None
    dist = abs(math.log(target_price / current_price))
    prob = 2.0 * _norm_cdf(-dist / denom) * 100.0
    return int(round(max(1.0, min(99.0, prob))))


def compute_trade_levels(
    current_price: float,
    pivot_2_price: float,
    direction: str,
    df_1d: pd.DataFrame | None,
    nearest_sr: float | None,
    exp_pct: float | None,
    dte: int,
    iv_pct: float | None,
) -> dict:
    empty = {
        "stop_loss": None, "rr_ratio": None,
        "target_1": None, "t1_prob": "N/A",
        "target_2": None, "t2_prob": "N/A",
        "target_3": None, "t3_prob": "N/A",
    }
    if current_price <= 0:
        return empty

    atr = calc_atr(df_1d, 14)
    buf = 0.5 * atr if atr > 0 else current_price * 0.01
    move_pct = (exp_pct / 100.0) if (exp_pct and exp_pct > 0) else 0.05

    if direction == "bull":
        stop = min(pivot_2_price - buf, current_price * 0.99)
        risk = current_price - stop
        exp_t2 = current_price * (1.0 + move_pct)
        exp_t3 = current_price * (1.0 + move_pct * 1.5)
        t1 = min(nearest_sr, exp_t2) if (nearest_sr and nearest_sr > current_price) else exp_t2
        t2 = max(exp_t2, t1 * 1.01)
        t3 = max(exp_t3, t2 * 1.01)
        reward = t1 - current_price
    else:
        stop = max(pivot_2_price + buf, current_price * 1.01)
        risk = stop - current_price
        exp_t2 = current_price * (1.0 - move_pct)
        exp_t3 = current_price * (1.0 - move_pct * 1.5)
        t1 = max(nearest_sr, exp_t2) if (nearest_sr and nearest_sr < current_price) else exp_t2
        t2 = min(exp_t2, t1 * 0.99)
        t3 = min(exp_t3, t2 * 0.99)
        reward = current_price - t1

    rr = (reward / risk) if risk > 0 else None
    p1 = _prob_of_touch(current_price, t1, dte, iv_pct)
    p2 = _prob_of_touch(current_price, t2, dte, iv_pct)
    p3 = _prob_of_touch(current_price, t3, dte, iv_pct)

    return {
        "stop_loss": round(stop, 2),
        "rr_ratio": round(rr, 2) if rr is not None else None,
        "target_1": round(t1, 2), "t1_prob": f"{p1}%" if p1 is not None else "N/A",
        "target_2": round(t2, 2), "t2_prob": f"{p2}%" if p2 is not None else "N/A",
        "target_3": round(t3, 2), "t3_prob": f"{p3}%" if p3 is not None else "N/A",
    }


def wick_confirmation_label(df: pd.DataFrame, direction: str, p1: int | None = None, p2: int | None = None) -> str:
    if len(df) < 3 or "Open" not in df.columns:
        return "NO"

    def _is_hammer(row: pd.Series) -> bool:
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        rng = h - l
        if rng <= 0:
            return False
        body = abs(c - o)
        lower_wick = min(o, c) - l
        return lower_wick >= max(body * 2.0, rng * 0.5) and c >= (l + rng * 0.55)

    def _is_shooting_star(row: pd.Series) -> bool:
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        rng = h - l
        if rng <= 0:
            return False
        body = abs(c - o)
        upper_wick = h - max(o, c)
        return upper_wick >= max(body * 2.0, rng * 0.5) and c <= (h - rng * 0.55)

    if p1 is not None and p2 is not None and 0 <= p1 < len(df) and 0 <= p2 < len(df):
        r1 = df.iloc[p1]
        r2 = df.iloc[p2]
        if direction == "bull":
            swept = float(r2["Low"]) < float(r1["Low"]) and float(r2["Close"]) > float(r1["Low"])
            if swept and _is_hammer(r2):
                return "SWEEP + HAMMER (Yes)"
            if _is_hammer(r2):
                return "P2 HAMMER (Yes)"
        else:
            swept = float(r2["High"]) > float(r1["High"]) and float(r2["Close"]) < float(r1["High"])
            if swept and _is_shooting_star(r2):
                return "SWEEP + STAR (Yes)"
            if _is_shooting_star(r2):
                return "P2 STAR (Yes)"

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    o, c = float(curr["Open"]), float(curr["Close"])
    po, pc = float(prev["Open"]), float(prev["Close"])

    if direction == "bull":
        if _is_hammer(curr):
            return "HAMMER (Yes)"
        if (pc < po) and (c > o) and (c >= po) and (o <= pc):
            return "BULL ENGULF (Yes)"
        return "NO"
    else:
        if _is_shooting_star(curr):
            return "SHOOTING STAR (Yes)"
        if (pc > po) and (c < o) and (c <= po) and (o >= pc):
            return "BEAR ENGULF (Yes)"
        return "NO"


def get_market_trend() -> str:
    global _spy_ret_20d
    try:
        df_spy = yf.download("SPY", period="3mo", interval="1d", progress=False, auto_adjust=False)
        if df_spy.empty or len(df_spy) < MA_SLOW + 1:
            return "UNKNOWN"
        df_spy = normalize_df(df_spy)
        close = df_spy["Close"]
        if len(close) >= 21:
            _spy_ret_20d = ((float(close.iloc[-1]) - float(close.iloc[-21])) / float(close.iloc[-21])) * 100.0
        ma5 = float(close.rolling(MA_FAST).mean().iloc[-1])
        ma9 = float(close.rolling(MA_SLOW).mean().iloc[-1])
        px = float(close.iloc[-1])
        if px > ma5 and px > ma9:
            return f"BULLISH (SPY ${px:.2f} > {MA_FAST}&{MA_SLOW}MA)"
        if px < ma5 and px < ma9:
            return f"BEARISH (SPY ${px:.2f} < {MA_FAST}&{MA_SLOW}MA)"
        return f"MIXED (SPY ${px:.2f})"
    except Exception:
        return "UNKNOWN"


def get_sector_trend(ticker: str) -> str:
    etf = TICKER_SECTOR.get(ticker)
    if not etf:
        if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
            return "N/A (ETF/Crypto)"
        return "N/A"
    if etf in _sector_trend_cache:
        return _sector_trend_cache[etf]

    name = SECTOR_NAMES.get(etf, etf)
    try:
        df_sec = yf.download(etf, period="2mo", interval="1d", progress=False, auto_adjust=False)
        if df_sec.empty or len(df_sec) < MA_SLOW + 1:
            res = f"{etf} ({name}) UNKNOWN"
        else:
            df_sec = normalize_df(df_sec)
            close = df_sec["Close"]
            ma5 = float(close.rolling(MA_FAST).mean().iloc[-1])
            ma9 = float(close.rolling(MA_SLOW).mean().iloc[-1])
            px = float(close.iloc[-1])
            if px > ma5 and px > ma9:
                res = f"{etf} ({name}) BULLISH"
            elif px < ma5 and px < ma9:
                res = f"{etf} ({name}) BEARISH"
            else:
                res = f"{etf} ({name}) MIXED"
    except Exception:
        res = f"{etf} ({name}) UNKNOWN"

    _sector_trend_cache[etf] = res
    return res


def ma_confirmation_label(price: float, ma5: float, ma9: float, direction: str) -> str:
    if direction == "bear":
        b5, b9 = price < ma5, price < ma9
        if b5 and b9:
            return f"BELOW {MA_FAST} & {MA_SLOW} (YES)"
        if b5:
            return f"BELOW {MA_FAST} only"
        if b9:
            return f"BELOW {MA_SLOW} only"
        return f"NO (above {MA_FAST} & {MA_SLOW})"
    a5, a9 = price > ma5, price > ma9
    if a5 and a9:
        return f"ABOVE {MA_FAST} & {MA_SLOW} (YES)"
    if a5:
        return f"ABOVE {MA_FAST} only"
    if a9:
        return f"ABOVE {MA_SLOW} only"
    return f"NO (below {MA_FAST} & {MA_SLOW})"


def bos_confirmation_label(df: pd.DataFrame, p1: int, p2: int, current_price: float, direction: str) -> str:
    if p2 - p1 < 2:
        return "N/A"
    between = df.iloc[p1 + 1 : p2]
    if direction == "bear":
        mid_low = float(between["Low"].min())
        return f"CONFIRMED (< ${mid_low:.2f})" if current_price < mid_low else f"PENDING (Watch < ${mid_low:.2f})"
    mid_high = float(between["High"].max())
    return f"CONFIRMED (> ${mid_high:.2f})" if current_price > mid_high else f"PENDING (Watch > ${mid_high:.2f})"


def vol_confirmation_label(df: pd.DataFrame, p1: int, p2: int, last_idx: int) -> str:
    if "Volume" not in df.columns or df["Volume"].isna().all():
        return "N/A"
    v1, v2 = float(df.loc[p1, "Volume"]), float(df.loc[p2, "Volume"])
    vol_ma20 = float(df.loc[max(0, last_idx - 19) : last_idx, "Volume"].mean())
    rvol = (float(df.loc[last_idx, "Volume"]) / vol_ma20) if vol_ma20 > 0 else 0.0
    exhausted, surge = v2 < v1, rvol >= 1.2
    if exhausted and surge:
        return f"EXHAUST+SURGE (RVOL {rvol:.1f}x)"
    if exhausted:
        return f"EXHAUSTED (RVOL {rvol:.1f}x)"
    if surge:
        return f"SURGE (RVOL {rvol:.1f}x)"
    return f"NEUTRAL (RVOL {rvol:.1f}x)"


def _get_expiries(ticker: str) -> tuple[str, ...]:
    if ticker in _expiries_cache:
        return _expiries_cache[ticker]
    for attempt in range(2):
        try:
            exps = yf.Ticker(ticker).options or ()
            if exps:
                _expiries_cache[ticker] = exps
                return exps
        except Exception:
            pass
        if attempt == 0:
            time.sleep(RETRY_SLEEP_SEC)
    _expiries_cache[ticker] = ()
    return ()


def _get_chain(ticker: str, expiry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = (ticker, expiry)
    if key in _chain_cache:
        return _chain_cache[key]
    for attempt in range(2):
        try:
            ch = yf.Ticker(ticker).option_chain(expiry)
            calls, puts = ch.calls.copy(), ch.puts.copy()
            if not calls.empty or not puts.empty:
                _chain_cache[key] = (calls, puts)
                return calls, puts
        except Exception:
            pass
        if attempt == 0:
            time.sleep(RETRY_SLEEP_SEC)
    _chain_cache[key] = (pd.DataFrame(), pd.DataFrame())
    return pd.DataFrame(), pd.DataFrame()


def _mid_price(row: pd.Series) -> float:
    bid = float(row.get("bid", 0.0) or 0.0)
    ask = float(row.get("ask", 0.0) or 0.0)
    last = float(row.get("lastPrice", 0.0) or 0.0)
    return (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last


def _spread_info(row: pd.Series) -> tuple[float | None, str]:
    bid = float(row.get("bid", 0.0) or 0.0)
    ask = float(row.get("ask", 0.0) or 0.0)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None, "Sprd N/A"
    mid = (bid + ask) / 2.0
    if mid <= 0:
        return None, "Sprd N/A"
    sprd_pct = ((ask - bid) / mid) * 100.0
    flag = " [Wide Sprd!]" if sprd_pct > MAX_SPREAD_PCT else ""
    return sprd_pct, f"Sprd {sprd_pct:.1f}%{flag}"


def _fmt_strike(strike: float) -> str:
    return f"${strike:.0f}" if strike == int(strike) else f"${strike:.2f}"


def _get_next_earnings_date(ticker: str) -> date | None:
    if ticker in _earnings_date_cache:
        return _earnings_date_cache[ticker]
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        _earnings_date_cache[ticker] = None
        return None

    today = datetime.now(timezone.utc).date()
    earn_dt: date | None = None
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            vals = cal["Earnings Date"]
            if isinstance(vals, (list, tuple)) and vals:
                for v in vals:
                    d = v.date() if isinstance(v, datetime) else v
                    if isinstance(d, date) and d >= today:
                        earn_dt = d
                        break
    except Exception:
        pass

    if earn_dt is None:
        try:
            ed_df = yf.Ticker(ticker).get_earnings_dates(limit=8)
            if ed_df is not None and not ed_df.empty:
                future = [idx.date() for idx in ed_df.index if idx.date() >= today]
                if future:
                    earn_dt = min(future)
        except Exception:
            pass

    _earnings_date_cache[ticker] = earn_dt
    return earn_dt


def get_earnings_info(ticker: str, current_price: float, contract_dte: int) -> tuple[str, bool]:
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return "N/A (ETF/Crypto)", False

    cache_key = (ticker, contract_dte)
    if cache_key in _earnings_info_cache:
        return _earnings_info_cache[cache_key]

    earn_dt = _get_next_earnings_date(ticker)
    if earn_dt is None:
        _earnings_info_cache[cache_key] = ("N/A", False)
        return "N/A", False

    today = datetime.now(timezone.utc).date()
    days_to_earn = (earn_dt - today).days
    in_dte = days_to_earn <= contract_dte

    imp_str = "Imp N/A"
    expiries = _get_expiries(ticker)
    post_earn_exps = [e for e in expiries if datetime.strptime(e, "%Y-%m-%d").date() >= earn_dt]
    if post_earn_exps and current_price > 0:
        calls, puts = _get_chain(ticker, post_earn_exps[0])
        if not calls.empty and not puts.empty:
            atm_call = calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]].iloc[0]
            atm_put = puts.iloc[(puts["strike"] - current_price).abs().argsort()[:1]].iloc[0]
            imp_move = _mid_price(atm_call) + _mid_price(atm_put)
            imp_pct = (imp_move / current_price) * 100.0
            if imp_move > 0:
                imp_str = f"Imp ±${imp_move:.2f} (±{imp_pct:.1f}%)"

    status = "[IN DTE!]" if in_dte else "Clear"
    summary = f"{earn_dt.isoformat()} ({days_to_earn}d) | {imp_str} {status}"
    _earnings_info_cache[cache_key] = (summary, in_dte)
    return summary, in_dte


def get_options_projection(ticker: str, current_price: float, direction: str) -> dict:
    cache_key = f"{ticker}_{direction}"
    if cache_key in _options_cache:
        return _options_cache[cache_key]

    empty = {"flow_str": "N/A (No Options)", "iv_pct": None, "iv_skew": None, "exp_pct": None, "align": "NONE"}
    expiries = _get_expiries(ticker)
    if not expiries:
        _options_cache[cache_key] = empty
        return empty

    calls, puts = _get_chain(ticker, expiries[0])
    if calls.empty or puts.empty:
        empty["flow_str"] = "N/A"
        _options_cache[cache_key] = empty
        return empty

    try:
        calls["volume"] = calls["volume"].fillna(0)
        puts["volume"] = puts["volume"].fillna(0)
        call_vol, put_vol = calls["volume"].sum(), puts["volume"].sum()
        pc_vol = (put_vol / call_vol) if call_vol > 0 else 0.0

        c_col = "volume" if call_vol > 0 else "openInterest"
        p_col = "volume" if put_vol > 0 else "openInterest"
        top_call_strike = float(calls.sort_values(c_col, ascending=False).iloc[0]["strike"])
        top_put_strike = float(puts.sort_values(p_col, ascending=False).iloc[0]["strike"])

        atm_call = calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]].iloc[0]
        atm_put = puts.iloc[(puts["strike"] - current_price).abs().argsort()[:1]].iloc[0]

        call_iv = float(atm_call["impliedVolatility"]) * 100.0
        put_iv = float(atm_put["impliedVolatility"]) * 100.0
        atm_iv = (call_iv + put_iv) / 2.0
        iv_skew = put_iv - call_iv

        exp_move = _mid_price(atm_call) + _mid_price(atm_put)
        exp_pct = (exp_move / current_price) * 100.0 if current_price > 0 else 0.0

        if direction == "bear":
            align = "ALIGNED (Bear Flow)" if pc_vol >= 1.2 else ("AGAINST (Call Flow)" if 0 < pc_vol <= 0.8 else "MIXED")
        else:
            align = "ALIGNED (Bull Flow)" if 0 < pc_vol <= 0.8 else ("AGAINST (Put Flow)" if pc_vol >= 1.2 else "MIXED")

        res = {
            "flow_str": (
                f"{align} | IV {atm_iv:.1f}% (Skew {iv_skew:+.1f}%) | Exp ±${exp_move:.2f} (±{exp_pct:.1f}%) | "
                f"P/C Vol {pc_vol:.2f} | C:{_fmt_strike(top_call_strike)} / P:{_fmt_strike(top_put_strike)}"
            ),
            "iv_pct": round(atm_iv, 1),
            "iv_skew": round(iv_skew, 1),
            "exp_pct": round(exp_pct, 1),
            "align": align,
        }
        _options_cache[cache_key] = res
        return res
    except Exception:
        empty["flow_str"] = "N/A"
        _options_cache[cache_key] = empty
        return empty


def _pick_expiry_for_dte(expiries: tuple[str, ...], target_dte: int, min_dte: int = MIN_DTE_FLOOR) -> tuple[str, int]:
    today = datetime.now(timezone.utc).date()
    eligible = []
    for exp in expiries:
        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
        if dte >= min_dte:
            eligible.append((exp, dte, abs(dte - target_dte)))
    if not eligible:
        for exp in expiries:
            dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
            if dte >= 1:
                eligible.append((exp, dte, abs(dte - target_dte)))
    if not eligible:
        best_exp = expiries[0]
        return best_exp, max(0, (datetime.strptime(best_exp, "%Y-%m-%d").date() - today).days)
    eligible.sort(key=lambda x: x[2])
    return eligible[0][0], eligible[0][1]


def _edge_check_label(be_pct: float | None, exp_pct: float | None) -> str:
    if be_pct is None or exp_pct is None or exp_pct <= 0:
        return "N/A"
    abs_be = abs(be_pct)
    if abs_be <= exp_pct:
        return "Realistic"
    if abs_be <= exp_pct * 1.5:
        return "Fair"
    return "Stretched"


def suggest_option_play(
    ticker: str,
    current_price: float,
    timeframe: str,
    signal: str,
    bos_confirm: str,
    ma_confirm: str,
    opt_info: dict,
    confluence_count: int = 1,
    iv_rank: float | None = None,
) -> dict:
    target_dte = TF_TARGET_DTE.get(timeframe, 38)
    base = {
        "play_text": "SPOT / SHARES ONLY (No Options)",
        "dte": target_dte,
        "be_pct": None,
        "oi": None,
        "vol_oi_ratio": "N/A",
        "spread_pct": None,
        "delta": None,
        "theta": None,
        "vega": None,
        "edge_check": "N/A",
    }
    options_flow = opt_info["flow_str"]
    if "N/A (No Options)" in options_flow or options_flow == "N/A":
        return base

    expiries = _get_expiries(ticker)
    if not expiries:
        return base

    is_bull = "BULLISH" in signal
    opt_char = "C" if is_bull else "P"
    opt_type = "call" if is_bull else "put"
    dte_label = TF_DTE_LABEL.get(timeframe, "30-45 DTE")
    expiry, actual_dte = _pick_expiry_for_dte(expiries, target_dte, min_dte=MIN_DTE_FLOOR)
    base["dte"] = actual_dte
    T = max(actual_dte, 1) / 365.0
    iv = opt_info["iv_pct"]
    exp_pct = opt_info["exp_pct"]

    bos_ok = bos_confirm.startswith("CONFIRMED")
    ma_ok = "(YES)" in ma_confirm
    aligned = "ALIGNED" in options_flow
    against = "AGAINST" in options_flow

    calls, puts = _get_chain(ticker, expiry)
    df_opt = calls if is_bull else puts
    if df_opt.empty:
        base["play_text"] = f"{opt_type.title()} ({expiry}, {actual_dte} DTE) — chain unavailable"
        return base

    df_opt = df_opt.sort_values("strike").reset_index(drop=True)
    atm_idx = int((df_opt["strike"] - current_price).abs().idxmin())

    def _vol_oi_label(vol_val: int, oi_val: int) -> str:
        ratio = vol_val / max(oi_val, 1)
        if ratio >= 1.5 and vol_val >= 500:
            return f"{ratio:.2f}x (UNUSUAL FLOW!)"
        return f"{ratio:.2f}x"

    def populate_single(row: pd.Series, prefix: str, suffix: str = "") -> dict:
        strike = float(row["strike"])
        px = _mid_price(row)
        leg_iv = float(row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        g = bs_greeks(current_price, strike, T, leg_iv, opt_type)
        sprd_pct, sprd_lbl = _spread_info(row)
        oi_raw = row.get("openInterest", 0)
        vol_raw = row.get("volume", 0)
        oi_val = int(0 if pd.isna(oi_raw) else oi_raw)
        vol_val = int(0 if pd.isna(vol_raw) else vol_raw)
        oi_flag = " [Low OI!]" if oi_val < MIN_OPEN_INTEREST else ""
        be = strike + px if is_bull else strike - px
        be_pct = ((be - current_price) / current_price) * 100.0 if current_price > 0 else 0.0
        base.update({
            "play_text": (
                f"{prefix}{expiry} {_fmt_strike(strike)}{opt_char} @ ${px:.2f} (${px * 100:.0f}/ct) | "
                f"BE {_fmt_strike(be)} ({be_pct:+.1f}%) | OI {oi_val}/V {vol_val}{oi_flag} | "
                f"{sprd_lbl} | {_fmt_greeks(g)} | {actual_dte} DTE{suffix}"
            ),
            "be_pct": round(be_pct, 2),
            "oi": oi_val,
            "vol_oi_ratio": _vol_oi_label(vol_val, oi_val),
            "spread_pct": round(sprd_pct, 1) if sprd_pct is not None else None,
            "delta": round(g["delta"], 2),
            "theta": round(g["theta"], 2),
            "vega": round(g["vega"], 2),
            "edge_check": _edge_check_label(be_pct, exp_pct),
        })
        return base

    if not bos_ok and not ma_ok:
        return populate_single(df_opt.iloc[atm_idx], "WAIT (Need BOS/MA) | Watch ")

    if against:
        base["play_text"] = f"CAUTION (Flow Against) | Shares or Wait ({dte_label})"
        return base

    prefix = "" if (bos_ok and ma_ok) else "EARLY: "
    conv = " (High Conv.)" if (bos_ok and ma_ok and aligned and confluence_count >= 2) else ""

    def debit_spread_result(note_prefix: str = "", note_suffix: str = "") -> dict:
        long_row = df_opt.iloc[atm_idx]
        long_strike = float(long_row["strike"])
        target_short = current_price * (1.05 if is_bull else 0.95)
        candidates = df_opt[df_opt["strike"] > long_strike] if is_bull else df_opt[df_opt["strike"] < long_strike]
        if candidates.empty:
            return populate_single(df_opt.iloc[max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)], f"{note_prefix}{prefix}Buy ", f"{conv}{note_suffix}")
        short_row = candidates.iloc[(candidates["strike"] - target_short).abs().argsort()[:1]].iloc[0]

        short_strike = float(short_row["strike"])
        width = abs(short_strike - long_strike)
        debit = max(0.01, _mid_price(long_row) - _mid_price(short_row))
        max_profit = max(0.0, width - debit)
        be = long_strike + debit if is_bull else long_strike - debit
        be_pct = ((be - current_price) / current_price) * 100.0 if current_price > 0 else 0.0

        ls, _ = _spread_info(long_row)
        ss, _ = _spread_info(short_row)
        valid_sprds = [s for s in (ls, ss) if s is not None]
        worst_sprd = max(valid_sprds) if valid_sprds else None
        sprd_lbl = f"MaxSprd {worst_sprd:.1f}%{' [Wide Sprd!]' if worst_sprd > MAX_SPREAD_PCT else ''}" if worst_sprd is not None else "Sprd N/A"

        l_oi = int(0 if pd.isna(long_row.get("openInterest", 0)) else long_row.get("openInterest", 0))
        s_oi = int(0 if pd.isna(short_row.get("openInterest", 0)) else short_row.get("openInterest", 0))
        l_vol = int(0 if pd.isna(long_row.get("volume", 0)) else long_row.get("volume", 0))
        min_oi = min(l_oi, s_oi)
        oi_flag = " [Low OI!]" if min_oi < MIN_OPEN_INTEREST else ""

        l_iv = float(long_row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        s_iv = float(short_row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        gl = bs_greeks(current_price, long_strike, T, l_iv, opt_type)
        gs = bs_greeks(current_price, short_strike, T, s_iv, opt_type)
        net_g = {k: gl[k] - gs[k] for k in gl}

        base.update({
            "play_text": (
                f"{note_prefix}{prefix}Buy {expiry} {_fmt_strike(long_strike)}{opt_char} / "
                f"Sell {_fmt_strike(short_strike)}{opt_char} @ ${debit:.2f} "
                f"(${debit * 100:.0f}/ct, Max +${max_profit * 100:.0f}) | "
                f"BE {_fmt_strike(be)} ({be_pct:+.1f}%) | MinOI {min_oi}{oi_flag} | "
                f"{sprd_lbl} | {_fmt_greeks(net_g)} | {actual_dte} DTE{conv}{note_suffix}"
            ),
            "be_pct": round(be_pct, 2),
            "oi": min_oi,
            "vol_oi_ratio": _vol_oi_label(l_vol, max(l_oi, 1)),
            "spread_pct": round(worst_sprd, 1) if worst_sprd is not None else None,
            "delta": round(net_g["delta"], 2),
            "theta": round(net_g["theta"], 2),
            "vega": round(net_g["vega"], 2),
            "edge_check": _edge_check_label(be_pct, exp_pct),
        })
        return base

    if iv_rank is not None and iv_rank >= 70.0:
        return debit_spread_result(note_suffix=" [Rich IVR]")

    if iv is None or iv < 20.0:
        idx = max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)
        return populate_single(df_opt.iloc[idx], f"{prefix}Buy ", conv)
    if iv < 40.0:
        if aligned or (iv_rank is not None and iv_rank < 30.0):
            idx = max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)
            return populate_single(df_opt.iloc[idx], f"{prefix}Buy ", conv)
        return debit_spread_result()
    if iv < 60.0:
        return debit_spread_result(note_suffix=" [Cap IV]")
    return debit_spread_result(note_prefix=f"High IV ({iv:.0f}%): Shares or ")


def compute_score(s: dict) -> int:
    score = 0
    is_bull = "BULLISH" in s["signal"]

    if s["bos_confirm"].startswith("CONFIRMED"):
        score += 15
    if "(YES)" in s["ma_confirm"]:
        score += 10
    if s.get("confluence_count", 1) >= 2:
        score += 5
    if "(Yes)" in s.get("wick_confirm", ""):
        score += 5

    if "ALIGNED" in s["options_flow"]:
        score += 12
    elif "MIXED" in s["options_flow"]:
        score += 5
    skew = s.get("iv_skew")
    if skew is not None:
        if (is_bull and skew <= 0) or (not is_bull and skew >= 2.0):
            score += 8
        elif (is_bull and skew <= 3.0) or (not is_bull and skew >= 0):
            score += 4

    ivr_str = s.get("iv_rank", "")
    if "CHEAP" in ivr_str:
        score += 5
    elif "RICH" in ivr_str:
        score -= 5

    if "UNUSUAL FLOW!" in s.get("vol_oi_ratio", ""):
        score += 4

    rs_str = s.get("rs_vs_spy", "")
    if (is_bull and "Leader" in rs_str) or ((not is_bull) and "Weak" in rs_str):
        score += 5

    mkt_dir = "BULLISH" if is_bull else "BEARISH"
    if mkt_dir in s.get("mkt_trend", ""):
        score += 8
    sec = s.get("sector_trend", "")
    if mkt_dir in sec:
        score += 7
    elif "N/A" in sec:
        score += 3

    oi = s.get("oi")
    sprd = s.get("spread_pct")
    if oi is not None and oi >= MIN_OPEN_INTEREST:
        score += 10
    if sprd is not None and sprd <= MAX_SPREAD_PCT:
        score += 10
    elif sprd is not None and sprd <= 15.0:
        score += 4

    if not s.get("earn_in_dte", False):
        score += 7
    if s.get("edge_check") == "Realistic":
        score += 5
    elif s.get("edge_check") == "Fair":
        score += 2

    rr = s.get("rr_ratio")
    if rr is not None:
        if rr >= 2.0:
            score += 5
        elif rr < 1.0:
            score -= 5

    bt = s.get("hist_win_rate", "")
    m = re.search(r"(\d+)%\s*Win", bt)
    if m and int(m.group(1)) >= 65:
        score += 3

    if s.get("sr_check", "").startswith("WALL!"):
        score -= 10

    return max(0, min(100, score))


def backtest_divergence(df: pd.DataFrame, timeframe: str, direction: str) -> str:
    if len(df) < max(RSI_PERIOD, MA_SLOW) + PIVOT_LEFT + PIVOT_RIGHT + 20:
        return "N/A (Low Data)"

    fwd_bars = BACKTEST_FWD_BARS.get(timeframe, 10)
    df_bt = df.copy()
    df_bt["RSI"] = wilder_rsi(df_bt["Close"], RSI_PERIOD)
    df_bt = df_bt.dropna(subset=["RSI"]).reset_index(drop=True)

    mode = "high" if direction == "bear" else "low"
    col = "High" if direction == "bear" else "Low"
    pivots = find_pivots(df_bt[col], PIVOT_LEFT, PIVOT_RIGHT, mode=mode)

    moves = []
    max_entry_idx = len(df_bt) - 1 - fwd_bars
    for i in range(1, len(pivots)):
        p1, p2 = pivots[i - 1], pivots[i]
        entry_idx = p2 + PIVOT_RIGHT
        if (p2 - p1 > LOOKBACK_BARS) or (entry_idx > max_entry_idx):
            continue
        price1, price2 = float(df_bt.loc[p1, col]), float(df_bt.loc[p2, col])
        rsi1, rsi2 = float(df_bt.loc[p1, "RSI"]), float(df_bt.loc[p2, "RSI"])
        is_div = (
            (price2 > price1 and (rsi1 - rsi2) >= MIN_RSI_GAP and rsi1 >= OVERBOUGHT_RSI)
            if direction == "bear"
            else (price2 < price1 and (rsi2 - rsi1) >= MIN_RSI_GAP and rsi1 <= OVERSOLD_RSI)
        )
        if is_div:
            entry_px, exit_px = float(df_bt.loc[entry_idx, "Close"]), float(df_bt.loc[entry_idx + fwd_bars, "Close"])
            if entry_px > 0:
                raw_pct = ((exit_px - entry_px) / entry_px) * 100.0
                moves.append(-raw_pct if direction == "bear" else raw_pct)

    if len(moves) < MIN_BACKTEST_SAMPLES:
        return f"Low Sample (n={len(moves)})"

    wins = sum(1 for m in moves if m > 0)
    win_rate = (wins / len(moves)) * 100.0
    avg_move = sum(moves) / len(moves)
    return f"{win_rate:.0f}% Win (n={len(moves)}, Avg {avg_move:+.1f}%)"


def format_age_label(days_ago: float, timeframe: str) -> str:
    return f"{days_ago / 7.0:.1f}w ago" if timeframe == "1W" else f"{days_ago:.1f}d ago"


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

    for direction, sig_label, mode, col in [
        ("bear", "BEARISH (SHORT)", "high", "High"),
        ("bull", "BULLISH (LONG)", "low", "Low"),
    ]:
        pivots = find_pivots(df[col], PIVOT_LEFT, PIVOT_RIGHT, mode=mode)
        for idx in range(len(pivots) - 1, max(0, len(pivots) - 3), -1):
            p1, p2 = pivots[idx - 1], pivots[idx]
            p2_time = pd.Timestamp(df.loc[p2, time_col])
            days_ago = (current_time - p2_time).total_seconds() / 86400.0
            if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= max_days):
                price1, price2 = float(df.loc[p1, col]), float(df.loc[p2, col])
                rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
                if direction == "bear":
                    ok = price2 > price1 and (rsi1 - rsi2) >= MIN_RSI_GAP and rsi1 >= OVERBOUGHT_RSI and ((not REQUIRE_TURN_BACK) or current_rsi < rsi2)
                else:
                    ok = price2 < price1 and (rsi2 - rsi1) >= MIN_RSI_GAP and rsi1 <= OVERSOLD_RSI and ((not REQUIRE_TURN_BACK) or current_rsi > rsi2)

                if ok:
                    opt_info = get_options_projection(ticker, current_price, direction)
                    pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": sig_label,
                        "direction": direction,
                        "bos_confirm": bos_confirmation_label(df, p1, p2, current_price, direction),
                        "wick_confirm": wick_confirmation_label(df, direction, p1=p1, p2=p2),
                        "vol_confirm": vol_confirmation_label(df, p1, p2, last_idx),
                        "opt_info": opt_info,
                        "options_flow": opt_info["flow_str"],
                        "iv_pct": opt_info["iv_pct"],
                        "iv_skew": opt_info["iv_skew"],
                        "hist_win_rate": backtest_divergence(df, timeframe, direction),
                        "ma_confirm": ma_confirmation_label(current_price, current_ma5, current_ma9, direction),
                        "pct_from_p2": f"{pct_from_p2:+.2f}%",
                        "pivot_1_time": str(df.loc[p1, time_col])[:16],
                        "pivot_2_time": str(df.loc[p2, time_col])[:16],
                        "pivot_2_price": round(price2, 2),
                        "pivot_2_rsi": round(rsi2, 2),
                        "current_price": round(current_price, 2),
                        "current_rsi": round(current_rsi, 2),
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
        s["mtf_confluence"] = f"{len(tfs)}TF ({'+'.join(tfs)})" if len(tfs) > 1 else "1TF"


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
    msg["Subject"], msg["From"], msg["To"] = subject, user, to_addr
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

    mkt_trend = get_market_trend()
    quote_status = get_quote_status()
    print(f"Market Trend: {mkt_trend} | Quote Status: {quote_status}\n")

    for i, ticker in enumerate(TICKERS):
        if i > 0:
            time.sleep(REQUEST_SLEEP_SEC)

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
                _daily_df_cache[ticker] = df_1d
                all_signals.extend(check_divergences(ticker, "1D", df_1d))
                all_signals.extend(check_divergences(ticker, "1W", resample_ohlcv(df_1d, "W-FRI")))
        except Exception as e:
            print(f"DOWNLOAD ERROR ({ticker} 1D/1W): {e}")

    add_mtf_confluence(all_signals)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    filtered_signals = []
    for s in all_signals:
        df_1d = _daily_df_cache.get(s["ticker"])
        ivr_num, ivr_lbl = get_iv_rank_proxy(df_1d, s["iv_pct"])
        s["iv_rank"] = ivr_lbl

        _, rs_lbl = get_rs_vs_spy(df_1d, s["direction"])
        s["rs_vs_spy"] = rs_lbl

        opt_res = suggest_option_play(
            ticker=s["ticker"],
            current_price=s["current_price"],
            timeframe=s["timeframe"],
            signal=s["signal"],
            bos_confirm=s["bos_confirm"],
            ma_confirm=s["ma_confirm"],
            opt_info=s["opt_info"],
            confluence_count=s.get("confluence_count", 1),
            iv_rank=ivr_num,
        )
        s["best_option_play"] = opt_res["play_text"]
        s["be_pct"] = opt_res["be_pct"]
        s["oi"] = opt_res["oi"]
        s["vol_oi_ratio"] = opt_res["vol_oi_ratio"]
        s["spread_pct"] = opt_res["spread_pct"]
        s["delta"] = opt_res["delta"]
        s["theta"] = opt_res["theta"]
        s["vega"] = opt_res["vega"]
        s["edge_check"] = opt_res["edge_check"]

        if HIDE_ILLIQUID_PLAYS and ("Wide Sprd!" in s["best_option_play"] or "Low OI!" in s["best_option_play"]):
            continue

        sr_lbl, nearest_sr = get_sr_context(df_1d, s["current_price"], s["direction"], s["be_pct"])
        s["sr_check"] = sr_lbl

        lvl = compute_trade_levels(
            s["current_price"],
            s["pivot_2_price"],
            s["direction"],
            df_1d,
            nearest_sr,
            s["opt_info"].get("exp_pct"),
            opt_res["dte"],
            s["iv_pct"],
        )
        s.update(lvl)

        earn_str, earn_in_dte = get_earnings_info(s["ticker"], s["current_price"], opt_res["dte"])
        s["earnings_info"] = earn_str
        s["earn_in_dte"] = earn_in_dte
        s["mkt_trend"] = mkt_trend
        s["sector_trend"] = get_sector_trend(s["ticker"])
        s["quote_status"] = quote_status
        s["score"] = compute_score(s)
        s["scanned_at"] = now_utc

        sig_id = f"{s['ticker']}_{s['timeframe']}_{s['signal']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
        s["is_new"] = sig_id not in seen
        filtered_signals.append(s)
        if s["is_new"]:
            new_signals.append(s)
            seen.add(sig_id)

    cols = [
        "score", "ticker", "timeframe", "signal", "mtf_confluence",
        "bos_confirm", "ma_confirm", "wick_confirm", "sr_check", "vol_confirm",
        "iv_rank", "rs_vs_spy",
        "stop_loss", "target_1", "t1_prob", "target_2", "t2_prob", "target_3", "t3_prob", "rr_ratio",
        "vol_oi_ratio", "options_flow", "best_option_play", "edge_check", "earnings_info", "hist_win_rate",
        "mkt_trend", "sector_trend", "pct_from_p2", "age_label",
        "iv_pct", "iv_skew", "be_pct", "oi", "spread_pct",
        "delta", "theta", "vega", "current_price", "current_rsi",
        "quote_status", "scanned_at", "is_new",
    ]
    if filtered_signals:
        df_out = pd.DataFrame(filtered_signals).sort_values(
            by=["score", "confluence_count"], ascending=[False, False]
        )[cols]
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(filtered_signals)} liquid divergence(s) ({len(new_signals)} new) — sorted by Score:\n")
        print(
            df_out[
                ["score", "ticker", "timeframe", "signal", "target_1", "t1_prob", "target_2", "t2_prob", "target_3", "t3_prob", "rr_ratio", "is_new"]
            ].head(20).to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print("No qualifying liquid RSI divergences found.")

    if new_signals:
        new_signals.sort(key=lambda x: (-x["score"], -x["confluence_count"]))
        lines = [
            f"RSI Multi-TF Scanner v3 ({now_utc}) — Quote Status: {quote_status}",
            f"Market Trend: {mkt_trend}\n",
        ]
        for s in new_signals:
            lines.append(
                f"[{s['score']}] {s['ticker']} ({s['timeframe']}) {s['signal']} [{s['mtf_confluence']}] | "
                f"IVR: {s['iv_rank']} | RS: {s['rs_vs_spy']} | "
                f"SL ${s['stop_loss']} | T1 ${s['target_1']} ({s['t1_prob']}) | "
                f"T2 ${s['target_2']} ({s['t2_prob']}) | T3 ${s['target_3']} ({s['t3_prob']}) | "
                f"R:R: {s['rr_ratio']} | Vol/OI: {s['vol_oi_ratio']} | "
                f"Play: {s['best_option_play']} ({s['age_label']})"
            )
        send_email(
            subject=f"RSI v3 Alert: {len(new_signals)} New Liquid Setup(s) (Top Score {new_signals[0]['score']})",
            body="\n".join(lines),
        )
        save_seen(seen)
    else:
        print("EMAIL DEBUG: 0 new signals this run — no email sent.")


if __name__ == "__main__":
    main()
