import json
import math
import os
import re
import smtplib
from collections import defaultdict
from datetime import date, datetime, timezone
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

# Maps individual stocks to their SPDR Sector ETF for rotation/headwind checks
SECTOR_NAMES = {
    "XLK": "Tech",
    "XLF": "Fin",
    "XLV": "Health",
    "XLE": "Energy",
    "XLY": "ConsDisc",
    "XLP": "Staples",
    "XLI": "Indus",
    "XLB": "Matls",
    "XLC": "Comm",
    "XLRE": "REIT",
}

TICKER_SECTOR = {
    # Tech (XLK)
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "INTC": "XLK", "NOW": "XLK",
    "AMD": "XLK", "SNDK": "XLK", "MU": "XLK", "ORCL": "XLK", "PLTR": "XLK",
    "CRM": "XLK", "SNOW": "XLK", "ACN": "XLK", "IBM": "XLK", "ADBE": "XLK",
    "NBIS": "XLK", "CRWV": "XLK",
    # Comm Services (XLC)
    "META": "XLC", "NFLX": "XLC", "GOOGL": "XLC", "TTD": "XLC", "RBLX": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY", "NKE": "XLY", "HD": "XLY", "MCD": "XLY", "POOL": "XLY",
    "LULU": "XLY", "BABA": "XLY",
    # Consumer Staples (XLP)
    "TGT": "XLP", "CAG": "XLP", "KHC": "XLP", "CLX": "XLP", "PEP": "XLP",
    "CELH": "XLP", "WMT": "XLP", "DEO": "XLP", "MO": "XLP", "COST": "XLP",
    # Healthcare (XLV)
    "UNH": "XLV", "PFE": "XLV", "MRK": "XLV", "NVO": "XLV",
    # Financials (XLF)
    "JPM": "XLF", "C": "XLF", "RKT": "XLF", "REFI": "XLF",
    # Energy (XLE)
    "NOG": "XLE", "CVX": "XLE",
    # Industrials (XLI)
    "RKLB": "XLI", "FDX": "XLI", "BA": "XLI", "LMT": "XLI", "DE": "XLI", "BE": "XLI",
    # Real Estate (XLRE)
    "IIPR": "XLRE",
}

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
MAX_DAYS_AFTER_P2 = 10.0   # For 15M, 30M, 1H, 2H, 4H, 1D
MAX_WEEKS_AFTER_P2 = 10.0  # For 1W (10 weeks = 70 calendar days)

# Risk-free rate assumption for Black-Scholes Greeks
RISK_FREE_RATE = 0.04

# Liquidity thresholds
MAX_SPREAD_PCT = 10.0
MIN_OPEN_INTEREST = 100

# How many bars forward to measure each historical divergence's outcome
BACKTEST_FWD_BARS = {
    "15M": 16,  # ~4 hours forward
    "30M": 12,  # ~6 hours forward
    "45M": 12,  # ~9 hours forward
    "1H":  12,  # ~12 trading hours forward
    "2H":  10,  # ~2-3 trading days forward
    "4H":  10,  # ~5 trading days forward
    "1D":  10,  # ~2 weeks forward
    "1W":  8,   # ~2 months forward
}

# Target Days To Expiration (DTE) mapped to each timeframe
TF_TARGET_DTE = {
    "15M": 5,
    "30M": 7,
    "45M": 10,
    "1H": 17,
    "2H": 25,
    "4H": 38,
    "1D": 52,
    "1W": 120,
}

TF_DTE_LABEL = {
    "15M": "3-7 DTE",
    "30M": "5-10 DTE",
    "45M": "7-14 DTE",
    "1H": "14-21 DTE",
    "2H": "21-30 DTE",
    "4H": "30-45 DTE",
    "1D": "45-60 DTE",
    "1W": "90-180 DTE",
}

NO_EARNINGS_TICKERS = {
    "QQQ", "IWM", "SPY", "XLE", "XLF", "TLT", "DIA", "REMX", "GLD", "SLV",
    "USO", "SPCX", "HYG", "JNK", "BTC-USD", "ETH-USD", "SOL-USD", "^VIX", "DX-Y.NYB",
}

OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"
TF_ORDER = {"15M": 0, "30M": 1, "1H": 2, "2H": 3, "4H": 4, "1D": 5, "1W": 6}

_options_cache: dict[str, str] = {}
_chain_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
_expiries_cache: dict[str, tuple[str, ...]] = {}
_earnings_date_cache: dict[str, date | None] = {}
_earnings_info_cache: dict[tuple[str, int], str] = {}
_sector_trend_cache: dict[str, str] = {}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(
    S: float,
    K: float,
    T: float,
    iv: float,
    opt_type: str = "call",
    r: float = RISK_FREE_RATE,
) -> dict[str, float]:
    """Calculates Black-Scholes delta, gamma, theta (per day), and vega (per 1% IV move)."""
    if S <= 0 or K <= 0 or T <= 0 or iv <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * iv * iv) * T) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    pdf_d1 = _norm_pdf(d1)

    gamma = pdf_d1 / (S * iv * sqrt_t)
    vega = (S * pdf_d1 * sqrt_t) / 100.0  # per 1% move in IV

    if opt_type == "call":
        delta = _norm_cdf(d1)
        theta = (-(S * pdf_d1 * iv) / (2.0 * sqrt_t) - r * K * math.exp(-r * T) * _norm_cdf(d2)) / 365.0
    else:
        delta = _norm_cdf(d1) - 1.0
        theta = (-(S * pdf_d1 * iv) / (2.0 * sqrt_t) + r * K * math.exp(-r * T) * _norm_cdf(-d2)) / 365.0

    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def _fmt_greeks(g: dict[str, float]) -> str:
    return f"Δ {g['delta']:.2f} / Θ {g['theta']:+.2f} / ν {g['vega']:.2f}"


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


def get_market_trend() -> str:
    """Checks SPY daily close vs 5MA and 9MA once per scan."""
    try:
        df_spy = yf.download("SPY", period="2mo", interval="1d", progress=False, auto_adjust=False)
        if df_spy.empty or len(df_spy) < MA_SLOW + 1:
            return "UNKNOWN"
        df_spy = normalize_df(df_spy)
        close = df_spy["Close"]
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
    """Checks the ticker's mapped SPDR sector ETF vs its 5MA and 9MA (cached once per sector ETF)."""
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


def _get_expiries(ticker: str) -> tuple[str, ...]:
    if ticker in _expiries_cache:
        return _expiries_cache[ticker]
    try:
        exps = yf.Ticker(ticker).options or ()
    except Exception:
        exps = ()
    _expiries_cache[ticker] = exps
    return exps


def _get_chain(ticker: str, expiry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = (ticker, expiry)
    if key in _chain_cache:
        return _chain_cache[key]
    try:
        ch = yf.Ticker(ticker).option_chain(expiry)
        res = (ch.calls.copy(), ch.puts.copy())
    except Exception:
        res = (pd.DataFrame(), pd.DataFrame())
    _chain_cache[key] = res
    return res


def _mid_price(row: pd.Series) -> float:
    bid = float(row.get("bid", 0.0) or 0.0)
    ask = float(row.get("ask", 0.0) or 0.0)
    last = float(row.get("lastPrice", 0.0) or 0.0)
    if bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return last


def _spread_info(row: pd.Series) -> tuple[float | None, str]:
    """Returns (spread_pct, formatted_label) to check option liquidity."""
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


def _oi_vol_info(row: pd.Series) -> str:
    """Formats open interest and volume on a specific option strike."""
    oi_raw = row.get("openInterest", 0)
    vol_raw = row.get("volume", 0)
    oi = int(0 if pd.isna(oi_raw) else oi_raw)
    vol = int(0 if pd.isna(vol_raw) else vol_raw)
    flag = " [Low OI!]" if oi < MIN_OPEN_INTEREST else ""
    return f"OI {oi} / Vol {vol}{flag}"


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


def get_earnings_info(ticker: str, current_price: float, contract_dte: int) -> str:
    """Returns next earnings date, days away, ATM implied move on post-earnings expiry, and DTE collision flag."""
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return "N/A (ETF/Crypto)"

    cache_key = (ticker, contract_dte)
    if cache_key in _earnings_info_cache:
        return _earnings_info_cache[cache_key]

    earn_dt = _get_next_earnings_date(ticker)
    if earn_dt is None:
        _earnings_info_cache[cache_key] = "N/A"
        return "N/A"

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
    _earnings_info_cache[cache_key] = summary
    return summary


def get_options_projection(ticker: str, current_price: float, direction: str) -> str:
    """Pulls nearest-expiry major call/put strikes, ATM expected move, IV, IV Skew, and flow alignment."""
    cache_key = f"{ticker}_{direction}"
    if cache_key in _options_cache:
        return _options_cache[cache_key]

    expiries = _get_expiries(ticker)
    if not expiries:
        _options_cache[cache_key] = "N/A (No Options)"
        return _options_cache[cache_key]

    calls, puts = _get_chain(ticker, expiries[0])
    if calls.empty or puts.empty:
        _options_cache[cache_key] = "N/A"
        return _options_cache[cache_key]

    try:
        calls["volume"] = calls["volume"].fillna(0)
        puts["volume"] = puts["volume"].fillna(0)

        call_vol = calls["volume"].sum()
        put_vol = puts["volume"].sum()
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
        iv_skew = put_iv - call_iv  # Positive = puts priced higher than calls (bearish hedge/fear)

        exp_move = _mid_price(atm_call) + _mid_price(atm_put)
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
            f"{align} | IV {atm_iv:.1f}% (Skew {iv_skew:+.1f}%) | Exp ±${exp_move:.2f} (±{exp_pct:.1f}%) | "
            f"P/C Vol {pc_vol:.2f} | C:{_fmt_strike(top_call_strike)} / P:{_fmt_strike(top_put_strike)}"
        )
        _options_cache[cache_key] = summary
        return summary
    except Exception:
        _options_cache[cache_key] = "N/A"
        return _options_cache[cache_key]


def _pick_expiry_for_dte(expiries: tuple[str, ...], target_dte: int) -> tuple[str, int]:
    """Returns (expiry_date_str, actual_dte) closest to target_dte."""
    today = datetime.now(timezone.utc).date()
    best_exp = expiries[0]
    best_dte = max(0, (datetime.strptime(best_exp, "%Y-%m-%d").date() - today).days)
    best_diff = abs(best_dte - target_dte)

    for exp in expiries[1:]:
        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
        if dte < 1:
            continue
        diff = abs(dte - target_dte)
        if diff < best_diff:
            best_diff = diff
            best_exp = exp
            best_dte = dte
    return best_exp, best_dte


def _fmt_breakeven(strike: float, premium: float, current_price: float, is_bull: bool) -> str:
    be = strike + premium if is_bull else strike - premium
    pct = ((be - current_price) / current_price) * 100.0 if current_price > 0 else 0.0
    return f"BE {_fmt_strike(be)} ({pct:+.1f}%)"


def suggest_option_play(
    ticker: str,
    current_price: float,
    timeframe: str,
    signal: str,
    bos_confirm: str,
    ma_confirm: str,
    options_flow: str,
    confluence_count: int = 1,
) -> tuple[str, int]:
    """Returns (best_option_play_text, actual_dte) with strike, cost, BE%, OI/Vol, Sprd%, and Greeks."""
    target_dte = TF_TARGET_DTE.get(timeframe, 38)
    if "N/A (No Options)" in options_flow or options_flow == "N/A":
        return "SPOT / SHARES ONLY (No Options)", target_dte

    expiries = _get_expiries(ticker)
    if not expiries:
        return "SPOT / SHARES ONLY (No Options)", target_dte

    is_bull = "BULLISH" in signal
    opt_char = "C" if is_bull else "P"
    opt_type = "call" if is_bull else "put"
    dte_label = TF_DTE_LABEL.get(timeframe, "30-45 DTE")
    expiry, actual_dte = _pick_expiry_for_dte(expiries, target_dte)
    T = max(actual_dte, 1) / 365.0

    iv_match = re.search(r"IV\s+([\d.]+)%", options_flow)
    iv = float(iv_match.group(1)) if iv_match else None

    bos_ok = bos_confirm.startswith("CONFIRMED")
    ma_ok = "(YES)" in ma_confirm
    aligned = "ALIGNED" in options_flow
    against = "AGAINST" in options_flow

    calls, puts = _get_chain(ticker, expiry)
    df_opt = calls if is_bull else puts
    if df_opt.empty:
        return f"{opt_type.title()} ({expiry}, {actual_dte} DTE) — chain unavailable", actual_dte

    df_opt = df_opt.sort_values("strike").reset_index(drop=True)
    atm_idx = int((df_opt["strike"] - current_price).abs().idxmin())

    # 1. Not confirmed yet -> give target contract to watch with full mechanics
    if not bos_ok and not ma_ok:
        atm_row = df_opt.iloc[atm_idx]
        atm_strike = float(atm_row["strike"])
        atm_px = _mid_price(atm_row)
        atm_iv = float(atm_row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        g_str = _fmt_greeks(bs_greeks(current_price, atm_strike, T, atm_iv, opt_type))
        _, sprd_lbl = _spread_info(atm_row)
        oi_lbl = _oi_vol_info(atm_row)
        be_lbl = _fmt_breakeven(atm_strike, atm_px, current_price, is_bull)
        return (
            f"WAIT (Need BOS/MA) | Watch {expiry} {_fmt_strike(atm_strike)}{opt_char} "
            f"@ ${atm_px:.2f} (${atm_px * 100:.0f}/ct) | {be_lbl} | {oi_lbl} | {sprd_lbl} | {g_str} | {actual_dte} DTE",
            actual_dte,
        )

    # 2. Options flow is actively fighting the divergence
    if against:
        return f"CAUTION (Flow Against) | Shares or Wait ({dte_label})", actual_dte

    prefix = "" if (bos_ok and ma_ok) else "EARLY: "
    conv = " (High Conv.)" if (bos_ok and ma_ok and aligned and confluence_count >= 2) else ""

    def single_itm_text() -> str:
        idx = max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)
        row = df_opt.iloc[idx]
        strike = float(row["strike"])
        px = _mid_price(row)
        leg_iv = float(row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        g_str = _fmt_greeks(bs_greeks(current_price, strike, T, leg_iv, opt_type))
        _, sprd_lbl = _spread_info(row)
        oi_lbl = _oi_vol_info(row)
        be_lbl = _fmt_breakeven(strike, px, current_price, is_bull)
        return (
            f"{prefix}Buy {expiry} {_fmt_strike(strike)}{opt_char} "
            f"@ ${px:.2f} (${px * 100:.0f}/ct) | {be_lbl} | {oi_lbl} | {sprd_lbl} | {g_str} | {actual_dte} DTE{conv}"
        )

    def debit_spread_text() -> str:
        long_row = df_opt.iloc[atm_idx]
        long_strike = float(long_row["strike"])
        target_short = current_price * (1.05 if is_bull else 0.95)
        if is_bull:
            candidates = df_opt[df_opt["strike"] > long_strike]
            if candidates.empty:
                return single_itm_text()
            short_row = candidates.iloc[(candidates["strike"] - target_short).abs().argsort()[:1]].iloc[0]
        else:
            candidates = df_opt[df_opt["strike"] < long_strike]
            if candidates.empty:
                return single_itm_text()
            short_row = candidates.iloc[(candidates["strike"] - target_short).abs().argsort()[:1]].iloc[0]

        short_strike = float(short_row["strike"])
        width = abs(short_strike - long_strike)
        debit = max(0.01, _mid_price(long_row) - _mid_price(short_row))
        max_profit = max(0.0, width - debit)
        be_lbl = _fmt_breakeven(long_strike, debit, current_price, is_bull)

        long_sprd, _ = _spread_info(long_row)
        short_sprd, _ = _spread_info(short_row)
        valid_sprds = [s for s in (long_sprd, short_sprd) if s is not None]
        if valid_sprds:
            worst_sprd = max(valid_sprds)
            flag = " [Wide Sprd!]" if worst_sprd > MAX_SPREAD_PCT else ""
            sprd_lbl = f"MaxSprd {worst_sprd:.1f}%{flag}"
        else:
            sprd_lbl = "Sprd N/A"

        long_oi = int(0 if pd.isna(long_row.get("openInterest", 0)) else long_row.get("openInterest", 0))
        short_oi = int(0 if pd.isna(short_row.get("openInterest", 0)) else short_row.get("openInterest", 0))
        min_oi = min(long_oi, short_oi)
        oi_flag = " [Low OI!]" if min_oi < MIN_OPEN_INTEREST else ""
        oi_lbl = f"MinOI {min_oi}{oi_flag}"

        long_iv = float(long_row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        short_iv = float(short_row.get("impliedVolatility", 0.0) or 0.0) or ((iv or 0.0) / 100.0)
        g_long = bs_greeks(current_price, long_strike, T, long_iv, opt_type)
        g_short = bs_greeks(current_price, short_strike, T, short_iv, opt_type)
        net_g = {k: g_long[k] - g_short[k] for k in g_long}
        g_str = _fmt_greeks(net_g)

        return (
            f"{prefix}Buy {expiry} {_fmt_strike(long_strike)}{opt_char} / "
            f"Sell {_fmt_strike(short_strike)}{opt_char} @ ${debit:.2f} "
            f"(${debit * 100:.0f}/ct, Max +${max_profit * 100:.0f}) | {be_lbl} | {oi_lbl} | {sprd_lbl} | {g_str} | {actual_dte} DTE{conv}"
        )

    if iv is None or iv < 20.0:
        return single_itm_text(), actual_dte
    if iv < 40.0:
        return (single_itm_text() if aligned else debit_spread_text()), actual_dte
    if iv < 60.0:
        return f"{debit_spread_text()} [Cap IV]", actual_dte
    return f"High IV ({iv:.0f}%): Shares or {debit_spread_text()}", actual_dte


def backtest_divergence(df: pd.DataFrame, timeframe: str, direction: str) -> str:
    """Backtests past RSI divergences on the same ticker/timeframe and returns Win %, Avg Move %, and sample size."""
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

        if direction == "bear":
            is_div = (price2 > price1) and ((rsi1 - rsi2) >= MIN_RSI_GAP) and (rsi1 >= OVERBOUGHT_RSI)
        else:
            is_div = (price2 < price1) and ((rsi2 - rsi1) >= MIN_RSI_GAP) and (rsi1 <= OVERSOLD_RSI)

        if is_div:
            entry_price = float(df_bt.loc[entry_idx, "Close"])
            exit_price = float(df_bt.loc[entry_idx + fwd_bars, "Close"])
            if entry_price > 0:
                raw_pct = ((exit_price - entry_price) / entry_price) * 100.0
                signed_pct = -raw_pct if direction == "bear" else raw_pct
                moves.append(signed_pct)

    if not moves:
        return "N/A (n=0)"

    wins = sum(1 for m in moves if m > 0)
    win_rate = (wins / len(moves)) * 100.0
    avg_move = sum(moves) / len(moves)
    return f"{win_rate:.0f}% Win (n={len(moves)}, Avg {avg_move:+.1f}%)"


def format_age_label(days_ago: float, timeframe: str) -> str:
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

    # 1. BEARISH DIVERGENCE (SHORT SETUP)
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
                    "hist_win_rate": backtest_divergence(df, timeframe, "bear"),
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

    # 2. BULLISH DIVERGENCE (LONG SETUP)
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
                    "hist_win_rate": backtest_divergence(df, timeframe, "bull"),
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

    mkt_trend = get_market_trend()
    print(f"Market Trend: {mkt_trend}\n")

    for ticker in TICKERS:
        try:
            df_15m = yf.download(ticker, period="60d", interval="15m", progress=False, auto_adjust=False)
            if not df_15m.empty:
                df_15m = normalize_df(df_15m)
                all_signals.extend(check_divergences(ticker, "15M", df_15m))
        except Exception as e:
            print(f"DOWNLOAD ERROR ({ticker} 15M): {e}")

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
        play_text, contract_dte = suggest_option_play(
            ticker=s["ticker"],
            current_price=s["current_price"],
            timeframe=s["timeframe"],
            signal=s["signal"],
            bos_confirm=s["bos_confirm"],
            ma_confirm=s["ma_confirm"],
            options_flow=s["options_flow"],
            confluence_count=s.get("confluence_count", 1),
        )
        s["best_option_play"] = play_text
        s["earnings_info"] = get_earnings_info(s["ticker"], s["current_price"], contract_dte)
        s["mkt_trend"] = mkt_trend
        s["sector_trend"] = get_sector_trend(s["ticker"])
        s["scanned_at"] = now_utc
        sig_id = f"{s['ticker']}_{s['timeframe']}_{s['signal']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
        s["is_new"] = sig_id not in seen
        if s["is_new"]:
            new_signals.append(s)
            seen.add(sig_id)

    cols = [
        "ticker", "timeframe", "signal", "mtf_confluence",
        "bos_confirm", "vol_confirm", "options_flow", "best_option_play",
        "earnings_info", "hist_win_rate", "ma_confirm", "mkt_trend", "sector_trend",
        "pct_from_p2", "pivot_1_time", "pivot_1_price", "pivot_1_rsi", "pivot_2_time",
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
                ["ticker", "timeframe", "signal", "mtf_confluence", "bos_confirm", "options_flow", "best_option_play", "earnings_info", "hist_win_rate", "ma_confirm", "sector_trend", "pct_from_p2", "age_label", "is_new"]
            ].to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print(f"No RSI divergences (>= {OVERBOUGHT_RSI} / <= {OVERSOLD_RSI}) found within {int(MAX_DAYS_AFTER_P2)}d / {int(MAX_WEEKS_AFTER_P2)}w (1W).")

    if new_signals:
        new_signals.sort(key=lambda x: (x["days_ago"], -x["confluence_count"]))
        lines = [
            f"BALANCED RSI Divergence Setups ({now_utc}) — Max {int(MAX_DAYS_AFTER_P2)}d / {int(MAX_WEEKS_AFTER_P2)}w (1W)",
            f"Market Trend: {mkt_trend}\n",
        ]
        for s in new_signals:
            lines.append(
                f"- {s['ticker']} ({s['timeframe']}) {s['signal']} [{s['mtf_confluence']}] | "
                f"Sector: {s['sector_trend']} | BOS: {s['bos_confirm']} | Vol: {s['vol_confirm']} | "
                f"Opts: {s['options_flow']} | Play: {s['best_option_play']} | "
                f"Earn: {s['earnings_info']} | Hist: {s['hist_win_rate']} | "
                f"MA: {s['ma_confirm']} | Dist P2: {s['pct_from_p2']} | "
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
