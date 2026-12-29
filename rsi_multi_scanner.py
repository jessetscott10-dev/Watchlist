import json
import math
import os
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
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
PIVOT_LEFT = 2
PIVOT_RIGHT = 2
LOOKBACK_BARS = 60

OVERBOUGHT_RSI = 63.0
OVERSOLD_RSI = 37.0
MIN_RSI_GAP = 2.5
REQUIRE_TURN_BACK = True
INCLUDE_HIDDEN_DIV = True

DEBUG_MISS_TICKERS = {"SPCX"}

MA_FAST = 5
MA_SLOW = 9

MAX_DAYS_AFTER_P2 = 10.0
MAX_WEEKS_AFTER_P2 = 10.0

RISK_FREE_RATE = 0.04

# Multi-Bucket DTE Window (7 to 60 DTE)
MIN_DTE_FLOOR = 7
MAX_DTE_CAP = 60

DTE_BUCKETS = [
    ("SHORT_7_14", 7, 14, 10),
    ("SWING_15_45", 15, 44, 30),
    ("POS_45_60", 45, 60, 50),
]

# Stricter guardrails specifically for 7-14 DTE tactical trades
SHORT_MAX_SPREAD_PCT = 6.0
SHORT_MAX_NET_SLIPPAGE_PCT = 8.0
SHORT_MIN_OI = 200
SHORT_MIN_POP_PCT = 40.0
SHORT_REQUIRE_ACTIONABLE = True
SHORT_DROP_ILLIQUID = True               # Drop non-liquid 7-14 DTE rows instead of keeping dead picks

# Core Swing / Position Liquidity, Slippage & Strike Guardrails (15-60 DTE)
MAX_SPREAD_PCT = 10.0
MAX_NET_SPREAD_SLIPPAGE_PCT = 10.0
ACTIONABLE_MAX_SPREAD_PCT = 10.0
ACTIONABLE_OUTRIGHT_MAX_SPREAD_PCT = 8.0
ACTIONABLE_MAX_SLIP_PCT = 12.0
HARD_QUOTE_SCORE_CAP = 25

MAX_MONEYNESS_PCT = 5.0                  # Prevent deep ITM/OTM drift
MIN_OUTRIGHT_ABS_DELTA = 0.35
MAX_OUTRIGHT_ABS_DELTA = 0.72
MIN_DEBIT_PCT_WIDTH = 15.0               # Reject stub debit spreads
MAX_DEBIT_PCT_WIDTH = 65.0               # Reject overpriced debit spreads
MIN_DEBIT_RR_RATIO = 0.80                # Minimum max_profit / debit target

ACTIONABLE_MIN_WALL_DIST_PCT = 1.25      # Lowered from 2.0 to avoid blocking nearby breakouts
ACTIONABLE_MIN_SR_DIST_PCT = 0.75        # Lowered from 1.5 to avoid blocking round-number setups
ACTIONABLE_MIN_OPT_RR_T1 = 0.50
SWING_POS_MIN_OPT_RR_T2 = 0.50           # 15-60 DTE evaluated on T2 rather than minor pivot T1
MAX_DIST_TO_BOS_PCT = 3.0
OVEREXTENDED_SCORE_CAP = 35
COUNTER_MKT_INTRADAY_TFS = {"30M", "1H", "2H"}
COUNTER_MKT_PENALTY = 8                  # Intraday counter-trend penalty when SPY is trending

ACTIONABLE_MIN_RVOL = 0.75
LOW_RVOL_HARD_GATE = 0.70
LOW_RVOL_THRESHOLD = 0.50

# Skew-calibrated & volume-gated P/C volume flow rules
MIN_FLOW_TOTAL_VOL = 100                 # Below 100 combined near-ATM contracts -> FLOW_THIN
BULL_ALIGN_MAX_PC = 0.65                 # Account for structural equity call skew (median ~0.60)
BEAR_ALIGN_MIN_PC = 1.15
PC_CONFLICT_PENALTY = 6                  # Mild penalty (AGAINST tag)
HARD_FLOW_CONFLICT_BEAR_PC = 0.45        # Severe opposing call sweep on bear setup
HARD_FLOW_CONFLICT_BULL_PC = 1.60        # Severe opposing put sweep on bull setup
HARD_FLOW_CONFLICT_PENALTY = 15

# Trend / Volatility / Candle Quality Parameters
ADX_PERIOD = 14
ADX_CHOP_THRESHOLD = 18.0
ADX_TREND_THRESHOLD = 22.0
BBW_PERIOD = 20
BBW_LOOKBACK = 120
BBW_SQUEEZE_PCT = 20.0
BBW_EXPANDED_PCT = 80.0
VWAP_EXTENDED_PCT = 2.5
CANDLE_REJECT_LOC = 0.30

MIN_POP_PCT = 35.0
MIN_OPEN_INTEREST = 50
MIN_OPTION_MID = 0.05
INTRINSIC_TOL = 0.02
WALL_MAX_PCT_FROM_SPOT = 0.15
MAX_SKEW_LEG_SPREAD_PCT = 50.0
MIN_IV_PCT = 1.0
MAX_IV_PCT = 400.0
HARD_FILTER_SWING_DTE = True
PREFER_PRE_EARNINGS_EXP = True
SKIP_EARNINGS_IN_DTE = False
KEEP_BEST_TF_ONLY = True
MIN_EARN_BUFFER_DAYS = 7
MIN_IV_LOG_DAYS = 20
HIDE_ILLIQUID_PLAYS = False
FETCH_SHORT_INTEREST = True
REQUEST_SLEEP_SEC = 0.35
RETRY_SLEEP_SEC = 2.0

NO_EARNINGS_TICKERS = {
    "QQQ", "IWM", "SPY", "XLE", "XLF", "TLT", "DIA", "REMX", "GLD", "SLV",
    "USO", "SPCX", "HYG", "JNK", "BTC-USD", "ETH-USD", "SOL-USD", "^VIX", "DX-Y.NYB",
    "IBIT", "SMH",
}

NO_OPTIONS_TICKERS = {"^VIX", "DX-Y.NYB", "BTC-USD", "ETH-USD", "SOL-USD", "HYG", "JNK"}

# Restored original path so existing GitHub Actions workflows pick it up directly
OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"
IV_LOG_FILE = "iv_log.csv"
TF_ORDER = {"30M": 0, "1H": 1, "2H": 2, "4H": 3, "1D": 4, "1W": 5}

_flow_cache: dict[tuple[str, str], dict] = {}
_chain_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
_expiries_cache: dict[str, tuple[str, ...]] = {}
_calendar_cache: dict[str, dict[str, date | None]] = {}
_earnings_info_cache: dict[tuple[str, int], dict] = {}
_sector_trend_cache: dict[str, str] = {}
_daily_df_cache: dict[str, pd.DataFrame] = {}
_short_interest_cache: dict[str, float | None] = {}
_spy_ret_20d: float | None = None
_spy_daily_trend_dir: int = 0
_spy_intraday_vwap_pct: float | None = None
_spy_day_chg_pct: float | None = None
_iv_log_df: pd.DataFrame | None = None


# 1. EXPIRY SELECTION: Prefer 3rd-Friday monthly OPEX inside the DTE window
def is_third_friday(exp_str: str) -> bool:
    d = date.fromisoformat(exp_str)
    return d.weekday() == 4 and 15 <= d.day <= 21


def select_best_expiry(
    expiries: list[str] | tuple[str, ...],
    today: date,
    min_dte: int,
    max_dte: int,
    target_dte: int,
    prefer_monthly_bonus_days: int = 12,
    days_to_earnings: float | None = None,
    min_pre_earn_buf: int = 7,
) -> tuple[str | None, int | None]:
    """
    Fixes SWING_15_45 picking illiquid non-OPEX weeklies (e.g. Jan 29)
    over monthly OPEX (e.g. Jan 15 / Feb 19). Effective distance subtracts
    a bonus for 3rd-Friday OPEX expirations.
    """
    candidates = []
    for exp in expiries:
        dte = (date.fromisoformat(exp) - today).days
        if not (min_dte <= dte <= max_dte):
            continue
        is_monthly = is_third_friday(exp)
        eff_dist = abs(dte - target_dte) - (prefer_monthly_bonus_days if is_monthly else 0)
        pre_earn = (
            days_to_earnings is not None
            and not np.isnan(days_to_earnings)
            and (days_to_earnings - dte) >= min_pre_earn_buf
        )
        # Prefer pre-earnings expiration when possible, then lowest effective distance
        candidates.append((0 if pre_earn else 1, eff_dist, not is_monthly, exp, dte))
    if not candidates:
        return None, None
    candidates.sort()
    _, _, _, best_exp, best_dte = candidates[0]
    return best_exp, best_dte


# 2. NORMALIZED RVOL: Fixes 1W Tuesday (0.19-0.41), partial 4H, and 30M closing surge (2.78-8.48)
def calc_normalized_rvol(df: pd.DataFrame, timeframe: str, lookback_bars: int = 20) -> float:
    """
    df: OHLCV DataFrame with DatetimeIndex in US/Eastern (or UTC converted to ET) and 'Volume'.
    - 1W: Scales partial in-progress weekly bar volume by trading-day fraction (Mon=1..Fri=5).
    - 30M/1H/2H/4H: Compares current bar ONLY against prior bars from the SAME time-of-day slot.
    - 1D: Standard ratio against completed prior daily bars.
    """
    if df is None or len(df) < 10 or "Volume" not in df.columns:
        return np.nan
    work = df
    if work.index.tz is not None:
        work = work.tz_convert("America/New_York")
    else:
        work = work.copy()
        work.index = pd.to_datetime(work.index).tz_localize("UTC").tz_convert("America/New_York")

    vol = work["Volume"].astype(float)
    last_ts = work.index[-1]
    last_vol = float(vol.iloc[-1])

    if timeframe == "1W":
        # Mon=0 .. Fri=4 -> elapsed session days (1..5); weekend maps to 5
        weekday = last_ts.weekday()
        elapsed_frac = min(max(weekday + 1, 1), 5) / 5.0
        hist = vol.iloc[-(lookback_bars + 1):-1]
        base = float(hist[hist > 0].mean())
        if base <= 0 or np.isnan(base):
            return np.nan
        return round((last_vol / elapsed_frac) / base, 2)

    if timeframe in ("30M", "1H", "2H", "4H"):
        slot = (last_ts.hour, last_ts.minute)
        same_slot = vol.iloc[:-1][
            (work.index[:-1].hour == slot[0]) & (work.index[:-1].minute == slot[1])
        ]
        same_slot = same_slot[same_slot > 0].tail(lookback_bars)
        if len(same_slot) >= 5:
            return round(last_vol / float(same_slot.mean()), 2)

    hist = vol.iloc[-(lookback_bars + 1):-1]
    base = float(hist[hist > 0].mean())
    return round(last_vol / base, 2) if base > 0 else np.nan


# 3. DEBIT SPREAD LIQUIDITY: Separate true combo slippage from far-OTM short-leg % noise
def evaluate_spread_liquidity(
    long_bid: float,
    long_ask: float,
    long_oi: float,
    short_bid: float,
    short_ask: float,
    short_oi: float,
    min_short_mid: float = 0.50,
    min_short_to_long_ratio: float = 0.15,
    max_combo_slip_pct: float = 12.0,
    max_leg_dollar_width: float = 0.50,
) -> dict:
    """
    Returns whether a debit spread's short leg is worth keeping or should revert to OUTRIGHT,
    and judges liquidity using combo slippage + dollar width rather than raw short-leg %.
    """
    long_mid = (long_bid + long_ask) / 2.0
    short_mid = (short_bid + short_ask) / 2.0
    net_mid = max(long_mid - short_mid, 0.0)
    long_w = long_ask - long_bid
    short_w = short_ask - short_bid
    long_sprd_pct = (long_w / long_mid * 100.0) if long_mid > 0 else np.nan
    short_sprd_pct = (short_w / short_mid * 100.0) if short_mid > 0 else np.nan
    combo_slip_pct = ((long_w + short_w) / (2.0 * net_mid) * 100.0) if net_mid > 0 else np.nan

    short_not_meaningful = (short_mid < min_short_mid) or (
        long_mid > 0 and (short_mid / long_mid) < min_short_to_long_ratio
    )
    # Only flag short leg as wide if BOTH percentage is wide AND dollar width exceeds threshold
    short_truly_illiquid = (
        short_w > max_leg_dollar_width and short_sprd_pct > 25.0
    ) or short_oi < 25

    recommend_outright = bool(short_not_meaningful or short_truly_illiquid)
    quote_ok = bool(
        long_oi >= 50
        and not np.isnan(combo_slip_pct)
        and combo_slip_pct <= max_combo_slip_pct
        and not np.isnan(long_sprd_pct)
        and long_sprd_pct <= 15.0
    )
    return {
        "long_mid": round(long_mid, 2),
        "short_mid": round(short_mid, 2),
        "net_mid": round(net_mid, 2),
        "long_sprd_pct": round(long_sprd_pct, 1) if not np.isnan(long_sprd_pct) else np.nan,
        "short_sprd_pct": round(short_sprd_pct, 1) if not np.isnan(short_sprd_pct) else np.nan,
        "combo_slip_pct": round(combo_slip_pct, 1) if not np.isnan(combo_slip_pct) else np.nan,
        "recommend_outright": recommend_outright,
        "quote_ok": quote_ok,
    }


# 4. DECOUPLE CHART STATUS FROM EARNINGS / QUOTE RISK FLAGS
def build_split_status(
    bos_confirmed: bool,
    ma_yes: bool,
    overextended: bool,
    wall_blocked: bool,
    earn_buffer_days: float | None,
    quote_bad: bool,
    market_open: bool,
) -> tuple[str, str]:
    """
    Replaces single overwritten action_status so CAUTION_EARNINGS no longer hides
    TRIGGERED setups (BABA, MRK, XOM) or dead quotes (FDX OI 0 / NOC 170%).
    """
    if bos_confirmed and ma_yes:
        chart_status = "TRIGGERED"
    elif ma_yes and not bos_confirmed:
        chart_status = "READY_PENDING_BOS"
    else:
        chart_status = "EARLY"

    flags = []
    if overextended:
        flags.append("OVEREXT")
    if wall_blocked:
        flags.append("WALL_BLOCKED")
    if earn_buffer_days is not None and not np.isnan(earn_buffer_days):
        if earn_buffer_days <= 0:
            flags.append("EARN_IN_DTE")
        elif earn_buffer_days < 7:
            flags.append(f"EARN_TIGHT_{int(earn_buffer_days)}d")
    if quote_bad:
        flags.append("ILLIQUID_QUOTE")
    if not market_open:
        flags.append("AFTER_HOURS")

    return chart_status, (" | ".join(flags) if flags else "CLEAN")


# 5. DUAL-HORIZON SPY REGIME: Fixes lagging daily 5&9MA on intraday pullback days
def compute_regime_adjustment(
    signal_dir: int,               # +1 for BULLISH, -1 for BEARISH
    timeframe: str,
    spy_daily_trend_dir: int,      # +1 above 5&9MA, -1 below 5&9MA, 0 mixed
    spy_intraday_vwap_pct: float | None,  # (SPY - SPY_VWAP) / SPY_VWAP * 100
    spy_day_chg_pct: float | None,        # (SPY - prev_close) / prev_close * 100
) -> int:
    """
    Uses intraday SPY tape for 30M/1H/2H setups and blends both for 4H,
    preventing a lagging daily MA from rewarding failing longs during a red drift.
    """
    intraday_dir = 0
    if spy_intraday_vwap_pct is not None and spy_day_chg_pct is not None:
        if spy_intraday_vwap_pct > 0.10 and spy_day_chg_pct > 0.10:
            intraday_dir = 1
        elif spy_intraday_vwap_pct < -0.10 and spy_day_chg_pct < -0.10:
            intraday_dir = -1

    if timeframe in ("30M", "1H", "2H") and intraday_dir != 0:
        eff_dir = intraday_dir
    elif timeframe == "4H" and intraday_dir != 0 and intraday_dir != spy_daily_trend_dir:
        eff_dir = 0  # conflicting daily vs intraday -> neutral instead of ±8 skew
    else:
        eff_dir = spy_daily_trend_dir

    if eff_dir == 0:
        return 0
    return 6 if signal_dir == eff_dir else -6


# 6. SINGLE FETCH + CONSISTENT DIRECTION ACROSS DTE BUCKETS (fixes BA 1H Bear vs 1W Bull)
def enforce_one_direction_per_ticker(rows_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicates conflicting directions across SWING_15_45 / POS_45_60 by keeping the
    direction with the highest-scoring row (tiebreak: higher MTF confluence, then MA_YES).
    Also flags any setup > 1.5x expected move from P2 even if MA-extension didn't fire.
    """
    out = rows_df.copy()
    if "pct_from_p2" in out.columns and "exp_move_dte_pct" in out.columns:
        p2_num = (
            out["pct_from_p2"].astype(str).str.replace("%", "", regex=False).str.replace("+", "", regex=False)
        )
        p2_abs = pd.to_numeric(p2_num, errors="coerce").abs()
        out["p2_stale_flag"] = p2_abs > (out["exp_move_dte_pct"] * 1.5)
    else:
        out["p2_stale_flag"] = False

    out["_ma_yes"] = out["ma_confirm"].astype(str).str.contains(r"\(YES\)", regex=True).astype(int)
    sort_cols = ["score"]
    asc = [False]
    if "confluence_count" in out.columns:
        sort_cols.append("confluence_count")
        asc.append(False)
    sort_cols.append("_ma_yes")
    asc.append(False)

    best_dir = (
        out.sort_values(sort_cols, ascending=asc)
        .groupby("ticker")["signal"]
        .first()
    )
    out = out[out["signal"] == out["ticker"].map(best_dir)].drop(columns=["_ma_yes"])
    return out


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _clean_zero(val: float, eps: float = 1e-6) -> float:
    return 0.0 if abs(val) < eps else val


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
    return {
        "delta": _clean_zero(delta, 1e-5),
        "gamma": _clean_zero(gamma, 1e-6),
        "theta": _clean_zero(theta, 1e-5),
        "vega": _clean_zero(vega, 1e-5),
    }


def _calc_pop_approx(S: float, be: float, T: float, iv: float, opt_type: str = "call", r: float = RISK_FREE_RATE) -> float | None:
    if S <= 0 or be <= 0 or T <= 0 or iv <= 0:
        return None
    sqrt_t = math.sqrt(T)
    d2 = (math.log(S / be) + (r - 0.5 * iv * iv) * T) / (iv * sqrt_t)
    pop = _norm_cdf(d2) if opt_type == "call" else _norm_cdf(-d2)
    return round(max(0.0, min(100.0, pop * 100.0)), 1)


def _fmt_greeks(g: dict[str, float]) -> str:
    th = _clean_zero(g["theta"], 0.0005)
    v = _clean_zero(g["vega"], 0.0005)
    d = _clean_zero(g["delta"], 0.005)
    th_fmt = f"{th:+.3f}" if abs(th) < 0.01 else f"{th:+.2f}"
    return f"Δ {d:.2f} / Γ {g['gamma']:.3f} / Θ {th_fmt} / ν {v:.2f}"


def get_quote_status() -> tuple[str, bool]:
    try:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return "UNKNOWN", False
    if now_et.weekday() >= 5:
        return "WEEKEND STALE", False
    minutes = now_et.hour * 60 + now_et.minute
    if 9 * 60 + 30 <= minutes < 16 * 60:
        return "LIVE", True
    return "AFTER-HOURS", False


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def calc_atr(df: pd.DataFrame | None, period: int = 14) -> float:
    if df is None or len(df) < period + 2:
        return 0.0
    h = df["High"]
    l = df["Low"]
    prev_c = df["Close"].shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    val = tr.rolling(period).mean().iloc[-1]
    return float(val) if pd.notna(val) else 0.0


def calc_adx_dmi(df: pd.DataFrame | None, period: int = ADX_PERIOD) -> dict:
    empty = {"adx": None, "plus_di": None, "minus_di": None}
    if df is None or len(df) < period * 2 + 5:
        return empty
    h = df["High"]
    l = df["Low"]
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_c = df["Close"].shift(1)

    up_move = h - prev_h
    down_move = prev_l - l
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di_s = 100.0 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s.replace(0, pd.NA))
    minus_di_s = 100.0 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s.replace(0, pd.NA))

    di_sum = (plus_di_s + minus_di_s).replace(0, pd.NA)
    dx = 100.0 * ((plus_di_s - minus_di_s).abs() / di_sum)
    adx_s = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    adx_val = _safe_float(adx_s.iloc[-1], None)
    pdi_val = _safe_float(plus_di_s.iloc[-1], None)
    mdi_val = _safe_float(minus_di_s.iloc[-1], None)
    return {
        "adx": round(adx_val, 1) if adx_val is not None else None,
        "plus_di": round(pdi_val, 1) if pdi_val is not None else None,
        "minus_di": round(mdi_val, 1) if mdi_val is not None else None,
    }


def calc_bbw_squeeze(df: pd.DataFrame | None, period: int = BBW_PERIOD, lookback: int = BBW_LOOKBACK) -> tuple[float | None, str]:
    if df is None or len(df) < period + 20:
        return None, "N/A"
    c = df["Close"]
    ma = c.rolling(period).mean()
    std = c.rolling(period).std()
    bbw = ((4.0 * std) / ma.replace(0, pd.NA) * 100.0).dropna()
    if len(bbw) < 20:
        return None, "N/A"
    recent = bbw.tail(lookback)
    curr = float(recent.iloc[-1])
    pct_rank = float((recent <= curr).mean() * 100.0)
    if pct_rank <= BBW_SQUEEZE_PCT:
        tag = "SQUEEZE"
    elif pct_rank >= BBW_EXPANDED_PCT:
        tag = "EXPANDED"
    else:
        tag = "NORMAL"
    return round(pct_rank, 1), tag


def calc_session_vwap_dist(df_intraday: pd.DataFrame | None, current_price: float) -> float | None:
    if df_intraday is None or df_intraday.empty or "Volume" not in df_intraday.columns or current_price <= 0:
        return None
    try:
        idx_dates = pd.to_datetime(df_intraday.index).date
        last_date = idx_dates[-1]
        today_bars = df_intraday[idx_dates == last_date]
        if len(today_bars) < 2:
            return None
        vol = today_bars["Volume"].fillna(0.0)
        tot_vol = float(vol.sum())
        if tot_vol <= 0:
            return None
        tp = (today_bars["High"] + today_bars["Low"] + today_bars["Close"]) / 3.0
        vwap = float((tp * vol).sum() / tot_vol)
        if vwap <= 0:
            return None
        dist = ((current_price - vwap) / vwap) * 100.0
        if abs(dist) > 25.0:
            return None
        return round(dist, 2)
    except Exception:
        return None


def calc_candle_close_loc(row: pd.Series, direction: str) -> tuple[float | None, str]:
    hi = _safe_float(row.get("High"), 0.0) or 0.0
    lo = _safe_float(row.get("Low"), 0.0) or 0.0
    cl = _safe_float(row.get("Close"), 0.0) or 0.0
    rng = hi - lo
    if rng <= 0:
        return None, "N/A"
    loc = (cl - lo) / rng
    if direction == "bull":
        tag = "REJECT_WICK" if loc < CANDLE_REJECT_LOC else ("STRONG_CLOSE" if loc >= 0.65 else "NEUTRAL")
    else:
        tag = "REJECT_WICK" if loc > (1.0 - CANDLE_REJECT_LOC) else ("STRONG_CLOSE" if loc <= 0.35 else "NEUTRAL")
    return round(loc * 100.0, 1), tag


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


def _load_iv_log() -> pd.DataFrame:
    global _iv_log_df
    if _iv_log_df is not None:
        return _iv_log_df
    if os.path.exists(IV_LOG_FILE):
        try:
            df = pd.read_csv(IV_LOG_FILE)
            if {"date", "ticker", "iv_pct"}.issubset(df.columns):
                _iv_log_df = df[["date", "ticker", "iv_pct"]].copy()
                return _iv_log_df
        except Exception:
            pass
    _iv_log_df = pd.DataFrame(columns=["date", "ticker", "iv_pct"])
    return _iv_log_df


def _append_iv_log(new_entries: dict[str, float]) -> None:
    if not new_entries:
        return
    today_str = datetime.now(timezone.utc).date().isoformat()
    df_log = _load_iv_log()
    existing_today = set(df_log.loc[df_log["date"] == today_str, "ticker"].astype(str))
    rows = [
        {"date": today_str, "ticker": t, "iv_pct": round(iv, 2)}
        for t, iv in new_entries.items()
        if t not in existing_today and iv and MIN_IV_PCT <= iv <= MAX_IV_PCT
    ]
    if not rows:
        return
    df_updated = pd.concat([df_log, pd.DataFrame(rows)], ignore_index=True)
    df_updated = df_updated.drop_duplicates(subset=["date", "ticker"], keep="last").sort_values(["date", "ticker"])
    df_updated.to_csv(IV_LOG_FILE, index=False)


def _get_hist_iv_percentile(ticker: str, current_iv_pct: float | None) -> float | None:
    if current_iv_pct is None or not (MIN_IV_PCT <= current_iv_pct <= MAX_IV_PCT):
        return None
    df_log = _load_iv_log()
    sub = df_log.loc[df_log["ticker"] == ticker, "iv_pct"].dropna()
    if len(sub) < MIN_IV_LOG_DAYS:
        return None
    return round(float((sub <= current_iv_pct).mean() * 100.0), 1)


def get_vol_metrics(df_1d: pd.DataFrame | None, current_iv_pct: float | None) -> dict:
    out = {
        "hv_30": None,
        "iv_hv_ratio": None,
        "hv_rank_1y": None,
        "iv_rank_num": None,
        "iv_rank": "N/A",
    }
    if df_1d is None or df_1d.empty or len(df_1d) < 35:
        return out

    close = df_1d["Close"].tail(260)
    log_ret = close.pct_change().apply(lambda x: math.log1p(x) if pd.notna(x) and x > -1 else float("nan"))

    hv30_s = (log_ret.rolling(30).std() * math.sqrt(252) * 100.0).dropna()
    if not hv30_s.empty:
        hv30 = float(hv30_s.iloc[-1])
        out["hv_30"] = round(hv30, 1)
        if len(hv30_s) >= 60:
            out["hv_rank_1y"] = round(float((hv30_s <= hv30).mean() * 100.0), 1)
        if current_iv_pct is not None and current_iv_pct > 0 and hv30 > 0:
            out["iv_hv_ratio"] = round(current_iv_pct / hv30, 2)

    if len(df_1d) >= 60 and current_iv_pct is not None and current_iv_pct > 0:
        hv20 = (log_ret.rolling(20).std() * math.sqrt(252) * 100.0).dropna()
        if not hv20.empty:
            hv_min, hv_max = float(hv20.min()), float(hv20.max())
            if hv_max > hv_min:
                ivr = max(0.0, min(100.0, ((current_iv_pct - hv_min) / (hv_max - hv_min)) * 100.0))
                if ivr < 30.0:
                    lbl = f"{ivr:.0f} (CHEAP - Long Opt)"
                elif ivr >= 70.0:
                    lbl = f"{ivr:.0f} (RICH - Spread/Wait)"
                else:
                    lbl = f"{ivr:.0f} (MID)"
                out["iv_rank_num"] = round(ivr, 1)
                out["iv_rank"] = lbl
    return out


def get_daily_context(df_1d: pd.DataFrame | None, current_price: float) -> dict:
    out = {"atr_14_pct": None, "ma50_pct": None, "ma200_pct": None, "open_gap_pct": None}
    if df_1d is None or df_1d.empty or current_price <= 0:
        return out
    atr = calc_atr(df_1d, 14)
    if atr > 0:
        out["atr_14_pct"] = round((atr / current_price) * 100.0, 2)
    c = df_1d["Close"]
    if len(c) >= 50:
        ma50 = float(c.rolling(50).mean().iloc[-1])
        if ma50 > 0:
            out["ma50_pct"] = round(((current_price - ma50) / ma50) * 100.0, 2)
    if len(c) >= 200:
        ma200 = float(c.rolling(200).mean().iloc[-1])
        if ma200 > 0:
            out["ma200_pct"] = round(((current_price - ma200) / ma200) * 100.0, 2)
    if len(df_1d) >= 2 and "Open" in df_1d.columns:
        prev_c = _safe_float(df_1d["Close"].iloc[-2], None)
        today_o = _safe_float(df_1d["Open"].iloc[-1], None)
        if prev_c and prev_c > 0 and today_o is not None:
            out["open_gap_pct"] = round(((today_o - prev_c) / prev_c) * 100.0, 2)
    return out


def get_rs_vs_spy(df_1d: pd.DataFrame | None, direction: str) -> tuple[float | None, str]:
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
) -> tuple[str, float | None, float | None]:
    if df_1d is None or df_1d.empty or len(df_1d) < 30 or current_price <= 0:
        return "SHORT_HIST", None, None

    recent = df_1d.tail(180).copy()
    highs = find_pivots(recent["High"], left=4, right=4, mode="high")
    lows = find_pivots(recent["Low"], left=4, right=4, mode="low")

    levels = [(float(recent["High"].iloc[idx]), "Res") for idx in highs]
    levels += [(float(recent["Low"].iloc[idx]), "Sup") for idx in lows]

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
            return "CLEAR (Blue Sky)", None, None
        nearest_p, nearest_lbl = min(candidates, key=lambda x: x[0])
        dist_pct = ((nearest_p - current_price) / current_price) * 100.0
        tight_wall = dist_pct < ACTIONABLE_MIN_SR_DIST_PCT and be_pct is not None and dist_pct < abs(be_pct)
        flag = "WALL! " if tight_wall else ("WATCH_T1 " if dist_pct < 1.5 else "CLEAR ")
        return f"{flag}({nearest_lbl} ${nearest_p:.2f}, +{dist_pct:.1f}%)", round(nearest_p, 2), round(dist_pct, 2)
    else:
        rnd = math.floor((current_price - 0.01) / step) * step
        levels.append((rnd, "Round"))
        candidates = [(p, lbl) for p, lbl in levels if p < current_price * 0.997]
        if not candidates:
            return "CLEAR (No Floor)", None, None
        nearest_p, nearest_lbl = max(candidates, key=lambda x: x[0])
        dist_pct = ((current_price - nearest_p) / current_price) * 100.0
        tight_wall = dist_pct < ACTIONABLE_MIN_SR_DIST_PCT and be_pct is not None and dist_pct < abs(be_pct)
        flag = "WALL! " if tight_wall else ("WATCH_T1 " if dist_pct < 1.5 else "CLEAR ")
        return f"{flag}({nearest_lbl} ${nearest_p:.2f}, -{dist_pct:.1f}%)", round(nearest_p, 2), round(dist_pct, 2)


def _prob_of_touch(current_price: float, target_price: float, dte: int, iv_pct: float | None) -> int | None:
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
    exp_dte_pct: float | None,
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
    if exp_dte_pct and exp_dte_pct > 0:
        move_pct = exp_dte_pct / 100.0
    elif iv_pct and iv_pct > 0 and dte > 0:
        move_pct = (iv_pct / 100.0) * math.sqrt(dte / 365.0)
    else:
        move_pct = 0.05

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


def get_market_trend() -> str:
    global _spy_ret_20d, _spy_daily_trend_dir, _spy_intraday_vwap_pct, _spy_day_chg_pct
    try:
        df_spy = yf.download("SPY", period="3mo", interval="1d", progress=False, auto_adjust=False)
        if df_spy.empty or len(df_spy) < MA_SLOW + 1:
            return "UNKNOWN"
        df_spy = normalize_df(df_spy)
        close = df_spy["Close"]
        if len(close) >= 21:
            _spy_ret_20d = ((float(close.iloc[-1]) - float(close.iloc[-21])) / float(close.iloc[-21])) * 100.0
        if len(close) >= 2 and float(close.iloc[-2]) > 0:
            _spy_day_chg_pct = ((float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2])) * 100.0

        ma5 = float(close.rolling(MA_FAST).mean().iloc[-1])
        ma9 = float(close.rolling(MA_SLOW).mean().iloc[-1])
        px = float(close.iloc[-1])

        try:
            df_spy_intra = yf.download("SPY", period="5d", interval="30m", progress=False, auto_adjust=False)
            if not df_spy_intra.empty:
                df_spy_intra = normalize_df(df_spy_intra)
                _spy_intraday_vwap_pct = calc_session_vwap_dist(df_spy_intra, px)
        except Exception:
            _spy_intraday_vwap_pct = None

        if px > ma5 and px > ma9:
            _spy_daily_trend_dir = 1
            return f"BULLISH (SPY ${px:.2f} > {MA_FAST}&{MA_SLOW}MA)"
        if px < ma5 and px < ma9:
            _spy_daily_trend_dir = -1
            return f"BEARISH (SPY ${px:.2f} < {MA_FAST}&{MA_SLOW}MA)"
        _spy_daily_trend_dir = 0
        return f"MIXED (SPY ${px:.2f})"
    except Exception:
        _spy_daily_trend_dir = 0
        return "UNKNOWN"


def get_vix_context() -> tuple[float | None, float | None]:
    try:
        df_vix = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=False)
        if df_vix.empty:
            return None, None
        df_vix = normalize_df(df_vix)
        close = df_vix["Close"].dropna()
        if close.empty:
            return None, None
        lvl = float(close.iloc[-1])
        chg_5d = None
        if len(close) >= 6 and float(close.iloc[-6]) > 0:
            chg_5d = ((lvl - float(close.iloc[-6])) / float(close.iloc[-6])) * 100.0
        return round(lvl, 2), (round(chg_5d, 2) if chg_5d is not None else None)
    except Exception:
        return None, None


def get_sector_trend(ticker: str) -> str:
    etf = TICKER_SECTOR.get(ticker)
    if not etf:
        if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
            return "N/A (ETF/Crypto)"
        return "UNMAPPED"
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


def bos_confirmation_info(df: pd.DataFrame, p1: int, p2: int, current_price: float, direction: str) -> tuple[str, float | None, float | None]:
    if p2 - p1 < 2 or current_price <= 0:
        return "N/A", None, None
    between = df.iloc[p1 + 1 : p2]
    if direction == "bear":
        mid_low = float(between["Low"].min())
        dist_pct = ((current_price - mid_low) / current_price) * 100.0
        lbl = f"CONFIRMED (< ${mid_low:.2f})" if current_price < mid_low else f"PENDING (Watch < ${mid_low:.2f})"
        return lbl, round(mid_low, 2), round(dist_pct, 2)
    mid_high = float(between["High"].max())
    dist_pct = ((mid_high - current_price) / current_price) * 100.0
    lbl = f"CONFIRMED (> ${mid_high:.2f})" if current_price > mid_high else f"PENDING (Watch > ${mid_high:.2f})"
    return lbl, round(mid_high, 2), round(dist_pct, 2)


def vol_confirmation_info(
    df: pd.DataFrame,
    p1: int,
    p2: int,
    last_idx: int,
    df_ts: pd.DataFrame | None = None,
    timeframe: str = "1D",
) -> tuple[str, float | None, float | None]:
    if "Volume" not in df.columns or df["Volume"].isna().all() or last_idx < 1:
        return "N/A", None, None
    v1 = float(df.loc[p1, "Volume"] or 0.0)
    v2 = float(df.loc[p2, "Volume"] or 0.0)
    p2_vol_ratio = (v2 / v1) if v1 > 0 else None

    rvol_raw = calc_normalized_rvol(df_ts, timeframe) if df_ts is not None else np.nan
    rvol = float(rvol_raw) if not np.isnan(rvol_raw) else None
    if rvol is None:
        hist_slice = df.loc[max(0, last_idx - 20) : last_idx - 1, "Volume"]
        vol_ma20 = float(hist_slice.mean()) if len(hist_slice) > 0 else 0.0
        curr_vol = float(df.loc[last_idx, "Volume"] or 0.0)
        rvol = (curr_vol / vol_ma20) if vol_ma20 > 0 else None

    if rvol is None:
        rvol_tag = "VOL N/A"
    elif rvol < 0.70:
        rvol_tag = "LOW"
    elif rvol <= 1.20:
        rvol_tag = "NORMAL"
    else:
        rvol_tag = "SURGE"

    exhausted = p2_vol_ratio is not None and p2_vol_ratio < 1.0
    ex_tag = "P2_EXHAUST" if exhausted else "P2_HEAVY"
    rvol_disp = f"{rvol:.2f}x" if rvol is not None else "N/A"
    return (
        f"{ex_tag} + {rvol_tag} (RVOL {rvol_disp})",
        (round(rvol, 2) if rvol is not None else None),
        (round(p2_vol_ratio, 2) if p2_vol_ratio is not None else None),
    )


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


def _safe_float(val, default: float | None = None) -> float | None:
    if val is None or pd.isna(val):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _safe_int(val, default: int = 0) -> int:
    f = _safe_float(val, None)
    return int(f) if f is not None else default


def _validate_leg_quote(
    row: pd.Series,
    spot: float,
    opt_type: str,
    check_liquidity: bool = True,
    max_sprd: float = MAX_SPREAD_PCT,
    min_oi: int = MIN_OPEN_INTEREST,
    min_mid: float = MIN_OPTION_MID,
) -> tuple[bool, list[str], dict]:
    strike = _safe_float(row.get("strike"), 0.0) or 0.0
    bid = _safe_float(row.get("bid"), 0.0) or 0.0
    ask = _safe_float(row.get("ask"), 0.0) or 0.0
    last = _safe_float(row.get("lastPrice"), 0.0) or 0.0
    oi = _safe_int(row.get("openInterest"), 0)
    vol = _safe_int(row.get("volume"), 0)
    iv_raw = _safe_float(row.get("impliedVolatility"), 0.0) or 0.0
    iv_pct = iv_raw * 100.0
    iv_ok = MIN_IV_PCT <= iv_pct <= MAX_IV_PCT

    intrinsic = max(0.0, spot - strike) if opt_type == "call" else max(0.0, strike - spot)
    flags: list[str] = []

    if bid <= 0 or ask <= 0 or ask < bid:
        mid = last if last > 0 else 0.0
        sprd_pct = None
        flags.append("Bad Quote!")
        flags.append("Sprd N/A")
    else:
        mid = (bid + ask) / 2.0
        sprd_pct = ((ask - bid) / mid) * 100.0 if mid > 0 else None
        if mid < max(0.0, intrinsic - INTRINSIC_TOL):
            flags.append("Below Intrinsic!")
        if mid < min_mid:
            flags.append("Stub Quote!")
        if check_liquidity and (sprd_pct is None or sprd_pct > max_sprd):
            flags.append("Wide Sprd!")

    if check_liquidity and oi < min_oi:
        flags.append("Low OI!")
    if check_liquidity and vol == 0:
        flags.append("Zero Vol!")

    metrics = {
        "strike": strike,
        "bid": round(bid, 2),
        "ask": round(ask, 2),
        "mid": round(mid, 2),
        "spread_pct": round(sprd_pct, 1) if sprd_pct is not None else None,
        "oi": oi,
        "vol": vol,
        "intrinsic": round(intrinsic, 2),
        "iv_decimal": iv_raw if iv_ok else None,
        "iv_pct": round(iv_pct, 1) if iv_ok else None,
    }
    return len(flags) == 0, flags, metrics


def _fmt_strike(strike: float) -> str:
    return f"${strike:.0f}" if strike == int(strike) else f"${strike:.2f}"


def _get_ticker_calendar(ticker: str) -> dict[str, date | None]:
    if ticker in _calendar_cache:
        return _calendar_cache[ticker]
    res: dict[str, date | None] = {"earnings_date": None, "ex_div_date": None}
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        _calendar_cache[ticker] = res
        return res

    today = datetime.now(timezone.utc).date()
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ev = cal.get("Earnings Date")
            vals = ev if isinstance(ev, (list, tuple)) else ([ev] if ev is not None else [])
            for v in vals:
                d = v.date() if isinstance(v, datetime) else v
                if isinstance(d, date) and d >= today:
                    res["earnings_date"] = d
                    break
            xd = cal.get("Ex-Dividend Date")
            if xd is not None:
                xd_d = xd.date() if isinstance(xd, datetime) else xd
                if isinstance(xd_d, date) and xd_d >= today:
                    res["ex_div_date"] = xd_d
    except Exception:
        pass

    if res["earnings_date"] is None:
        try:
            ed_df = yf.Ticker(ticker).get_earnings_dates(limit=8)
            if ed_df is not None and not ed_df.empty:
                future = [pd.Timestamp(idx).date() for idx in ed_df.index if pd.Timestamp(idx).date() >= today]
                if future:
                    res["earnings_date"] = min(future)
        except Exception:
            pass

    _calendar_cache[ticker] = res
    return res


def get_short_pct_float(ticker: str) -> float | None:
    if not FETCH_SHORT_INTEREST:
        return None
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return None
    if ticker in _short_interest_cache:
        return _short_interest_cache[ticker]
    val: float | None = None
    try:
        info = yf.Ticker(ticker).info or {}
        raw = _safe_float(info.get("shortPercentOfFloat"), None)
        if raw is not None and raw >= 0:
            val = round(raw * 100.0 if raw <= 1.5 else raw, 2)
    except Exception:
        val = None
    _short_interest_cache[ticker] = val
    return val


def get_earnings_info(ticker: str, current_price: float, contract_dte: int) -> dict:
    empty = {
        "summary": "N/A (ETF/Crypto)" if (ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD")) else "N/A",
        "earn_in_dte": False,
        "days_to_earnings": None,
        "earn_buffer_days": None,
        "days_to_ex_div": None,
        "earnings_implied_move_pct": None,
    }
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return empty

    cache_key = (ticker, contract_dte)
    if cache_key in _earnings_info_cache:
        return _earnings_info_cache[cache_key]

    cal = _get_ticker_calendar(ticker)
    today = datetime.now(timezone.utc).date()
    earn_dt = cal["earnings_date"]
    ex_div_dt = cal["ex_div_date"]
    days_to_ex_div = (ex_div_dt - today).days if ex_div_dt is not None else None

    if earn_dt is None:
        empty["days_to_ex_div"] = days_to_ex_div
        _earnings_info_cache[cache_key] = empty
        return empty

    days_to_earn = (earn_dt - today).days
    buffer_days = days_to_earn - contract_dte
    in_dte = buffer_days <= 0

    imp_str = "Imp N/A"
    imp_move_pct_val: float | None = None
    expiries = _get_expiries(ticker)
    post_earn_exps = [e for e in expiries if datetime.strptime(e, "%Y-%m-%d").date() >= earn_dt]
    if post_earn_exps and current_price > 0:
        calls, puts = _get_chain(ticker, post_earn_exps[0])
        if not calls.empty and not puts.empty:
            atm_call = calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]].iloc[0]
            atm_put = puts.iloc[(puts["strike"] - current_price).abs().argsort()[:1]].iloc[0]
            _, _, cm = _validate_leg_quote(atm_call, current_price, "call", check_liquidity=False)
            _, _, pm = _validate_leg_quote(atm_put, current_price, "put", check_liquidity=False)
            if cm["bid"] > 0 and pm["bid"] > 0:
                imp_move = cm["mid"] + pm["mid"]
                imp_pct = (imp_move / current_price) * 100.0
                if imp_move > 0:
                    imp_str = f"Imp ±${imp_move:.2f} (±{imp_pct:.1f}%)"
                    imp_move_pct_val = round(imp_pct, 1)

    if in_dte:
        status = "[IN DTE!]"
    elif buffer_days < MIN_EARN_BUFFER_DAYS:
        status = f"[TIGHT +{buffer_days}d!]"
    else:
        status = f"Clear (+{buffer_days}d)"

    res = {
        "summary": f"{earn_dt.isoformat()} ({days_to_earn}d) | {imp_str} {status}",
        "earn_in_dte": in_dte,
        "days_to_earnings": days_to_earn,
        "earn_buffer_days": buffer_days,
        "days_to_ex_div": days_to_ex_div,
        "earnings_implied_move_pct": imp_move_pct_val,
    }
    _earnings_info_cache[cache_key] = res
    return res


def get_expiry_metrics_and_flow(
    ticker: str,
    current_price: float,
    direction: str,
    selected_expiry: str | None = None,
    selected_dte: int | None = None,
) -> dict:
    empty = {
        "flow_str": "N/A (No Options)",
        "iv_pct": None,
        "iv_skew": None,
        "exp_move_dte_pct": None,
        "exp_move_dte_usd": None,
        "exp_move_src": "none",
        "pc_vol_ratio": None,
        "total_flow_vol": 0,
        "call_wall": None,
        "put_wall": None,
        "align": "NONE",
        "flow_conflict": False,
    }
    expiries = _get_expiries(ticker)
    if not expiries or current_price <= 0:
        return empty

    flow_exp = selected_expiry if selected_expiry else expiries[0]
    if selected_expiry is None:
        today = datetime.now(timezone.utc).date()
        for e in expiries:
            if (datetime.strptime(e, "%Y-%m-%d").date() - today).days >= 1:
                flow_exp = e
                break

    cache_key = (ticker, f"{flow_exp}|{selected_expiry or ''}|{direction}")
    if cache_key in _flow_cache:
        return _flow_cache[cache_key]

    f_calls, f_puts = _get_chain(ticker, expiries[0])
    if f_calls.empty or f_puts.empty:
        f_calls, f_puts = _get_chain(ticker, flow_exp)

    pc_vol: float | None = None
    total_flow_vol = 0
    top_call_strike: float | None = None
    top_put_strike: float | None = None
    align = "MIXED"
    flow_conflict = False
    if not f_calls.empty and not f_puts.empty:
        lo_s = current_price * (1.0 - WALL_MAX_PCT_FROM_SPOT)
        hi_s = current_price * (1.0 + WALL_MAX_PCT_FROM_SPOT)
        fc = f_calls.copy()
        fp = f_puts.copy()
        fc["volume"] = fc["volume"].fillna(0)
        fp["volume"] = fp["volume"].fillna(0)
        fc["openInterest"] = fc["openInterest"].fillna(0)
        fp["openInterest"] = fp["openInterest"].fillna(0)
        fc["bid"] = fc["bid"].fillna(0)
        fp["bid"] = fp["bid"].fillna(0)

        fc_near = fc[(fc["strike"] >= lo_s) & (fc["strike"] <= hi_s) & (fc["bid"] > 0)]
        fp_near = fp[(fp["strike"] >= lo_s) & (fp["strike"] <= hi_s) & (fp["bid"] > 0)]
        if fc_near.empty:
            fc_near = fc[(fc["strike"] >= lo_s) & (fc["strike"] <= hi_s)]
        if fp_near.empty:
            fp_near = fp[(fp["strike"] >= lo_s) & (fp["strike"] <= hi_s)]

        call_vol = float(fc_near["volume"].sum()) if not fc_near.empty else 0.0
        put_vol = float(fp_near["volume"].sum()) if not fp_near.empty else 0.0
        total_flow_vol = int(call_vol + put_vol)
        if call_vol > 0:
            pc_vol = put_vol / call_vol

        if not fc_near.empty:
            c_col = "volume" if call_vol > 0 else "openInterest"
            if float(fc_near[c_col].sum()) > 0:
                top_call_strike = float(fc_near.sort_values(c_col, ascending=False).iloc[0]["strike"])
        if not fp_near.empty:
            p_col = "volume" if put_vol > 0 else "openInterest"
            if float(fp_near[p_col].sum()) > 0:
                top_put_strike = float(fp_near.sort_values(p_col, ascending=False).iloc[0]["strike"])

        if total_flow_vol < MIN_FLOW_TOTAL_VOL:
            align = f"FLOW_THIN (V={total_flow_vol})"
            flow_conflict = False
        elif pc_vol is not None:
            if direction == "bear":
                if 0 < pc_vol < HARD_FLOW_CONFLICT_BEAR_PC:
                    align = "AGAINST (FLOW_CONFLICT)"
                    flow_conflict = True
                elif 0 < pc_vol < BULL_ALIGN_MAX_PC:
                    align = "AGAINST (Call Flow)"
                elif pc_vol >= BEAR_ALIGN_MIN_PC:
                    align = "ALIGNED (Bear Flow)"
            else:
                if pc_vol > HARD_FLOW_CONFLICT_BULL_PC:
                    align = "AGAINST (FLOW_CONFLICT)"
                    flow_conflict = True
                elif pc_vol >= BEAR_ALIGN_MIN_PC:
                    align = "AGAINST (Put Flow)"
                elif 0 < pc_vol <= BULL_ALIGN_MAX_PC:
                    align = "ALIGNED (Bull Flow)"

    target_exp = selected_expiry or flow_exp
    today = datetime.now(timezone.utc).date()
    dte_use = selected_dte if selected_dte is not None else max(1, (datetime.strptime(target_exp, "%Y-%m-%d").date() - today).days)
    s_calls, s_puts = _get_chain(ticker, target_exp)

    atm_iv: float | None = None
    iv_skew: float | None = None
    exp_move_usd: float | None = None
    exp_move_pct: float | None = None
    exp_src = "none"

    if not s_calls.empty and not s_puts.empty:
        sc_live = s_calls[(s_calls["bid"].fillna(0) > 0) & (s_calls["ask"].fillna(0) >= s_calls["bid"].fillna(0))]
        sp_live = s_puts[(s_puts["bid"].fillna(0) > 0) & (s_puts["ask"].fillna(0) >= s_puts["bid"].fillna(0))]
        sc_pool = sc_live if not sc_live.empty else s_calls
        sp_pool = sp_live if not sp_live.empty else s_puts

        atm_call = sc_pool.iloc[(sc_pool["strike"] - current_price).abs().argsort()[:1]].iloc[0]
        atm_put = sp_pool.iloc[(sp_pool["strike"] - current_price).abs().argsort()[:1]].iloc[0]
        _, _, cm = _validate_leg_quote(atm_call, current_price, "call", check_liquidity=False)
        _, _, pm = _validate_leg_quote(atm_put, current_price, "put", check_liquidity=False)

        c_skew_ok = cm["bid"] > 0 and cm["iv_pct"] is not None and cm["spread_pct"] is not None and cm["spread_pct"] <= MAX_SKEW_LEG_SPREAD_PCT
        p_skew_ok = pm["bid"] > 0 and pm["iv_pct"] is not None and pm["spread_pct"] is not None and pm["spread_pct"] <= MAX_SKEW_LEG_SPREAD_PCT
        clean_ivs = [iv_v for ok_f, iv_v in ((c_skew_ok, cm["iv_pct"]), (p_skew_ok, pm["iv_pct"])) if ok_f and iv_v is not None]
        valid_ivs = clean_ivs if clean_ivs else [x for x in (cm["iv_pct"], pm["iv_pct"]) if x is not None]
        if valid_ivs:
            atm_iv = sum(valid_ivs) / len(valid_ivs)

        if c_skew_ok and p_skew_ok:
            iv_skew = pm["iv_pct"] - cm["iv_pct"]

        if c_skew_ok and p_skew_ok and abs(cm["strike"] - pm["strike"]) <= max(0.01, current_price * 0.02):
            exp_move_usd = cm["mid"] + pm["mid"]
            exp_move_pct = (exp_move_usd / current_price) * 100.0
            exp_src = f"straddle_{dte_use}d"
        elif atm_iv is not None and dte_use > 0:
            exp_move_pct = atm_iv * math.sqrt(dte_use / 365.0)
            exp_move_usd = current_price * (exp_move_pct / 100.0)
            exp_src = f"iv_1sig_{dte_use}d"

    iv_txt = f"IV {atm_iv:.1f}%" if atm_iv is not None else "IV N/A"
    skew_txt = f"Skew {iv_skew:+.1f}%" if iv_skew is not None else "Skew N/A"
    exp_txt = f"Exp({dte_use}d) ±${exp_move_usd:.2f} (±{exp_move_pct:.1f}%)" if (exp_move_usd and exp_move_pct) else "Exp N/A"
    pc_txt = f"P/C Vol {pc_vol:.2f} (n={total_flow_vol})" if pc_vol is not None else f"P/C Vol N/A (n={total_flow_vol})"
    cw_txt = _fmt_strike(top_call_strike) if top_call_strike is not None else "N/A"
    pw_txt = _fmt_strike(top_put_strike) if top_put_strike is not None else "N/A"

    res = {
        "flow_str": f"{align} | {iv_txt} ({skew_txt}) | {exp_txt} | {pc_txt} | C:{cw_txt} / P:{pw_txt}",
        "iv_pct": round(atm_iv, 1) if atm_iv is not None else None,
        "iv_skew": round(iv_skew, 1) if iv_skew is not None else None,
        "exp_move_dte_pct": round(exp_move_pct, 2) if exp_move_pct is not None else None,
        "exp_move_dte_usd": round(exp_move_usd, 2) if exp_move_usd is not None else None,
        "exp_move_src": exp_src,
        "pc_vol_ratio": round(pc_vol, 2) if pc_vol is not None else None,
        "total_flow_vol": total_flow_vol,
        "call_wall": round(top_call_strike, 2) if top_call_strike is not None else None,
        "put_wall": round(top_put_strike, 2) if top_put_strike is not None else None,
        "align": align,
        "flow_conflict": flow_conflict,
    }
    _flow_cache[cache_key] = res
    return res


def _pick_expiry_for_dte(
    expiries: tuple[str, ...],
    target_dte: int,
    min_dte: int = MIN_DTE_FLOOR,
    max_dte: int = MAX_DTE_CAP,
    earn_date: date | None = None,
) -> tuple[str | None, int]:
    today = datetime.now(timezone.utc).date()
    days_to_earn = float((earn_date - today).days) if (PREFER_PRE_EARNINGS_EXP and earn_date is not None) else None

    best_exp, best_dte = select_best_expiry(
        expiries=expiries,
        today=today,
        min_dte=min_dte,
        max_dte=max_dte,
        target_dte=target_dte,
        prefer_monthly_bonus_days=12,
        days_to_earnings=days_to_earn,
        min_pre_earn_buf=MIN_EARN_BUFFER_DAYS,
    )
    if best_exp is not None and best_dte is not None:
        return best_exp, best_dte

    if HARD_FILTER_SWING_DTE:
        return None, 0

    eligible = []
    for exp in expiries:
        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
        if dte >= min_dte:
            eligible.append((exp, dte, abs(dte - target_dte)))
    if not eligible:
        return None, 0
    eligible.sort(key=lambda x: x[2])
    return eligible[0][0], eligible[0][1]


def _edge_check_info(
    be_pct: float | None,
    exp_move_dte_pct: float | None,
    pop_approx: float | None = None,
    min_pop: float = MIN_POP_PCT,
) -> tuple[str, float | None]:
    if be_pct is None or exp_move_dte_pct is None or exp_move_dte_pct <= 0:
        return "N/A", None
    ratio = abs(be_pct) / exp_move_dte_pct
    if pop_approx is not None and pop_approx < min_pop:
        return "Low POP", round(ratio, 2)
    if ratio <= 0.80:
        return "Realistic", round(ratio, 2)
    if ratio <= 1.05:
        return "Fair", round(ratio, 2)
    return "Stretched", round(ratio, 2)


def suggest_option_play(
    ticker: str,
    current_price: float,
    timeframe: str,
    signal: str,
    bos_confirm: str,
    ma_confirm: str,
    confluence_count: int = 1,
    iv_rank: float | None = None,
    dte_bucket: str = "SWING_15_45",
    min_dte: int = 15,
    max_dte: int = 44,
    target_dte: int = 30,
) -> dict:
    is_short_dte = (dte_bucket == "SHORT_7_14")
    use_max_sprd = SHORT_MAX_SPREAD_PCT if is_short_dte else MAX_SPREAD_PCT
    use_max_slip = SHORT_MAX_NET_SLIPPAGE_PCT if is_short_dte else MAX_NET_SPREAD_SLIPPAGE_PCT
    use_min_oi = SHORT_MIN_OI if is_short_dte else MIN_OPEN_INTEREST
    use_min_pop = SHORT_MIN_POP_PCT if is_short_dte else MIN_POP_PCT

    direction = "bull" if "BULLISH" in signal else "bear"
    is_bull = direction == "bull"
    opt_char = "C" if is_bull else "P"
    opt_type = "call" if is_bull else "put"

    base = {
        "play_text": "SPOT / SHARES ONLY (No Options)",
        "action_status": "NONE",
        "opt_info": get_expiry_metrics_and_flow(ticker, current_price, direction),
        "opt_structure": "NONE",
        "opt_exp": None,
        "dte": target_dte,
        "opt_type": None,
        "opt_long_strike": None,
        "opt_short_strike": None,
        "moneyness_pct": None,
        "debit_pct_of_width": None,
        "opt_bid": None,
        "opt_ask": None,
        "opt_mid": None,
        "opt_vol": None,
        "short_leg_oi": None,
        "short_leg_vol": None,
        "short_leg_bid": None,
        "short_leg_ask": None,
        "short_leg_spread_pct": None,
        "net_spread_slippage_pct": None,
        "max_profit": None,
        "debit_rr_ratio": None,
        "wide_leg": None,
        "be_pct": None,
        "be_vs_exp_dte": None,
        "pop_approx": None,
        "oi": None,
        "vol_oi_num": None,
        "vol_oi_ratio": "N/A",
        "spread_pct": None,
        "delta": None,
        "gamma": None,
        "theta": None,
        "theta_pct_daily": None,
        "vega": None,
        "edge_check": "N/A",
        "is_liquid_valid": False,
        "earn_info": get_earnings_info(ticker, current_price, target_dte),
    }

    if ticker in NO_OPTIONS_TICKERS or ticker.startswith("^"):
        base["play_text"] = "INDEX / MACRO / ILLIQUID ETF (Skip Options)"
        return base

    expiries = _get_expiries(ticker)
    if not expiries or current_price <= 0:
        return base

    earn_dt = _get_ticker_calendar(ticker)["earnings_date"]
    expiry, actual_dte = _pick_expiry_for_dte(
        expiries, target_dte, min_dte=min_dte, max_dte=max_dte, earn_date=earn_dt
    )
    if expiry is None:
        base["play_text"] = f"No expiry inside {min_dte}-{max_dte} DTE window"
        return base

    base["opt_exp"] = expiry
    base["dte"] = actual_dte
    T = max(actual_dte, 1) / 365.0

    opt_info = get_expiry_metrics_and_flow(ticker, current_price, direction, selected_expiry=expiry, selected_dte=actual_dte)
    base["opt_info"] = opt_info
    earn_info = get_earnings_info(ticker, current_price, actual_dte)
    base["earn_info"] = earn_info

    iv = opt_info["iv_pct"]
    exp_dte_pct = opt_info["exp_move_dte_pct"]
    options_flow = opt_info["flow_str"]

    if "N/A (No Options)" in options_flow:
        return base

    bos_ok = bos_confirm.startswith("CONFIRMED")
    ma_ok = "(YES)" in ma_confirm
    aligned = "ALIGNED" in options_flow

    calls, puts = _get_chain(ticker, expiry)
    df_opt = calls if is_bull else puts
    if df_opt.empty:
        base["play_text"] = f"{opt_type.title()} ({expiry}, {actual_dte} DTE) — chain unavailable"
        return base

    df_opt = df_opt.sort_values("strike").reset_index(drop=True)
    atm_idx = int((df_opt["strike"] - current_price).abs().idxmin())
    pref_idx = max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)
    if current_price > 0 and abs(float(df_opt.iloc[pref_idx]["strike"]) - current_price) / current_price * 100.0 > MAX_MONEYNESS_PCT:
        pref_idx = atm_idx

    earn_buf = earn_info["earn_buffer_days"]
    earn_in_dte = bool(earn_info.get("earn_in_dte"))
    earn_tight = earn_in_dte or (earn_buf is not None and 0 < earn_buf < MIN_EARN_BUFFER_DAYS)

    def _moneyness_pct(strike_val: float) -> float:
        if current_price <= 0:
            return 0.0
        raw = (strike_val - current_price) / current_price * 100.0
        return round(raw if is_bull else -raw, 2)

    def _vol_oi(vol_val: int, oi_val: int) -> tuple[float | None, str]:
        if oi_val <= 0:
            return None, "N/A"
        ratio = vol_val / oi_val
        lbl = f"{ratio:.2f}x (UNUSUAL FLOW!)" if (ratio >= 1.5 and vol_val >= 500) else f"{ratio:.2f}x"
        return round(ratio, 2), lbl

    def _pick_best_single_idx(start_idx: int, target_abs_delta: float = 0.55) -> int:
        offsets = [0, -1, 1, -2, 2, -3, 3] if is_bull else [0, 1, -1, 2, -2, 3, -3]
        best_cand = None
        best_score = float("inf")
        for off in offsets:
            cand = start_idx + off
            if not (0 <= cand < len(df_opt)):
                continue
            row_c = df_opt.iloc[cand]
            strike_c = float(row_c["strike"])
            if abs(_moneyness_pct(strike_c)) > MAX_MONEYNESS_PCT:
                continue
            ok, _, m_c = _validate_leg_quote(
                row_c, current_price, opt_type,
                check_liquidity=True, max_sprd=use_max_sprd, min_oi=use_min_oi
            )
            if not ok:
                continue
            leg_iv = m_c["iv_decimal"] or ((iv or 0.0) / 100.0)
            if leg_iv > 0:
                abs_d = abs(bs_greeks(current_price, strike_c, T, leg_iv, opt_type)["delta"])
                if not (MIN_OUTRIGHT_ABS_DELTA <= abs_d <= MAX_OUTRIGHT_ABS_DELTA):
                    continue
                d_pen = abs(abs_d - target_abs_delta) * 100.0
            else:
                d_pen = abs(_moneyness_pct(strike_c))
            sprd_pen = (m_c["spread_pct"] or 10.0) * 0.5
            tot = d_pen + sprd_pen
            if tot < best_score:
                best_score = tot
                best_cand = cand
        return best_cand if best_cand is not None else atm_idx

    if earn_tight:
        status_label = "CAUTION_EARNINGS"
        prefix = "CAUTION (Earn): "
    elif bos_ok and ma_ok:
        status_label = "TRIGGERED"
        prefix = "TRIGGERED: "
    elif ma_ok or bos_ok:
        status_label = "READY_PENDING_BOS"
        prefix = "WATCH_BOS: "
    else:
        status_label = "EARLY"
        prefix = "EARLY: "

    def populate_single(row: pd.Series, prefix_str: str, allow_high_conv: bool = False, note_suffix: str = "") -> dict:
        ok, flags, m = _validate_leg_quote(
            row, current_price, opt_type,
            check_liquidity=True, max_sprd=use_max_sprd, min_oi=use_min_oi
        )
        strike = m["strike"]
        m_pct = _moneyness_pct(strike)
        px = m["mid"]
        leg_iv = m["iv_decimal"] or ((iv or 0.0) / 100.0)
        g = bs_greeks(current_price, strike, T, leg_iv, opt_type)
        abs_d = abs(g["delta"])

        if abs(m_pct) > MAX_MONEYNESS_PCT:
            flags.append("Strike Far!")
            ok = False
        elif leg_iv > 0 and not (MIN_OUTRIGHT_ABS_DELTA <= abs_d <= MAX_OUTRIGHT_ABS_DELTA):
            flags.append("Strike Delta!")
            ok = False

        theta_pct_daily = (abs(g["theta"]) / px * 100.0) if px > 0 else None
        be = strike + px if is_bull else strike - px
        be_pct = ((be - current_price) / current_price) * 100.0 if current_price > 0 and px > 0 else None
        pop_approx = _calc_pop_approx(current_price, be, T, leg_iv, opt_type) if px > 0 else None
        edge_lbl, be_vs_exp = _edge_check_info(be_pct, exp_dte_pct, pop_approx, min_pop=use_min_pop)
        vol_oi_num, vol_oi_lbl = _vol_oi(m["vol"], m["oi"])

        is_hc = bool(allow_high_conv and bos_ok and ma_ok and aligned and confluence_count >= 2 and ok and not earn_tight)
        conv = " (High Conv.)" if is_hc else ""
        flag_str = f" [{' | '.join(sorted(set(flags)))}]" if flags else ""
        sprd_lbl = f"Sprd {m['spread_pct']:.1f}%" if m["spread_pct"] is not None else "Sprd N/A"

        base.update({
            "play_text": (
                f"{prefix_str}{expiry} {_fmt_strike(strike)}{opt_char} @ ${px:.2f} (${px * 100:.0f}/ct) | "
                f"BE {_fmt_strike(be)} ({be_pct:+.1f}%) | OI {m['oi']}/V {m['vol']} | "
                f"{sprd_lbl} | {_fmt_greeks(g)} | {actual_dte} DTE{conv}{note_suffix}{flag_str}"
            ) if be_pct is not None else (
                f"{prefix_str}{expiry} {_fmt_strike(strike)}{opt_char} — invalid quote{flag_str}"
            ),
            "action_status": status_label,
            "opt_structure": "OUTRIGHT",
            "opt_type": opt_char,
            "opt_long_strike": round(strike, 2),
            "moneyness_pct": m_pct,
            "opt_bid": m["bid"],
            "opt_ask": m["ask"],
            "opt_mid": m["mid"],
            "opt_vol": m["vol"],
            "be_pct": round(be_pct, 2) if be_pct is not None else None,
            "be_vs_exp_dte": be_vs_exp,
            "pop_approx": pop_approx,
            "oi": m["oi"],
            "vol_oi_num": vol_oi_num,
            "vol_oi_ratio": vol_oi_lbl,
            "spread_pct": m["spread_pct"],
            "delta": round(g["delta"], 2),
            "gamma": round(g["gamma"], 4),
            "theta": round(_clean_zero(g["theta"], 0.0005), 3),
            "theta_pct_daily": round(theta_pct_daily, 2) if theta_pct_daily is not None else None,
            "vega": round(_clean_zero(g["vega"], 0.0005), 3),
            "edge_check": edge_lbl,
            "is_liquid_valid": ok,
        })
        return base

    def debit_spread_result(prefix_str: str = "", note_prefix: str = "", note_suffix: str = "", allow_high_conv: bool = False) -> dict:
        long_idx = _pick_best_single_idx(atm_idx, target_abs_delta=0.52)
        long_row = df_opt.iloc[long_idx]
        ok_l, flags_l, ml = _validate_leg_quote(
            long_row, current_price, opt_type,
            check_liquidity=True, max_sprd=use_max_sprd, min_oi=use_min_oi
        )
        long_strike = ml["strike"]
        m_pct = _moneyness_pct(long_strike)

        cands = df_opt[df_opt["strike"] > long_strike] if is_bull else df_opt[df_opt["strike"] < long_strike]
        if cands.empty:
            return populate_single(df_opt.iloc[pref_idx], f"{note_prefix}{prefix_str}Buy ", allow_high_conv=allow_high_conv, note_suffix=note_suffix)

        if exp_dte_pct and exp_dte_pct > 0:
            tgt_width_pct = max(4.0, min(12.0, exp_dte_pct * 0.75))
        else:
            tgt_width_pct = 6.0
        target_short = long_strike * (1.0 + tgt_width_pct / 100.0) if is_bull else long_strike * (1.0 - tgt_width_pct / 100.0)

        cands = cands.copy()
        cands["_dist"] = (cands["strike"] - target_short).abs()
        cands = cands.sort_values("_dist").head(10)

        best_pack = None
        for _, crow in cands.iterrows():
            ok_s_try, flags_s_try, ms_try = _validate_leg_quote(
                crow, current_price, opt_type,
                check_liquidity=True, max_sprd=use_max_sprd, min_oi=use_min_oi
            )
            w_try = abs(ms_try["strike"] - long_strike)
            if w_try <= 0:
                continue
            liq_eval_try = evaluate_spread_liquidity(
                long_bid=ml["bid"], long_ask=ml["ask"], long_oi=ml["oi"],
                short_bid=ms_try["bid"], short_ask=ms_try["ask"], short_oi=ms_try["oi"],
                max_combo_slip_pct=use_max_slip,
            )
            raw_d = ml["mid"] - ms_try["mid"]
            d_pct_w = (raw_d / w_try * 100.0) if raw_d > 0 else 0.0
            rr_try = ((w_try - raw_d) / raw_d) if raw_d >= MIN_OPTION_MID else -1.0
            slip_try = None if np.isnan(liq_eval_try["combo_slip_pct"]) else liq_eval_try["combo_slip_pct"]

            width_ok = (MIN_DEBIT_PCT_WIDTH <= d_pct_w <= MAX_DEBIT_PCT_WIDTH) and (rr_try >= MIN_DEBIT_RR_RATIO)
            slip_ok = liq_eval_try["quote_ok"] and (not liq_eval_try["recommend_outright"])
            tier = (
                0 if (slip_ok and width_ok) else
                1 if (ok_s_try and width_ok) else
                2 if (ms_try["bid"] > 0 and raw_d >= MIN_OPTION_MID and width_ok) else
                3
            )
            sort_key = (tier, slip_try if slip_try is not None else 9999.0, float(crow["_dist"]))
            if best_pack is None or sort_key < best_pack[0]:
                best_pack = (sort_key, ok_s_try, flags_s_try, ms_try, liq_eval_try)

        if best_pack is None:
            return populate_single(df_opt.iloc[pref_idx], f"{note_prefix}{prefix_str}Buy ", allow_high_conv=allow_high_conv, note_suffix=note_suffix)

        _, ok_s, flags_s, ms, liq_eval = best_pack

        # Revert to OUTRIGHT if the short leg is not meaningful or is truly illiquid
        if liq_eval["recommend_outright"]:
            return populate_single(
                long_row,
                f"{note_prefix}{prefix_str}Buy ",
                allow_high_conv=allow_high_conv,
                note_suffix=f"{note_suffix} [Reverted: Short Leg]",
            )

        short_strike = ms["strike"]
        width = abs(short_strike - long_strike)
        raw_debit = ml["mid"] - ms["mid"]
        spread_flags = sorted(set(flags_l + flags_s))
        if abs(m_pct) > MAX_MONEYNESS_PCT:
            spread_flags.append("Strike Far!")
        if ml["bid"] <= 0 or ms["bid"] <= 0 or raw_debit < MIN_OPTION_MID:
            spread_flags.append("Stub Quote!")
        if width <= 0 or raw_debit >= max(0.0, width - 0.02):
            spread_flags.append("Bad Quote!")

        debit_pct_of_width = round((raw_debit / width) * 100.0, 1) if (width > 0 and raw_debit > 0) else None
        if debit_pct_of_width is None or not (MIN_DEBIT_PCT_WIDTH <= debit_pct_of_width <= MAX_DEBIT_PCT_WIDTH):
            spread_flags.append("Skewed Debit!")

        # Judge spread liquidity via combo slippage + dollar width rather than raw short-leg %
        if liq_eval["quote_ok"] and "Wide Sprd!" in flags_s and (ms["ask"] - ms["bid"]) <= 0.50:
            spread_flags = [f for f in spread_flags if f != "Wide Sprd!"]

        ok_all = ok_l and liq_eval["quote_ok"] and not any(
            x in spread_flags for x in ("Stub Quote!", "Bad Quote!", "Strike Far!", "Skewed Debit!")
        )
        debit = max(0.0, raw_debit)
        max_profit = max(0.0, width - debit)
        debit_rr = (max_profit / debit) if debit >= MIN_OPTION_MID else None

        net_spread_slippage_pct = None if np.isnan(liq_eval["combo_slip_pct"]) else round(float(liq_eval["combo_slip_pct"]), 1)
        if net_spread_slippage_pct is not None and net_spread_slippage_pct > use_max_slip:
            spread_flags.append(f"High Slip {net_spread_slippage_pct:.1f}%!")
            ok_all = False

        be = long_strike + debit if is_bull else long_strike - debit
        be_pct = ((be - current_price) / current_price) * 100.0 if current_price > 0 and debit > 0 else None

        ls, ss = ml["spread_pct"], ms["spread_pct"]
        if ls is not None and ss is not None:
            worst_sprd = max(ls, ss)
            wide_leg = "LONG" if ls >= ss else "SHORT"
        elif ls is not None:
            worst_sprd, wide_leg = ls, "LONG"
        elif ss is not None:
            worst_sprd, wide_leg = ss, "SHORT"
        else:
            worst_sprd, wide_leg = None, "BOTH"

        min_oi = min(ml["oi"], ms["oi"])
        vol_oi_num, vol_oi_lbl = _vol_oi(ml["vol"], ml["oi"])

        l_iv = ml["iv_decimal"] or ((iv or 0.0) / 100.0)
        s_iv = ms["iv_decimal"] or ((iv or 0.0) / 100.0)
        gl = bs_greeks(current_price, long_strike, T, l_iv, opt_type)
        gs = bs_greeks(current_price, short_strike, T, s_iv, opt_type)
        net_g = {k: _clean_zero(gl[k] - gs[k], 1e-5) for k in gl}
        theta_pct_daily = (abs(net_g["theta"]) / debit * 100.0) if debit >= MIN_OPTION_MID else None
        pop_approx = _calc_pop_approx(current_price, be, T, l_iv, opt_type) if debit > 0 else None
        edge_lbl, be_vs_exp = _edge_check_info(be_pct, exp_dte_pct, pop_approx, min_pop=use_min_pop)

        is_hc = bool(allow_high_conv and bos_ok and ma_ok and aligned and confluence_count >= 2 and ok_all and not earn_tight)
        conv = " (High Conv.)" if is_hc else ""
        flag_str = f" [{' | '.join(sorted(set(spread_flags)))}]" if spread_flags else ""
        sprd_lbl = f"MaxSprd {worst_sprd:.1f}%({wide_leg})" if worst_sprd is not None else "Sprd N/A"

        base.update({
            "play_text": (
                f"{note_prefix}{prefix_str}Buy {expiry} {_fmt_strike(long_strike)}{opt_char} / "
                f"Sell {_fmt_strike(short_strike)}{opt_char} @ ${debit:.2f} "
                f"(${debit * 100:.0f}/ct, Max +${max_profit * 100:.0f}) | "
                f"BE {_fmt_strike(be)} ({be_pct:+.1f}%) | "
                f"L:OI {ml['oi']}/V {ml['vol']} S:OI {ms['oi']}/V {ms['vol']} | "
                f"{sprd_lbl} | {_fmt_greeks(net_g)} | {actual_dte} DTE{conv}{note_suffix}{flag_str}"
            ) if be_pct is not None else (
                f"{note_prefix}{prefix_str}Spread {expiry} {_fmt_strike(long_strike)}/{_fmt_strike(short_strike)}{opt_char} — invalid quote{flag_str}"
            ),
            "action_status": status_label,
            "opt_structure": "DEBIT_SPREAD",
            "opt_type": opt_char,
            "opt_long_strike": round(long_strike, 2),
            "opt_short_strike": round(short_strike, 2),
            "moneyness_pct": m_pct,
            "debit_pct_of_width": debit_pct_of_width,
            "opt_bid": ml["bid"],
            "opt_ask": ml["ask"],
            "opt_mid": round(debit, 2),
            "opt_vol": ml["vol"],
            "short_leg_oi": ms["oi"],
            "short_leg_vol": ms["vol"],
            "short_leg_bid": ms["bid"],
            "short_leg_ask": ms["ask"],
            "short_leg_spread_pct": ms["spread_pct"],
            "net_spread_slippage_pct": net_spread_slippage_pct,
            "max_profit": round(max_profit, 2),
            "debit_rr_ratio": round(debit_rr, 2) if debit_rr is not None else None,
            "wide_leg": wide_leg,
            "be_pct": round(be_pct, 2) if be_pct is not None else None,
            "be_vs_exp_dte": be_vs_exp,
            "pop_approx": pop_approx,
            "oi": min_oi,
            "vol_oi_num": vol_oi_num,
            "vol_oi_ratio": vol_oi_lbl,
            "spread_pct": round(worst_sprd, 1) if worst_sprd is not None else None,
            "delta": round(net_g["delta"], 2),
            "gamma": round(net_g["gamma"], 4),
            "theta": round(_clean_zero(net_g["theta"], 0.0005), 3),
            "theta_pct_daily": round(theta_pct_daily, 2) if theta_pct_daily is not None else None,
            "vega": round(_clean_zero(net_g["vega"], 0.0005), 3),
            "edge_check": edge_lbl,
            "is_liquid_valid": ok_all,
        })
        return base

    if iv_rank is not None and iv_rank >= 70.0:
        return debit_spread_result(prefix_str=prefix, note_suffix=" [Rich IVR]", allow_high_conv=True)

    if iv is None or iv < 20.0:
        pick_idx = _pick_best_single_idx(pref_idx)
        return populate_single(df_opt.iloc[pick_idx], f"{prefix}Buy ", allow_high_conv=True)
    if iv < 40.0:
        if aligned or (iv_rank is not None and iv_rank < 30.0):
            pick_idx = _pick_best_single_idx(pref_idx)
            return populate_single(df_opt.iloc[pick_idx], f"{prefix}Buy ", allow_high_conv=True)
        return debit_spread_result(prefix_str=prefix, allow_high_conv=True)
    if iv < 60.0:
        return debit_spread_result(prefix_str=prefix, note_suffix=" [Cap IV]", allow_high_conv=True)
    return debit_spread_result(prefix_str=prefix, note_prefix=f"High IV ({iv:.0f}%): Shares or ", allow_high_conv=True)


def compute_score(s: dict) -> int:
    score = 0
    is_bull = "BULLISH" in s["signal"]
    is_short_dte = (s.get("dte_bucket") == "SHORT_7_14")
    use_min_oi = SHORT_MIN_OI if is_short_dte else MIN_OPEN_INTEREST
    use_max_sprd = SHORT_MAX_SPREAD_PCT if is_short_dte else MAX_SPREAD_PCT

    if s["bos_confirm"].startswith("CONFIRMED"):
        score += 15
    if "(YES)" in s["ma_confirm"]:
        score += 12
    if s.get("confluence_count", 1) >= 2:
        score += 12
    if s.get("div_type") == "REGULAR":
        score += 2

    if s.get("flow_conflict"):
        score -= HARD_FLOW_CONFLICT_PENALTY
    elif "FLOW_THIN" in s["options_flow"]:
        score += 0
    elif "ALIGNED" in s["options_flow"]:
        score += 6
    elif "AGAINST" in s["options_flow"]:
        score -= PC_CONFLICT_PENALTY
    elif "MIXED" in s["options_flow"]:
        score += 3

    if (not s.get("bos_confirmed_flag")) and s.get("dist_to_bos_pct") is not None and s["dist_to_bos_pct"] > MAX_DIST_TO_BOS_PCT:
        score -= 12

    skew = s.get("iv_skew")
    if skew is not None:
        if (is_bull and skew <= 0) or (not is_bull and skew >= 2.0):
            score += 8
        elif (is_bull and skew <= 3.0) or (not is_bull and skew >= 0):
            score += 4

    ivr_str = s.get("iv_rank", "")
    if "CHEAP" in ivr_str:
        score += 6
    elif "RICH" in ivr_str:
        score -= 4

    if "UNUSUAL FLOW!" in s.get("vol_oi_ratio", ""):
        score += 4

    rs_str = s.get("rs_vs_spy", "")
    if (is_bull and "Leader" in rs_str) or ((not is_bull) and "Weak" in rs_str):
        score += 5

    # Dual-horizon SPY regime adjustment (replaces lagging daily-only MA check on intraday TFs)
    score += compute_regime_adjustment(
        signal_dir=1 if is_bull else -1,
        timeframe=s.get("timeframe", "1D"),
        spy_daily_trend_dir=_spy_daily_trend_dir,
        spy_intraday_vwap_pct=_spy_intraday_vwap_pct,
        spy_day_chg_pct=_spy_day_chg_pct,
    )

    mkt_dir = "BULLISH" if is_bull else "BEARISH"
    sec = s.get("sector_trend", "")
    if mkt_dir in sec:
        score += 7
    elif "N/A" in sec:
        score += 3

    oi = s.get("oi")
    sprd = s.get("spread_pct")
    if oi is not None and oi >= use_min_oi:
        score += 10
    if sprd is not None and sprd <= use_max_sprd:
        score += 10
    elif sprd is not None and sprd <= 20.0:
        score += 4

    slip = s.get("net_spread_slippage_pct")
    if slip is not None and slip > ACTIONABLE_MAX_SLIP_PCT:
        score -= 15

    earn_buf = s.get("earn_buffer_days")
    if earn_buf is None or earn_buf >= MIN_EARN_BUFFER_DAYS:
        score += 7
    elif earn_buf > 0:
        score += 2

    if s.get("edge_check") == "Realistic":
        score += 5
    elif s.get("edge_check") == "Fair":
        score += 2

    rr = s.get("rr_ratio")
    if rr is not None:
        if rr >= 2.0:
            score += 5
        elif rr < 1.0:
            score -= 3

    # Use T1 for SHORT_7_14 tactical trades; use T2 for 15-60 DTE swing/position trades
    eval_opt_rr = s.get("opt_rr_to_t1") if is_short_dte else s.get("opt_rr_to_t2")
    min_opt_rr = ACTIONABLE_MIN_OPT_RR_T1 if is_short_dte else SWING_POS_MIN_OPT_RR_T2
    if eval_opt_rr is not None:
        if eval_opt_rr <= 0:
            score -= 20
        elif eval_opt_rr < min_opt_rr:
            score -= 12
        elif eval_opt_rr >= 0.5:
            score += 5

    cp = s.get("current_price") or 0.0
    if is_bull and s.get("call_wall") and cp > 0:
        if ((s["call_wall"] - cp) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT:
            score -= 15
    elif (not is_bull) and s.get("put_wall") and cp > 0:
        if ((cp - s["put_wall"]) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT:
            score -= 15

    rvol = s.get("rvol")
    if rvol is not None:
        if rvol < LOW_RVOL_THRESHOLD and s.get("dte_bucket") == "SWING_15_45":
            score -= 16
        elif rvol < LOW_RVOL_HARD_GATE:
            score -= 12
        elif rvol < ACTIONABLE_MIN_RVOL:
            score -= 8

    adx = s.get("adx_14")
    pdi = s.get("plus_di")
    mdi = s.get("minus_di")
    if adx is not None:
        if adx < ADX_CHOP_THRESHOLD:
            score -= 8
        elif pdi is not None and mdi is not None:
            if (is_bull and pdi > mdi) or ((not is_bull) and mdi > pdi):
                score += 8
            elif adx >= ADX_TREND_THRESHOLD and ((is_bull and mdi > pdi) or ((not is_bull) and pdi > mdi)):
                score -= 6

    if s.get("bbw_state") == "SQUEEZE":
        score += 4

    if s.get("candle_tag") == "REJECT_WICK":
        score -= 12
    elif s.get("candle_tag") == "STRONG_CLOSE":
        score += 5

    vwap_d = s.get("vwap_dist_pct")
    if vwap_d is not None and s.get("market_open", False):
        if (is_bull and vwap_d > VWAP_EXTENDED_PCT) or ((not is_bull) and vwap_d < -VWAP_EXTENDED_PCT):
            score -= 5

    if s.get("sr_check", "").startswith("WALL!") or (s.get("dist_to_sr_pct") is not None and s["dist_to_sr_pct"] < ACTIONABLE_MIN_SR_DIST_PCT):
        score -= 8

    th_pct = s.get("theta_pct_daily")
    if is_short_dte and th_pct is not None:
        if th_pct > 5.0:
            score -= 10
        elif th_pct > 3.0:
            score -= 5

    return max(0, min(100, score))


def format_age_label(days_ago: float, timeframe: str) -> str:
    return f"{days_ago / 7.0:.1f}w ago" if timeframe == "1W" else f"{days_ago:.1f}d ago"


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame, df_vwap_src: pd.DataFrame | None = None) -> list[dict]:
    if len(df) < max(RSI_PERIOD, MA_SLOW) + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []

    df_ts = df.copy()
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

    adx_info = calc_adx_dmi(df, ADX_PERIOD)
    bbw_pct, bbw_state = calc_bbw_squeeze(df, BBW_PERIOD, BBW_LOOKBACK)
    vwap_src = df_vwap_src if df_vwap_src is not None else df
    vwap_dist_pct = calc_session_vwap_dist(vwap_src, current_price) if timeframe in ("30M", "1H", "2H", "4H") else None

    max_days = (MAX_WEEKS_AFTER_P2 * 7.0) if timeframe == "1W" else MAX_DAYS_AFTER_P2
    signals = []

    for direction, sig_label, mode, col in [
        ("bear", "BEARISH (SHORT)", "high", "High"),
        ("bull", "BULLISH (LONG)", "low", "Low"),
    ]:
        pivots = find_pivots(df[col], PIVOT_LEFT, PIVOT_RIGHT, mode=mode)
        matched = False
        for idx in range(len(pivots) - 1, max(0, len(pivots) - 3), -1):
            p1, p2 = pivots[idx - 1], pivots[idx]
            p2_time = pd.Timestamp(df.loc[p2, time_col])
            days_ago = (current_time - p2_time).total_seconds() / 86400.0
            if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= max_days):
                price1, price2 = float(df.loc[p1, col]), float(df.loc[p2, col])
                rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
                if direction == "bear":
                    is_reg = price2 > price1 and (rsi1 - rsi2) >= MIN_RSI_GAP and rsi1 >= OVERBOUGHT_RSI and ((not REQUIRE_TURN_BACK) or current_rsi < rsi2)
                    is_hid = INCLUDE_HIDDEN_DIV and price2 < price1 and (rsi2 - rsi1) >= MIN_RSI_GAP and rsi2 >= 55.0 and ((not REQUIRE_TURN_BACK) or current_rsi < rsi2)
                    ok = is_reg or is_hid
                    div_type = "REGULAR" if is_reg else "HIDDEN_CONT"
                else:
                    is_reg = price2 < price1 and (rsi2 - rsi1) >= MIN_RSI_GAP and rsi1 <= OVERSOLD_RSI and ((not REQUIRE_TURN_BACK) or current_rsi > rsi2)
                    is_hid = INCLUDE_HIDDEN_DIV and price2 > price1 and (rsi1 - rsi2) >= MIN_RSI_GAP and rsi2 <= 45.0 and ((not REQUIRE_TURN_BACK) or current_rsi > rsi2)
                    ok = is_reg or is_hid
                    div_type = "REGULAR" if is_reg else "HIDDEN_CONT"

                if ok:
                    bos_lbl, bos_lvl, dist_to_bos_pct = bos_confirmation_info(df, p1, p2, current_price, direction)
                    vol_lbl, rvol, p2_vol_ratio = vol_confirmation_info(
                        df, p1, p2, last_idx, df_ts=df_ts, timeframe=timeframe
                    )
                    close_loc_pct, candle_tag = calc_candle_close_loc(df.loc[last_idx], direction)
                    pct_from_p2 = ((current_price - price2) / price2) * 100.0 if price2 else 0.0
                    signals.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "signal": sig_label,
                        "div_type": div_type,
                        "direction": direction,
                        "bos_confirm": bos_lbl,
                        "bos_level": bos_lvl,
                        "dist_to_bos_pct": dist_to_bos_pct,
                        "bos_confirmed_flag": bos_lbl.startswith("CONFIRMED"),
                        "vol_confirm": vol_lbl,
                        "rvol": rvol,
                        "low_rvol_mode": bool(rvol is not None and rvol < LOW_RVOL_HARD_GATE),
                        "p2_vol_ratio": p2_vol_ratio,
                        "ma_confirm": ma_confirmation_label(current_price, current_ma5, current_ma9, direction),
                        "pct_from_p2": f"{pct_from_p2:+.2f}%",
                        "pivot_1_time": str(df.loc[p1, time_col])[:16],
                        "pivot_2_time": str(df.loc[p2, time_col])[:16],
                        "p2_price": round(price2, 2),
                        "pivot_2_rsi": round(rsi2, 2),
                        "div_rsi_delta": round(abs(rsi2 - rsi1), 2),
                        "pivot_bars_apart": int(p2 - p1),
                        "current_price": round(current_price, 2),
                        "current_rsi": round(current_rsi, 2),
                        "age_label": format_age_label(days_ago, timeframe),
                        "adx_14": adx_info["adx"],
                        "plus_di": adx_info["plus_di"],
                        "minus_di": adx_info["minus_di"],
                        "bbw_pct": bbw_pct,
                        "bbw_state": bbw_state,
                        "vwap_dist_pct": vwap_dist_pct,
                        "close_loc_pct": close_loc_pct,
                        "candle_tag": candle_tag,
                    })
                    matched = True
                    break
            elif ticker in DEBUG_MISS_TICKERS and idx == len(pivots) - 1:
                print(f"[DEBUG MISS] {ticker} {timeframe} {direction}: age={days_ago:.1f}d (max {max_days}) | bars={p2-p1} (max {LOOKBACK_BARS})")

        if not matched and ticker in DEBUG_MISS_TICKERS and len(pivots) >= 2:
            p1, p2 = pivots[-2], pivots[-1]
            price1, price2 = float(df.loc[p1, col]), float(df.loc[p2, col])
            rsi1, rsi2 = float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
            print(
                f"[DEBUG MISS] {ticker} {timeframe} {direction}: "
                f"P1=${price1:.2f}(RSI {rsi1:.1f}) -> P2=${price2:.2f}(RSI {rsi2:.1f}) | "
                f"CurrRSI={current_rsi:.1f} | gap={abs(rsi1-rsi2):.1f} (min {MIN_RSI_GAP})"
            )
    return signals


def add_mtf_confluence(signals: list[dict]) -> None:
    grouped = defaultdict(set)
    for s in signals:
        grouped[(s["ticker"], s["signal"])].add(s["timeframe"])
    for s in signals:
        tfs = sorted(grouped[(s["ticker"], s["signal"])], key=lambda x: TF_ORDER.get(x, 99))
        s["confluence_count"] = len(tfs)
        s["mtf_confluence"] = f"{len(tfs)}TF ({'+'.join(tfs)})" if len(tfs) > 1 else "1TF"


def load_seen() -> dict[str, dict]:
    if not os.path.exists(SEEN_FILE):
        return {}
    try:
        with open(SEEN_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            return {str(k): {"first_seen_at": None, "first_seen_price": None} for k in raw}
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def save_seen(seen: dict[str, dict]) -> None:
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(seen.items())), f, indent=2)


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    seen = load_seen()
    seen_dirty = False
    all_signals = []
    new_signals_count = 0
    daily_iv_to_log: dict[str, float] = {}
    funnel = defaultdict(int)

    mkt_trend = get_market_trend()
    vix_level, vix_5d_chg_pct = get_vix_context()
    quote_status, market_open = get_quote_status()
    print(
        f"Market Trend: {mkt_trend} | VIX: {vix_level} ({vix_5d_chg_pct:+.1f}% 5d) | Quote Status: {quote_status}\n"
        if vix_5d_chg_pct is not None
        else f"Market Trend: {mkt_trend} | VIX: {vix_level} | Quote Status: {quote_status}\n"
    )
    if not market_open:
        print("NOTE: Market is CLOSED — option bid/ask spreads and net slippage reflect stale/widened quotes. Re-run during RTH (9:30a-4:00p ET) before executing.\n")

    for i, ticker in enumerate(TICKERS):
        if i > 0:
            time.sleep(REQUEST_SLEEP_SEC)

        try:
            df_30m = yf.download(ticker, period="60d", interval="30m", progress=False, auto_adjust=False)
            if not df_30m.empty:
                df_30m = normalize_df(df_30m)
                all_signals.extend(check_divergences(ticker, "30M", df_30m, df_vwap_src=df_30m))
                all_signals.extend(check_divergences(ticker, "1H", resample_ohlcv(df_30m, "1h"), df_vwap_src=df_30m))
                all_signals.extend(check_divergences(ticker, "2H", resample_ohlcv(df_30m, "2h"), df_vwap_src=df_30m))
                all_signals.extend(check_divergences(ticker, "4H", resample_ohlcv(df_30m, "4h"), df_vwap_src=df_30m))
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
    funnel["raw_signals"] = len(all_signals)
    funnel["unique_raw_tickers"] = len({s["ticker"] for s in all_signals})

    now_dt = datetime.now(timezone.utc)
    now_utc = now_dt.strftime("%Y-%m-%d %H:%M UTC")
    filtered_signals = []
    for s_base in all_signals:
        df_1d = _daily_df_cache.get(s_base["ticker"])

        for bucket_name, b_min, b_max, b_target in DTE_BUCKETS:
            s = dict(s_base)
            s["dte_bucket"] = bucket_name
            is_short_dte = (bucket_name == "SHORT_7_14")
            use_min_oi = SHORT_MIN_OI if is_short_dte else MIN_OPEN_INTEREST

            if is_short_dte and SHORT_REQUIRE_ACTIONABLE:
                if not (s["bos_confirm"].startswith("CONFIRMED") and "(YES)" in s["ma_confirm"]):
                    funnel["drop_short_unconfirmed"] += 1
                    continue

            opt_res = suggest_option_play(
                ticker=s["ticker"],
                current_price=s["current_price"],
                timeframe=s["timeframe"],
                signal=s["signal"],
                bos_confirm=s["bos_confirm"],
                ma_confirm=s["ma_confirm"],
                confluence_count=s.get("confluence_count", 1),
                iv_rank=None,
                dte_bucket=bucket_name,
                min_dte=b_min,
                max_dte=b_max,
                target_dte=b_target,
            )
            if opt_res["opt_exp"] is None or opt_res["opt_structure"] == "NONE" or opt_res["action_status"] == "NONE":
                funnel["drop_no_dte_or_chain"] += 1
                continue

            opt_info = opt_res["opt_info"]
            s["iv_pct"] = opt_info["iv_pct"]
            s["iv_skew"] = opt_info["iv_skew"]
            vol_m = get_vol_metrics(df_1d, s["iv_pct"])

            if vol_m["iv_rank_num"] is not None and (vol_m["iv_rank_num"] >= 70.0 or vol_m["iv_rank_num"] < 30.0):
                opt_res = suggest_option_play(
                    ticker=s["ticker"],
                    current_price=s["current_price"],
                    timeframe=s["timeframe"],
                    signal=s["signal"],
                    bos_confirm=s["bos_confirm"],
                    ma_confirm=s["ma_confirm"],
                    confluence_count=s.get("confluence_count", 1),
                    iv_rank=vol_m["iv_rank_num"],
                    dte_bucket=bucket_name,
                    min_dte=b_min,
                    max_dte=b_max,
                    target_dte=b_target,
                )
                opt_info = opt_res["opt_info"]
                s["iv_pct"] = opt_info["iv_pct"]
                s["iv_skew"] = opt_info["iv_skew"]

            if opt_res["opt_exp"] is None or opt_res["opt_structure"] == "NONE" or opt_res["action_status"] == "NONE":
                funnel["drop_no_dte_or_chain"] += 1
                continue

            # Hard liquidity gate on SHORT_7_14 to avoid dead rows
            if is_short_dte and SHORT_DROP_ILLIQUID:
                if (
                    opt_res["oi"] is None or opt_res["oi"] < SHORT_MIN_OI
                    or opt_res["spread_pct"] is None or opt_res["spread_pct"] > SHORT_MAX_SPREAD_PCT
                ):
                    funnel["drop_short_illiquid"] += 1
                    continue

            earn = opt_res["earn_info"]
            if SKIP_EARNINGS_IN_DTE and earn.get("earn_in_dte"):
                funnel["drop_earn"] += 1
                continue

            if HARD_FILTER_SWING_DTE and not (b_min <= opt_res["dte"] <= b_max):
                funnel["drop_no_dte_or_chain"] += 1
                continue

            if s["iv_pct"] is not None:
                daily_iv_to_log[s["ticker"]] = s["iv_pct"]

            s["options_flow"] = opt_info["flow_str"]
            s["flow_conflict"] = bool(opt_info.get("flow_conflict", False))
            s["total_flow_vol"] = opt_info.get("total_flow_vol", 0)
            s["exp_move_dte_pct"] = opt_info["exp_move_dte_pct"]
            s["exp_move_src"] = opt_info["exp_move_src"]
            s["pc_vol_ratio"] = opt_info["pc_vol_ratio"]
            s["call_wall"] = opt_info["call_wall"]
            s["put_wall"] = opt_info["put_wall"]

            s["hv_30"] = vol_m["hv_30"]
            s["iv_hv_ratio"] = vol_m["iv_hv_ratio"]
            s["hv_rank_1y"] = vol_m["hv_rank_1y"]
            s["iv_pct_rank_hist"] = _get_hist_iv_percentile(s["ticker"], s["iv_pct"])
            s["iv_rank"] = vol_m["iv_rank"]

            _, rs_lbl = get_rs_vs_spy(df_1d, s["direction"])
            s["rs_vs_spy"] = rs_lbl

            dctx = get_daily_context(df_1d, s["current_price"])
            s["atr_14_pct"] = dctx["atr_14_pct"]
            s["ma50_pct"] = dctx["ma50_pct"]
            s["ma200_pct"] = dctx["ma200_pct"]
            s["open_gap_pct"] = dctx["open_gap_pct"]

            s["best_option_play"] = opt_res["play_text"]
            s["action_status"] = opt_res["action_status"]
            s["opt_structure"] = opt_res["opt_structure"]
            s["opt_exp"] = opt_res["opt_exp"]
            s["opt_dte"] = opt_res["dte"]
            s["opt_type"] = opt_res["opt_type"]
            s["opt_long_strike"] = opt_res["opt_long_strike"]
            s["opt_short_strike"] = opt_res["opt_short_strike"]
            s["moneyness_pct"] = opt_res["moneyness_pct"]
            s["debit_pct_of_width"] = opt_res["debit_pct_of_width"]
            s["opt_bid"] = opt_res["opt_bid"]
            s["opt_ask"] = opt_res["opt_ask"]
            s["opt_mid"] = opt_res["opt_mid"]
            s["opt_vol"] = opt_res["opt_vol"]
            s["short_leg_oi"] = opt_res["short_leg_oi"]
            s["short_leg_vol"] = opt_res["short_leg_vol"]
            s["short_leg_bid"] = opt_res["short_leg_bid"]
            s["short_leg_ask"] = opt_res["short_leg_ask"]
            s["short_leg_spread_pct"] = opt_res["short_leg_spread_pct"]
            s["net_spread_slippage_pct"] = opt_res["net_spread_slippage_pct"]
            s["max_profit"] = opt_res["max_profit"]
            s["debit_rr_ratio"] = opt_res["debit_rr_ratio"]
            s["wide_leg"] = opt_res["wide_leg"]
            s["be_pct"] = opt_res["be_pct"]
            s["be_vs_exp_dte"] = opt_res["be_vs_exp_dte"]
            s["pop_approx"] = opt_res["pop_approx"]
            s["be_in_atrs"] = (
                round(abs(s["be_pct"]) / s["atr_14_pct"], 2)
                if (s["be_pct"] is not None and s["atr_14_pct"] and s["atr_14_pct"] > 0)
                else None
            )
            s["oi"] = opt_res["oi"]
            s["vol_oi_num"] = opt_res["vol_oi_num"]
            s["vol_oi_ratio"] = opt_res["vol_oi_ratio"]
            s["spread_pct"] = opt_res["spread_pct"]
            s["delta"] = opt_res["delta"]
            s["gamma"] = opt_res["gamma"]
            s["theta"] = opt_res["theta"]
            s["theta_pct_daily"] = opt_res["theta_pct_daily"]
            s["vega"] = opt_res["vega"]
            s["edge_check"] = opt_res["edge_check"]

            severe_quote_markers = ("Bad Quote!", "Below Intrinsic!", "Stub Quote!", "Strike Far!", "Strike Delta!", "Zero Vol!", "Skewed Debit!")
            max_sprd_allowed = (
                ACTIONABLE_OUTRIGHT_MAX_SPREAD_PCT
                if s.get("opt_structure") == "OUTRIGHT"
                else ACTIONABLE_MAX_SPREAD_PCT
            )
            low_oi_fail = (s.get("oi") is None or s["oi"] < use_min_oi)
            zero_vol_fail = (s.get("opt_vol") == 0)
            sprd_fail = (s.get("spread_pct") is not None and s["spread_pct"] > max_sprd_allowed)
            slip_fail = (s.get("net_spread_slippage_pct") is not None and s["net_spread_slippage_pct"] > ACTIONABLE_MAX_SLIP_PCT)
            strike_fail = (s.get("moneyness_pct") is not None and abs(s["moneyness_pct"]) > MAX_MONEYNESS_PCT)
            debit_w_fail = (
                s.get("opt_structure") == "DEBIT_SPREAD"
                and (s.get("debit_pct_of_width") is None or not (MIN_DEBIT_PCT_WIDTH <= s["debit_pct_of_width"] <= MAX_DEBIT_PCT_WIDTH))
            )
            marker_fail = any(m in s["best_option_play"] for m in severe_quote_markers)
            has_severe_quote = low_oi_fail or zero_vol_fail or sprd_fail or slip_fail or strike_fail or debit_w_fail or marker_fail

            if has_severe_quote and s["action_status"] != "CAUTION_EARNINGS":
                s["action_status"] = "CAUTION_QUOTE"

            bad_markers = ("Wide Sprd!", "Low OI!", "Sprd N/A", "Bad Quote!", "Below Intrinsic!", "Stub Quote!", "High Slip ", "Strike Far!", "Zero Vol!", "Skewed Debit!")
            if HIDE_ILLIQUID_PLAYS and (not opt_res["is_liquid_valid"] or any(m in s["best_option_play"] for m in bad_markers)):
                funnel["drop_illiquid"] += 1
                continue

            sr_lbl, nearest_sr, dist_to_sr_pct = get_sr_context(df_1d, s["current_price"], s["direction"], s["be_pct"])
            s["sr_check"] = sr_lbl
            s["sr_price"] = nearest_sr
            s["dist_to_sr_pct"] = dist_to_sr_pct

            lvl = compute_trade_levels(
                s["current_price"],
                s["p2_price"],
                s["direction"],
                df_1d,
                nearest_sr,
                opt_info.get("exp_move_dte_pct"),
                opt_res["dte"],
                s["iv_pct"],
            )
            s.update(lvl)

            s["opt_rr_to_t1"] = None
            s["opt_rr_to_t2"] = None
            if s["opt_mid"] is not None and s["opt_mid"] >= MIN_OPTION_MID and s["opt_long_strike"] is not None:
                for t_key, rr_key in (("target_1", "opt_rr_to_t1"), ("target_2", "opt_rr_to_t2")):
                    t_px = s.get(t_key)
                    if t_px is not None:
                        if s["opt_type"] == "C":
                            intrinsic_at_t = max(0.0, t_px - s["opt_long_strike"])
                            if s["opt_structure"] == "DEBIT_SPREAD" and s["opt_short_strike"] is not None:
                                intrinsic_at_t = min(intrinsic_at_t, max(0.0, s["opt_short_strike"] - s["opt_long_strike"]))
                        else:
                            intrinsic_at_t = max(0.0, s["opt_long_strike"] - t_px)
                            if s["opt_structure"] == "DEBIT_SPREAD" and s["opt_short_strike"] is not None:
                                intrinsic_at_t = min(intrinsic_at_t, max(0.0, s["opt_long_strike"] - s["opt_short_strike"]))
                        net_pl = intrinsic_at_t - s["opt_mid"]
                        s[rr_key] = round(net_pl / s["opt_mid"], 2)

            is_overextended = (
                (not s.get("bos_confirmed_flag"))
                and s.get("dist_to_bos_pct") is not None
                and s["dist_to_bos_pct"] > MAX_DIST_TO_BOS_PCT
            )
            if is_overextended and s["action_status"] in ("READY_PENDING_BOS", "EARLY"):
                s["action_status"] = "OVEREXTENDED"

            wall_dist_pct = None
            if s["signal"].startswith("BULLISH") and s.get("call_wall") and s["current_price"] > 0:
                wall_dist_pct = ((s["call_wall"] - s["current_price"]) / s["current_price"]) * 100.0
            elif s["signal"].startswith("BEARISH") and s.get("put_wall") and s["current_price"] > 0:
                wall_dist_pct = ((s["current_price"] - s["put_wall"]) / s["current_price"]) * 100.0

            sr_blocked = (
                s.get("sr_check", "").startswith("WALL!")
                or (s.get("dist_to_sr_pct") is not None and s["dist_to_sr_pct"] < ACTIONABLE_MIN_SR_DIST_PCT)
            )
            dealer_wall_blocked = (wall_dist_pct is not None and wall_dist_pct < ACTIONABLE_MIN_WALL_DIST_PCT)

            if s["action_status"] == "READY_PENDING_BOS" and (sr_blocked or dealer_wall_blocked):
                s["action_status"] = "WALL_BLOCKED"

            eval_rr = s.get("opt_rr_to_t1") if is_short_dte else s.get("opt_rr_to_t2")
            min_rr = ACTIONABLE_MIN_OPT_RR_T1 if is_short_dte else SWING_POS_MIN_OPT_RR_T2

            if bucket_name in ("SWING_15_45", "POS_45_60") and s["action_status"] in ("TRIGGERED", "READY_PENDING_BOS"):
                if eval_rr is not None and eval_rr < min_rr:
                    s["action_status"] = "WATCH_RR"

            if s["action_status"] == "TRIGGERED":
                if sr_blocked or dealer_wall_blocked:
                    s["action_status"] = "WALL_BLOCKED"
                elif eval_rr is not None and eval_rr < min_rr:
                    s["action_status"] = "WATCH_RR"
                elif s.get("rvol") is not None and s["rvol"] < LOW_RVOL_HARD_GATE:
                    s["action_status"] = "WAIT_VOL"
                elif s.get("opt_structure") == "OUTRIGHT" and s.get("adx_14") is not None and s["adx_14"] < ADX_CHOP_THRESHOLD:
                    s["action_status"] = "WAIT_CHOP"
                elif s.get("candle_tag") == "REJECT_WICK":
                    s["action_status"] = "WAIT_CANDLE"

            # Decoupled chart_status + risk_flags
            chart_status, risk_flags = build_split_status(
                bos_confirmed=bool(s.get("bos_confirmed_flag")),
                ma_yes=("(YES)" in s["ma_confirm"]),
                overextended=is_overextended,
                wall_blocked=(sr_blocked or dealer_wall_blocked),
                earn_buffer_days=earn.get("earn_buffer_days"),
                quote_bad=has_severe_quote,
                market_open=market_open,
            )
            s["chart_status"] = chart_status
            s["risk_flags"] = risk_flags

            s["earnings_info"] = earn["summary"]
            s["earn_in_dte"] = earn["earn_in_dte"]
            s["days_to_earnings"] = earn["days_to_earnings"]
            s["earn_buffer_days"] = earn["earn_buffer_days"]
            s["days_to_ex_div"] = earn["days_to_ex_div"]
            s["earnings_implied_move_pct"] = earn["earnings_implied_move_pct"]
            s["short_pct_float"] = get_short_pct_float(s["ticker"])

            s["mkt_trend"] = mkt_trend
            s["sector_trend"] = get_sector_trend(s["ticker"])
            s["vix_level"] = vix_level
            s["vix_5d_chg_pct"] = vix_5d_chg_pct
            s["quote_status"] = quote_status
            s["market_open"] = market_open
            s["quote_is_stale"] = not market_open

            blk: list[str] = []
            if earn.get("earn_in_dte"):
                blk.append("EARN_IN_DTE")
            elif earn.get("earn_buffer_days") is not None and 0 < earn["earn_buffer_days"] < MIN_EARN_BUFFER_DAYS:
                blk.append(f"EARN_TIGHT_{earn['earn_buffer_days']}d")
            if slip_fail:
                blk.append(f"SLIP_{s['net_spread_slippage_pct']:.0f}%")
            if sprd_fail:
                blk.append(f"SPRD_{s['spread_pct']:.0f}%")
            if low_oi_fail:
                blk.append(f"LOW_OI_{s['oi']}")
            if zero_vol_fail:
                blk.append("ZERO_VOL")
            if strike_fail:
                blk.append(f"STRIKE_FAR_{s['moneyness_pct']:+.1f}%")
            if debit_w_fail:
                blk.append("BAD_DEBIT_WIDTH")
            if marker_fail and not (zero_vol_fail or strike_fail or debit_w_fail):
                blk.append("BAD_QUOTE")
            if is_short_dte and s.get("opt_rr_to_t1") is not None and s["opt_rr_to_t1"] < ACTIONABLE_MIN_OPT_RR_T1:
                blk.append(f"RR_T1_{s['opt_rr_to_t1']:.2f}")
            elif (not is_short_dte) and s.get("opt_rr_to_t2") is not None and s["opt_rr_to_t2"] < SWING_POS_MIN_OPT_RR_T2:
                blk.append(f"RR_T2_{s['opt_rr_to_t2']:.2f}")
            if is_overextended:
                blk.append(f"OVEREXT_{s['dist_to_bos_pct']:.1f}%")
            if s.get("sr_check") == "SHORT_HIST":
                blk.append("SHORT_HIST")
            if sr_blocked:
                blk.append("WALL_SR")
            if dealer_wall_blocked:
                blk.append("WALL_DEALER")
            if s.get("rvol") is not None and s["rvol"] < LOW_RVOL_HARD_GATE:
                blk.append(f"LOW_RVOL_{s['rvol']:.2f}")
            if s.get("flow_conflict"):
                blk.append("FLOW_CONFLICT")
            elif "FLOW_THIN" in s["options_flow"]:
                blk.append("FLOW_THIN")
            if s.get("candle_tag") == "REJECT_WICK":
                blk.append("REJECT_WICK")
            if s.get("opt_structure") == "OUTRIGHT" and s.get("adx_14") is not None and s["adx_14"] < ADX_CHOP_THRESHOLD:
                blk.append("CHOP_ADX")
            mkt_dir = "BULLISH" if s["signal"].startswith("BULLISH") else "BEARISH"
            if ("BULLISH" in mkt_trend or "BEARISH" in mkt_trend) and mkt_dir not in mkt_trend:
                blk.append("COUNTER_MKT")
            if not market_open:
                blk.append("AFTER_HOURS")
            s["blockers"] = " | ".join(blk) if blk else "CLEAN"

            s["score"] = compute_score(s)
            # Only apply the hard quote score cap during live market hours
            if has_severe_quote and market_open:
                s["score"] = min(s["score"], HARD_QUOTE_SCORE_CAP)
            elif is_overextended:
                s["score"] = min(s["score"], OVEREXTENDED_SCORE_CAP)

            s["scanned_at"] = now_utc

            sig_id = f"{s['ticker']}_{bucket_name}_{s['timeframe']}_{s['signal']}_{s['div_type']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
            if sig_id not in seen:
                s["is_new"] = True
                s["first_seen_price"] = s["current_price"]
                s["pct_since_signal"] = 0.0
                s["hours_since_seen"] = 0.0
                seen[sig_id] = {"first_seen_at": now_utc, "first_seen_price": s["current_price"]}
                seen_dirty = True
                new_signals_count += 1
            else:
                s["is_new"] = False
                meta = seen.get(sig_id, {})
                fsp = _safe_float(meta.get("first_seen_price"), None)
                fsa = meta.get("first_seen_at")
                if fsp is None:
                    fsp = s["current_price"]
                    seen[sig_id] = {"first_seen_at": fsa or now_utc, "first_seen_price": fsp}
                    seen_dirty = True
                s["first_seen_price"] = round(fsp, 2)
                s["pct_since_signal"] = round(((s["current_price"] - fsp) / fsp) * 100.0, 2) if fsp > 0 else 0.0
                hours_elapsed = None
                if isinstance(fsa, str):
                    try:
                        fsa_dt = datetime.strptime(fsa, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
                        hours_elapsed = round(max(0.0, (now_dt - fsa_dt).total_seconds() / 3600.0), 1)
                    except Exception:
                        hours_elapsed = None
                s["hours_since_seen"] = hours_elapsed

            filtered_signals.append(s)
            funnel["kept"] += 1

    _append_iv_log(daily_iv_to_log)
    print("FUNNEL:", dict(funnel))

    cols = [
        "score", "action_status", "chart_status", "risk_flags", "blockers", "p2_stale_flag",
        "dte_bucket", "is_best_tf_for_ticker",
        "ticker", "timeframe", "signal", "div_type", "mtf_confluence",
        "bos_confirm", "dist_to_bos_pct", "bos_confirmed_flag",
        "ma_confirm", "sr_check", "vol_confirm", "low_rvol_mode",
        "iv_rank", "rs_vs_spy",
        "stop_loss", "target_1", "t1_prob", "target_2", "t2_prob", "target_3", "t3_prob",
        "rr_ratio", "opt_rr_to_t1", "opt_rr_to_t2",
        "vol_oi_ratio", "flow_conflict", "total_flow_vol", "options_flow", "best_option_play", "edge_check", "earnings_info",
        "mkt_trend", "sector_trend", "pct_from_p2", "age_label",
        "iv_pct", "iv_skew", "be_pct", "pop_approx", "oi", "spread_pct",
        "delta", "theta", "vega", "current_price", "current_rsi",
        "quote_status", "quote_is_stale", "scanned_at", "is_new", "hours_since_seen",
        "hv_30", "iv_hv_ratio", "hv_rank_1y", "iv_pct_rank_hist",
        "exp_move_dte_pct", "exp_move_src", "be_vs_exp_dte",
        "opt_structure", "opt_exp", "opt_dte", "opt_type", "opt_long_strike", "opt_short_strike",
        "moneyness_pct", "debit_pct_of_width",
        "opt_bid", "opt_ask", "opt_mid", "opt_vol", "vol_oi_num",
        "short_leg_oi", "short_leg_vol", "short_leg_bid", "short_leg_ask", "short_leg_spread_pct",
        "net_spread_slippage_pct", "max_profit", "debit_rr_ratio", "wide_leg",
        "gamma", "theta_pct_daily",
        "p2_price", "bos_level", "sr_price", "dist_to_sr_pct", "atr_14_pct", "be_in_atrs",
        "first_seen_price", "pct_since_signal", "div_rsi_delta", "pivot_bars_apart", "rvol", "p2_vol_ratio",
        "days_to_earnings", "earn_buffer_days", "earnings_implied_move_pct", "days_to_ex_div", "market_open",
        "vix_level", "vix_5d_chg_pct", "ma50_pct", "ma200_pct", "short_pct_float",
        "pc_vol_ratio", "call_wall", "put_wall",
        "adx_14", "plus_di", "minus_di", "bbw_pct", "bbw_state",
        "vwap_dist_pct", "close_loc_pct", "candle_tag", "open_gap_pct",
    ]
    if filtered_signals:
        df_out = pd.DataFrame(filtered_signals)
        # Enforce a single consistent direction per ticker across DTE buckets + compute p2_stale_flag
        df_out = enforce_one_direction_per_ticker(df_out)
        df_out = df_out.sort_values(by=["score", "confluence_count"], ascending=[False, False])
        df_out["is_best_tf_for_ticker"] = ~df_out.duplicated(subset=["ticker", "dte_bucket"], keep="first")
        if KEEP_BEST_TF_ONLY:
            df_out = df_out[df_out["is_best_tf_for_ticker"] == True].copy()

        df_out = df_out[cols]
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Found {len(df_out)} unique setup(s) across 7-60 DTE ({new_signals_count} new) — saved to {OUTPUT_CSV}:\n")
        print(
            df_out[
                ["score", "chart_status", "risk_flags", "dte_bucket", "ticker", "timeframe", "signal", "moneyness_pct", "debit_pct_of_width", "opt_rr_to_t2", "net_spread_slippage_pct", "total_flow_vol", "blockers"]
            ].head(25).to_string(index=False)
        )
    else:
        pd.DataFrame(columns=cols).to_csv(OUTPUT_CSV, index=False)
        print(f"No qualifying 7-60 DTE RSI divergences found — empty header CSV saved to {OUTPUT_CSV}.")

    if seen_dirty:
        save_seen(seen)


if __name__ == "__main__":
    main()
