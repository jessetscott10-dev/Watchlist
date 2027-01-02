import json
import math
import os
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import yfinance as yf

# Unusual Whales API setup (reads from GitHub Actions secret UW_API_KEY)
UW_API_KEY = os.getenv("UW_API_KEY", "").strip()
UW_BASE_URL = "https://api.unusualwhales.com"
UW_SLEEP_SEC = 0.25
UW_MIN_NET_PREM_M = 0.025  # $25K in millions; ignore tiny noise when scoring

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
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "INTC": "XLK", "NOW": "XLK",
    "AMD": "XLK", "SNDK": "XLK", "MU": "XLK", "ORCL": "XLK", "PLTR": "XLK",
    "CRM": "XLK", "SNOW": "XLK", "ACN": "XLK", "IBM": "XLK", "ADBE": "XLK",
    "NBIS": "XLK", "CRWV": "XLK", "AVGO": "XLK", "QCOM": "XLK", "MRVL": "XLK",
    "PANW": "XLK", "MSTR": "XLK",
    "META": "XLC", "NFLX": "XLC", "GOOGL": "XLC", "TTD": "XLC", "RBLX": "XLC",
    "AMZN": "XLY", "NKE": "XLY", "HD": "XLY", "MCD": "XLY", "POOL": "XLY",
    "LULU": "XLY", "BABA": "XLY", "TSLA": "XLY", "CVNA": "XLY",
    "TGT": "XLP", "CAG": "XLP", "KHC": "XLP", "CLX": "XLP", "PEP": "XLP",
    "CELH": "XLP", "WMT": "XLP", "DEO": "XLP", "MO": "XLP", "COST": "XLP",
    "UNH": "XLV", "PFE": "XLV", "MRK": "XLV", "NVO": "XLV", "LLY": "XLV", "MRNA": "XLV",
    "JPM": "XLF", "C": "XLF", "RKT": "XLF", "REFI": "XLF", "COIN": "XLF",
    "HOOD": "XLF", "SOFI": "XLF", "XYZ": "XLF", "BAC": "XLF", "GS": "XLF", "V": "XLF",
    "NOG": "XLE", "CVX": "XLE", "XOM": "XLE",
    "RKLB": "XLI", "FDX": "XLI", "BA": "XLI", "LMT": "XLI", "DE": "XLI", "BE": "XLI", "NOC": "XLI",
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
STALE_P2_DAYS_INTRADAY = 5.0
STALE_P2_WEEKS_WEEKLY = 5.0

RISK_FREE_RATE = 0.04
MIN_DTE_FLOOR = 7
MAX_DTE_CAP = 60

DTE_BUCKETS = [
    ("SHORT_7_14", 7, 14, 10),
    ("SWING_15_45", 15, 44, 30),
    ("POS_45_60", 45, 60, 50),
]

SHORT_MAX_SPREAD_PCT = 6.0
SHORT_MAX_NET_SLIPPAGE_PCT = 8.0
SHORT_MIN_OI = 200
SHORT_MIN_POP_PCT = 40.0
SHORT_REQUIRE_ACTIONABLE = True

MAX_SPREAD_PCT = 10.0
MAX_NET_SPREAD_SLIPPAGE_PCT = 10.0
ACTIONABLE_MAX_SPREAD_PCT = 15.0
ACTIONABLE_OUTRIGHT_MAX_SPREAD_PCT = 10.0
ACTIONABLE_MAX_SLIP_PCT = 15.0
ACTIONABLE_MIN_WALL_DIST_PCT = 2.0
ACTIONABLE_MIN_OPT_RR_T1 = 0.50
ACTIONABLE_MIN_RVOL = 0.75

# Hard Ranking Cap for Unfillable Contracts (sinks cleanly to bottom)
HARD_CAP_MAX_SPREAD_PCT = 20.0
HARD_CAP_MIN_OI = 50
HARD_CAP_MAX_SCORE = 0
STALE_P2_PENALTY = 8
FLOW_CONFLICT_PENALTY = 6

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

# Redundant or currently empty columns dropped from the exported CSV
DROP_EXPORT_COLS = [
    "sig_id",
    "is_best_tf_for_ticker",
    "iv_pct_rank_hist",
    "days_to_ex_div",
]

NO_EARNINGS_TICKERS = {
    "QQQ", "IWM", "SPY", "XLE", "XLF", "TLT", "DIA", "REMX", "GLD", "SLV",
    "USO", "SPCX", "HYG", "JNK", "BTC-USD", "ETH-USD", "SOL-USD", "^VIX", "DX-Y.NYB",
    "IBIT", "SMH",
}
NO_OPTIONS_TICKERS = {"^VIX", "DX-Y.NYB", "BTC-USD", "ETH-USD", "SOL-USD", "HYG", "JNK"}

OUTPUT_CSV = "output/rsi_divergences.csv"
SEEN_FILE = "seen_multi_rsi.json"
IV_LOG_FILE = "iv_log.csv"
OUTCOMES_FILE = "signal_outcomes.csv"
TF_ORDER = {"30M": 0, "1H": 1, "2H": 2, "4H": 3, "1D": 4, "1W": 5}

_flow_cache: dict[tuple[str, str], dict] = {}
_uw_cache: dict[str, dict] = {}
_uw_alerts_by_ticker: dict[str, dict] = {}
_uw_market_tide: dict = {"uw_mkt_tide_net_m": None, "uw_mkt_tide_dir": "N/A"}
_chain_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
_expiries_cache: dict[str, tuple[str, ...]] = {}
_calendar_cache: dict[str, dict[str, date | None]] = {}
_earnings_info_cache: dict[tuple[str, int], dict] = {}
_sector_trend_cache: dict[str, str] = {}
_daily_df_cache: dict[str, pd.DataFrame] = {}
_short_interest_cache: dict[str, float | None] = {}
_spy_ret_20d: float | None = None
_iv_log_df: pd.DataFrame | None = None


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


def _to_m(val: float | None, decimals: int = 2) -> float | None:
    if val is None:
        return None
    return round(val / 1e6, decimals)


def _first_num(d: dict, keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in d and d[k] is not None:
            v = _safe_float(d[k], None)
            if v is not None:
                return v
    return None


def _uw_get(path: str, params: dict | None = None) -> dict | None:
    if not UW_API_KEY:
        return None
    headers = {
        "Authorization": f"Bearer {UW_API_KEY}",
        "Accept": "application/json",
    }
    try:
        r = requests.get(f"{UW_BASE_URL}{path}", headers=headers, params=params, timeout=10)
        if r.status_code == 200:
            return r.json()
        print(f"UW API {r.status_code} on {path}")
    except Exception as e:
        print(f"UW API error on {path}: {e}")
    return None


def fetch_uw_market_context() -> None:
    """Runs once per scan: Market Tide + Live Flow Alerts grouped by ticker."""
    global _uw_market_tide, _uw_alerts_by_ticker
    if not UW_API_KEY:
        return

    # 1. Market Tide (full-day sum of net call & put premium)
    tide_data = _uw_get("/api/market/market-tide")
    if tide_data and isinstance(tide_data.get("data"), list) and tide_data["data"]:
        c_sum = sum(_safe_float(t.get("net_call_premium"), 0.0) or 0.0 for t in tide_data["data"])
        p_sum = sum(_safe_float(t.get("net_put_premium"), 0.0) or 0.0 for t in tide_data["data"])
        net_tide = c_sum - p_sum
        _uw_market_tide = {
            "uw_mkt_tide_net_m": _to_m(net_tide),
            "uw_mkt_tide_dir": "BULL" if net_tide > 0 else ("BEAR" if net_tide < 0 else "NEUTRAL"),
        }

    # 2. Live Flow Alerts (sweeps & blocks; API caps response at 200 records)
    time.sleep(UW_SLEEP_SEC)
    alerts_data = _uw_get("/api/option-trades/flow-alerts", params={"limit": 200})
    grouped: dict[str, dict] = {}
    if alerts_data and isinstance(alerts_data.get("data"), list):
        for a in alerts_data["data"]:
            tk = str(a.get("ticker", "") or a.get("ticker_symbol", "")).upper().strip()
            if not tk:
                continue
            rec = grouped.setdefault(tk, {"count": 0, "bull_prem": 0.0, "bear_prem": 0.0})
            rec["count"] += 1
            prem = _first_num(a, ("total_premium", "premium")) or 0.0
            sent = str(a.get("sentiment", "") or a.get("direction", "") or "").lower()
            opt_t = str(a.get("type", "") or a.get("put_call", "") or "").lower()
            if "bull" in sent or (not sent and "call" in opt_t):
                rec["bull_prem"] += prem
            elif "bear" in sent or (not sent and "put" in opt_t):
                rec["bear_prem"] += prem
    _uw_alerts_by_ticker = grouped


def get_uw_flow_snapshot(ticker: str, current_price: float = 0.0) -> dict:
    empty = {
        "uw_call_prem_m": None,
        "uw_put_prem_m": None,
        "uw_net_prem_m": None,
        "uw_prem_bias_pct": None,
        "uw_flow_align": "N/A",
        "uw_call_gex_m": None,
        "uw_put_gex_m": None,
        "uw_net_gex_m": None,
        "uw_gex_regime": "N/A",
        "uw_charm_m": None,
        "uw_vanna_m": None,
        "uw_iv_rank": None,
        "uw_dp_notional_m": None,
        "uw_dp_count": 0,
        "uw_dp_vwap": None,
        "uw_dp_dist_pct": None,
        "uw_alert_count": 0,
        "uw_alert_bull_prem_m": 0.0,
        "uw_alert_bear_prem_m": 0.0,
        "uw_alert_bias": "NONE",
        "uw_alert_conflict": False,
        "uw_mkt_tide_net_m": _uw_market_tide["uw_mkt_tide_net_m"],
        "uw_mkt_tide_dir": _uw_market_tide["uw_mkt_tide_dir"],
    }
    if not UW_API_KEY or ticker in NO_OPTIONS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return empty
    if ticker in _uw_cache:
        return _uw_cache[ticker]

    if ticker in _uw_alerts_by_ticker:
        al = _uw_alerts_by_ticker[ticker]
        empty["uw_alert_count"] = al["count"]
        empty["uw_alert_bull_prem_m"] = _to_m(al["bull_prem"])
        empty["uw_alert_bear_prem_m"] = _to_m(al["bear_prem"])
        empty["uw_alert_bias"] = "BULL" if al["bull_prem"] > al["bear_prem"] else ("BEAR" if al["bear_prem"] > al["bull_prem"] else "MIXED")

    # 1. Full-day cumulative net premium ticks (stored in $M)
    time.sleep(UW_SLEEP_SEC)
    prem_data = _uw_get(f"/api/stock/{ticker}/net-prem-ticks")
    if prem_data and isinstance(prem_data.get("data"), list) and prem_data["data"]:
        c_prem = sum(_safe_float(t.get("net_call_premium"), 0.0) or 0.0 for t in prem_data["data"])
        p_prem = sum(_safe_float(t.get("net_put_premium"), 0.0) or 0.0 for t in prem_data["data"])
        net = c_prem - p_prem
        gross = abs(c_prem) + abs(p_prem)
        empty["uw_call_prem_m"] = _to_m(c_prem)
        empty["uw_put_prem_m"] = _to_m(p_prem)
        empty["uw_net_prem_m"] = _to_m(net, 3)
        empty["uw_prem_bias_pct"] = round((net / gross) * 100.0, 1) if gross > 0 else 0.0
        empty["uw_flow_align"] = "BULL" if net > 0 else ("BEAR" if net < 0 else "NEUTRAL")

    # Flag when global flow alerts disagree with full-day net premium
    if empty["uw_alert_bias"] in ("BULL", "BEAR") and empty["uw_flow_align"] in ("BULL", "BEAR"):
        empty["uw_alert_conflict"] = empty["uw_alert_bias"] != empty["uw_flow_align"]

    # 2. Greek exposure (dealer GEX + charm + vanna in $M + regime)
    time.sleep(UW_SLEEP_SEC)
    gex_data = _uw_get(f"/api/stock/{ticker}/greek-exposure")
    if gex_data and isinstance(gex_data.get("data"), list) and gex_data["data"]:
        g_last = gex_data["data"][-1]
        cg = _first_num(g_last, ("call_gamma",))
        pg = _first_num(g_last, ("put_gamma",))
        empty["uw_call_gex_m"] = _to_m(cg)
        empty["uw_put_gex_m"] = _to_m(pg)
        if cg is not None and pg is not None:
            net_gex = cg + pg
            empty["uw_net_gex_m"] = _to_m(net_gex)
            empty["uw_gex_regime"] = "POS_GAMMA" if net_gex > 0 else ("NEG_GAMMA" if net_gex < 0 else "NEUTRAL")
        c_ch = _first_num(g_last, ("call_charm",))
        p_ch = _first_num(g_last, ("put_charm",))
        if c_ch is not None and p_ch is not None:
            empty["uw_charm_m"] = _to_m(c_ch + p_ch)
        c_vn = _first_num(g_last, ("call_vanna",))
        p_vn = _first_num(g_last, ("put_vanna",))
        if c_vn is not None and p_vn is not None:
            empty["uw_vanna_m"] = _to_m(c_vn + p_vn)

    # 3. True 1-year IV Rank
    time.sleep(UW_SLEEP_SEC)
    ivr_data = _uw_get(f"/api/stock/{ticker}/iv-rank")
    if ivr_data and isinstance(ivr_data.get("data"), list) and ivr_data["data"]:
        last_ivr = ivr_data["data"][-1]
        val = _first_num(last_ivr, ("iv_rank_1y", "iv_rank"))
        if val is not None:
            empty["uw_iv_rank"] = round(val * 100.0 if 0.0 <= val <= 1.0 else val, 1)

    # 4. Dark Pool prints (notional in $M)
    time.sleep(UW_SLEEP_SEC)
    dp_data = _uw_get(f"/api/darkpool/{ticker}", params={"limit": 50})
    if dp_data and isinstance(dp_data.get("data"), list) and dp_data["data"]:
        tot_notional = 0.0
        tot_size = 0.0
        dp_count = 0
        for p in dp_data["data"]:
            px = _first_num(p, ("price",)) or 0.0
            sz = _first_num(p, ("size",)) or 0.0
            if px > 0 and sz > 0:
                tot_notional += px * sz
                tot_size += sz
                dp_count += 1
        if dp_count > 0 and tot_size > 0:
            dp_vwap = tot_notional / tot_size
            empty["uw_dp_notional_m"] = _to_m(tot_notional)
            empty["uw_dp_count"] = dp_count
            empty["uw_dp_vwap"] = round(dp_vwap, 2)
            if current_price > 0:
                empty["uw_dp_dist_pct"] = round(((current_price - dp_vwap) / dp_vwap) * 100.0, 2)

    _uw_cache[ticker] = empty
    return empty


def compute_flow_verdict(signal: str, yf_flow_str: str, uw_net_prem_m: float | None, uw_flow_align: str) -> str:
    """Single summary verdict combining Yahoo P/C volume and UW full-day net premium."""
    is_bull = "BULLISH" in signal
    sig_dir = "BULL" if is_bull else "BEAR"
    yf_aligned = yf_flow_str.startswith("ALIGNED")
    has_uw_conv = uw_net_prem_m is not None and abs(uw_net_prem_m) >= UW_MIN_NET_PREM_M
    uw_aligned = has_uw_conv and (uw_flow_align == sig_dir)
    uw_opposed = has_uw_conv and uw_flow_align in ("BULL", "BEAR") and (uw_flow_align != sig_dir)

    if yf_aligned and uw_aligned:
        return "STRONG_ALIGN"
    if uw_aligned:
        return "UW_CONFIRM"
    if yf_aligned and uw_opposed:
        return "TRAP_RISK"
    return "NO_FLOW"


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
    h, l = df["High"], df["Low"]
    prev_h, prev_l, prev_c = h.shift(1), l.shift(1), df["Close"].shift(1)
    up_move, down_move = h - prev_h, prev_l - l
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di_s = 100.0 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s.replace(0, pd.NA))
    minus_di_s = 100.0 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s.replace(0, pd.NA))
    dx = 100.0 * ((plus_di_s - minus_di_s).abs() / (plus_di_s + minus_di_s).replace(0, pd.NA))
    adx_s = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return {
        "adx": round(float(adx_s.iloc[-1]), 1) if pd.notna(adx_s.iloc[-1]) else None,
        "plus_di": round(float(plus_di_s.iloc[-1]), 1) if pd.notna(plus_di_s.iloc[-1]) else None,
        "minus_di": round(float(minus_di_s.iloc[-1]), 1) if pd.notna(minus_di_s.iloc[-1]) else None,
    }


def calc_bbw_squeeze(df: pd.DataFrame | None, period: int = BBW_PERIOD, lookback: int = BBW_LOOKBACK) -> tuple[float | None, str]:
    if df is None or len(df) < period + 20:
        return None, "N/A"
    c = df["Close"]
    ma, std = c.rolling(period).mean(), c.rolling(period).std()
    bbw = ((4.0 * std) / ma.replace(0, pd.NA) * 100.0).dropna()
    if len(bbw) < 20:
        return None, "N/A"
    recent = bbw.tail(lookback)
    pct_rank = float((recent <= float(recent.iloc[-1])).mean() * 100.0)
    tag = "SQUEEZE" if pct_rank <= BBW_SQUEEZE_PCT else ("EXPANDED" if pct_rank >= BBW_EXPANDED_PCT else "NORMAL")
    return round(pct_rank, 1), tag


def calc_session_vwap_dist(df_intraday: pd.DataFrame | None, current_price: float) -> float | None:
    if df_intraday is None or df_intraday.empty or "Volume" not in df_intraday.columns or current_price <= 0:
        return None
    try:
        idx_dates = pd.to_datetime(df_intraday.index).date
        today_bars = df_intraday[idx_dates == idx_dates[-1]]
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
        return round(dist, 2) if abs(dist) <= 25.0 else None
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
    df_updated.drop_duplicates(subset=["date", "ticker"], keep="last").sort_values(["date", "ticker"]).to_csv(IV_LOG_FILE, index=False)


def _get_hist_iv_percentile(ticker: str, current_iv_pct: float | None) -> float | None:
    if current_iv_pct is None or not (MIN_IV_PCT <= current_iv_pct <= MAX_IV_PCT):
        return None
    sub = _load_iv_log().loc[_load_iv_log()["ticker"] == ticker, "iv_pct"].dropna()
    return round(float((sub <= current_iv_pct).mean() * 100.0), 1) if len(sub) >= MIN_IV_LOG_DAYS else None


def update_outcomes_ledger(filtered_signals: list[dict], now_utc: str) -> None:
    cols = [
        "sig_id", "ticker", "signal", "timeframe", "dte_bucket", "first_seen_at",
        "entry_price", "target_1", "stop_loss", "pop_approx", "score_at_entry",
        "last_price", "last_checked_at", "current_pct", "best_pct_mfe", "worst_pct_mae", "outcome"
    ]
    if os.path.exists(OUTCOMES_FILE):
        try:
            df_out = pd.read_csv(OUTCOMES_FILE)
        except Exception:
            df_out = pd.DataFrame(columns=cols)
    else:
        df_out = pd.DataFrame(columns=cols)

    existing_ids = set(df_out["sig_id"].astype(str)) if not df_out.empty else set()
    new_rows = []
    for s in filtered_signals:
        sid = s.get("sig_id")
        if not sid or sid in existing_ids:
            continue
        new_rows.append({
            "sig_id": sid, "ticker": s["ticker"], "signal": s["signal"], "timeframe": s["timeframe"],
            "dte_bucket": s["dte_bucket"], "first_seen_at": now_utc, "entry_price": s["current_price"],
            "target_1": s.get("target_1"), "stop_loss": s.get("stop_loss"), "pop_approx": s.get("pop_approx"),
            "score_at_entry": s.get("score"), "last_price": s["current_price"], "last_checked_at": now_utc,
            "current_pct": 0.0, "best_pct_mfe": 0.0, "worst_pct_mae": 0.0, "outcome": "OPEN",
        })
    if new_rows:
        df_out = pd.concat([df_out, pd.DataFrame(new_rows)], ignore_index=True)

    if not df_out.empty:
        for idx, row in df_out.iterrows():
            if row["outcome"] != "OPEN":
                continue
            df_1d = _daily_df_cache.get(row["ticker"])
            if df_1d is None or df_1d.empty:
                continue
            px = float(df_1d["Close"].iloc[-1])
            entry = _safe_float(row["entry_price"], 0.0) or 0.0
            if entry <= 0:
                continue
            is_bull = "BULLISH" in str(row["signal"])
            pct = ((px - entry) / entry) * 100.0 if is_bull else ((entry - px) / entry) * 100.0
            mfe = max(_safe_float(row["best_pct_mfe"], 0.0) or 0.0, pct)
            mae = min(_safe_float(row["worst_pct_mae"], 0.0) or 0.0, pct)
            t1, sl = _safe_float(row["target_1"], None), _safe_float(row["stop_loss"], None)
            outcome = "OPEN"
            if is_bull:
                if t1 is not None and px >= t1:
                    outcome = "HIT_T1"
                elif sl is not None and px <= sl:
                    outcome = "HIT_STOP"
            else:
                if t1 is not None and px <= t1:
                    outcome = "HIT_T1"
                elif sl is not None and px >= sl:
                    outcome = "HIT_STOP"
            df_out.at[idx, "last_price"] = round(px, 2)
            df_out.at[idx, "last_checked_at"] = now_utc
            df_out.at[idx, "current_pct"] = round(pct, 2)
            df_out.at[idx, "best_pct_mfe"] = round(mfe, 2)
            df_out.at[idx, "worst_pct_mae"] = round(mae, 2)
            df_out.at[idx, "outcome"] = outcome
        df_out.to_csv(OUTCOMES_FILE, index=False)


def get_vol_metrics(df_1d: pd.DataFrame | None, current_iv_pct: float | None) -> dict:
    out = {"hv_30": None, "iv_hv_ratio": None, "hv_rank_1y": None, "iv_rank_num": None, "iv_rank": "N/A"}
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
        if current_iv_pct and hv30 > 0:
            out["iv_hv_ratio"] = round(current_iv_pct / hv30, 2)
    if len(df_1d) >= 60 and current_iv_pct and current_iv_pct > 0:
        hv20 = (log_ret.rolling(20).std() * math.sqrt(252) * 100.0).dropna()
        if not hv20.empty and float(hv20.max()) > float(hv20.min()):
            ivr = max(0.0, min(100.0, ((current_iv_pct - float(hv20.min())) / (float(hv20.max()) - float(hv20.min()))) * 100.0))
            lbl = f"{ivr:.0f} (CHEAP - Long Opt)" if ivr < 30.0 else (f"{ivr:.0f} (RICH - Spread/Wait)" if ivr >= 70.0 else f"{ivr:.0f} (MID)")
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
    if len(c) >= 50 and float(c.rolling(50).mean().iloc[-1]) > 0:
        out["ma50_pct"] = round(((current_price - float(c.rolling(50).mean().iloc[-1])) / float(c.rolling(50).mean().iloc[-1])) * 100.0, 2)
    if len(c) >= 200 and float(c.rolling(200).mean().iloc[-1]) > 0:
        out["ma200_pct"] = round(((current_price - float(c.rolling(200).mean().iloc[-1])) / float(c.rolling(200).mean().iloc[-1])) * 100.0, 2)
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
    rs = ((float(c.iloc[-1]) - float(c.iloc[-21])) / float(c.iloc[-21])) * 100.0 - _spy_ret_20d
    if direction == "bull":
        tag = "Leader" if rs >= 1.5 else ("Lagging" if rs <= -1.5 else "Inline")
    else:
        tag = "Weak" if rs <= -1.5 else ("Strong" if rs >= 1.5 else "Inline")
    return round(rs, 1), f"{rs:+.1f}% ({tag})"


def get_sr_context(df_1d: pd.DataFrame | None, current_price: float, direction: str, be_pct: float | None = None) -> tuple[str, float | None, float | None]:
    if df_1d is None or df_1d.empty or len(df_1d) < 30 or current_price <= 0:
        return "N/A", None, None
    recent = df_1d.tail(180).copy()
    levels = [(float(recent["High"].iloc[idx]), "Res") for idx in find_pivots(recent["High"], 4, 4, "high")]
    levels += [(float(recent["Low"].iloc[idx]), "Sup") for idx in find_pivots(recent["Low"], 4, 4, "low")]
    h_arr, l_arr = recent["High"].to_numpy(), recent["Low"].to_numpy()
    for i in range(1, len(recent)):
        if h_arr[i] < l_arr[i - 1] and l_arr[i - 1] > current_price:
            levels.append((float(l_arr[i - 1]), "GapFill"))
        elif l_arr[i] > h_arr[i - 1] and h_arr[i - 1] < current_price:
            levels.append((float(h_arr[i - 1]), "GapFill"))
    step = 5.0 if current_price < 50 else (10.0 if current_price < 200 else (25.0 if current_price < 500 else 50.0))
    if direction == "bull":
        levels.append((math.ceil((current_price + 0.01) / step) * step, "Round"))
        cands = [(p, lbl) for p, lbl in levels if p > current_price * 1.003]
        if not cands:
            return "CLEAR (Blue Sky)", None, None
        nearest_p, nearest_lbl = min(cands, key=lambda x: x[0])
        dist_pct = ((nearest_p - current_price) / current_price) * 100.0
        flag = "WALL! " if (dist_pct < 1.0 and be_pct is not None and dist_pct < abs(be_pct)) else ("WATCH_T1 " if dist_pct < 1.5 else "CLEAR ")
        return f"{flag}({nearest_lbl} ${nearest_p:.2f}, +{dist_pct:.1f}%)", round(nearest_p, 2), round(dist_pct, 2)
    levels.append((math.floor((current_price - 0.01) / step) * step, "Round"))
    cands = [(p, lbl) for p, lbl in levels if p < current_price * 0.997]
    if not cands:
        return "CLEAR (No Floor)", None, None
    nearest_p, nearest_lbl = max(cands, key=lambda x: x[0])
    dist_pct = ((current_price - nearest_p) / current_price) * 100.0
    flag = "WALL! " if (dist_pct < 1.0 and be_pct is not None and dist_pct < abs(be_pct)) else ("WATCH_T1 " if dist_pct < 1.5 else "CLEAR ")
    return f"{flag}({nearest_lbl} ${nearest_p:.2f}, -{dist_pct:.1f}%)", round(nearest_p, 2), round(dist_pct, 2)


def _prob_of_touch(current_price: float, target_price: float, dte: int, iv_pct: float | None) -> int | None:
    if current_price <= 0 or target_price <= 0 or dte <= 0 or not iv_pct or iv_pct <= 0:
        return None
    if target_price == current_price:
        return 100
    denom = (iv_pct / 100.0) * math.sqrt(max(dte, 1) / 365.0)
    if denom <= 0:
        return None
    prob = 2.0 * _norm_cdf(-abs(math.log(target_price / current_price)) / denom) * 100.0
    return int(round(max(1.0, min(99.0, prob))))


def compute_trade_levels(current_price: float, pivot_2_price: float, direction: str, df_1d: pd.DataFrame | None, nearest_sr: float | None, exp_dte_pct: float | None, dte: int, iv_pct: float | None) -> dict:
    if current_price <= 0:
        return {"stop_loss": None, "rr_ratio": None, "target_1": None, "t1_prob": "N/A", "target_2": None, "t2_prob": "N/A", "target_3": None, "t3_prob": "N/A"}
    atr = calc_atr(df_1d, 14)
    buf = 0.5 * atr if atr > 0 else current_price * 0.01
    move_pct = (exp_dte_pct / 100.0) if (exp_dte_pct and exp_dte_pct > 0) else (((iv_pct / 100.0) * math.sqrt(dte / 365.0)) if (iv_pct and dte > 0) else 0.05)
    if direction == "bull":
        stop = min(pivot_2_price - buf, current_price * 0.99)
        risk = current_price - stop
        exp_t2, exp_t3 = current_price * (1.0 + move_pct), current_price * (1.0 + move_pct * 1.5)
        t1 = min(nearest_sr, exp_t2) if (nearest_sr and nearest_sr > current_price) else exp_t2
        t2, t3 = max(exp_t2, t1 * 1.01), max(exp_t3, max(exp_t2, t1 * 1.01) * 1.01)
        reward = t1 - current_price
    else:
        stop = max(pivot_2_price + buf, current_price * 1.01)
        risk = stop - current_price
        exp_t2, exp_t3 = current_price * (1.0 - move_pct), current_price * (1.0 - move_pct * 1.5)
        t1 = max(nearest_sr, exp_t2) if (nearest_sr and nearest_sr < current_price) else exp_t2
        t2, t3 = min(exp_t2, t1 * 0.99), min(exp_t3, min(exp_t2, t1 * 0.99) * 0.99)
        reward = current_price - t1
    rr = (reward / risk) if risk > 0 else None
    p1, p2, p3 = _prob_of_touch(current_price, t1, dte, iv_pct), _prob_of_touch(current_price, t2, dte, iv_pct), _prob_of_touch(current_price, t3, dte, iv_pct)
    return {
        "stop_loss": round(stop, 2), "rr_ratio": round(rr, 2) if rr is not None else None,
        "target_1": round(t1, 2), "t1_prob": f"{p1}%" if p1 is not None else "N/A",
        "target_2": round(t2, 2), "t2_prob": f"{p2}%" if p2 is not None else "N/A",
        "target_3": round(t3, 2), "t3_prob": f"{p3}%" if p3 is not None else "N/A",
    }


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
        ma5, ma9, px = float(close.rolling(MA_FAST).mean().iloc[-1]), float(close.rolling(MA_SLOW).mean().iloc[-1]), float(close.iloc[-1])
        if px > ma5 and px > ma9:
            return f"BULLISH (SPY ${px:.2f} > {MA_FAST}&{MA_SLOW}MA)"
        if px < ma5 and px < ma9:
            return f"BEARISH (SPY ${px:.2f} < {MA_FAST}&{MA_SLOW}MA)"
        return f"MIXED (SPY ${px:.2f})"
    except Exception:
        return "UNKNOWN"


def get_vix_context() -> tuple[float | None, float | None]:
    try:
        df_vix = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=False)
        if df_vix.empty:
            return None, None
        close = normalize_df(df_vix)["Close"].dropna()
        if close.empty:
            return None, None
        lvl = float(close.iloc[-1])
        chg_5d = ((lvl - float(close.iloc[-6])) / float(close.iloc[-6])) * 100.0 if (len(close) >= 6 and float(close.iloc[-6]) > 0) else None
        return round(lvl, 2), (round(chg_5d, 2) if chg_5d is not None else None)
    except Exception:
        return None, None


def get_sector_trend(ticker: str) -> str:
    etf = TICKER_SECTOR.get(ticker)
    if not etf:
        return "N/A (ETF/Crypto)" if (ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD")) else "N/A"
    if etf in _sector_trend_cache:
        return _sector_trend_cache[etf]
    name = SECTOR_NAMES.get(etf, etf)
    try:
        df_sec = yf.download(etf, period="2mo", interval="1d", progress=False, auto_adjust=False)
        if df_sec.empty or len(df_sec) < MA_SLOW + 1:
            res = f"{etf} ({name}) UNKNOWN"
        else:
            close = normalize_df(df_sec)["Close"]
            ma5, ma9, px = float(close.rolling(MA_FAST).mean().iloc[-1]), float(close.rolling(MA_SLOW).mean().iloc[-1]), float(close.iloc[-1])
            res = f"{etf} ({name}) BULLISH" if (px > ma5 and px > ma9) else (f"{etf} ({name}) BEARISH" if (px < ma5 and px < ma9) else f"{etf} ({name}) MIXED")
    except Exception:
        res = f"{etf} ({name}) UNKNOWN"
    _sector_trend_cache[etf] = res
    return res


def ma_confirmation_label(price: float, ma5: float, ma9: float, direction: str) -> str:
    if direction == "bear":
        b5, b9 = price < ma5, price < ma9
        return f"BELOW {MA_FAST} & {MA_SLOW} (YES)" if (b5 and b9) else (f"BELOW {MA_FAST} only" if b5 else (f"BELOW {MA_SLOW} only" if b9 else f"NO (above {MA_FAST} & {MA_SLOW})"))
    a5, a9 = price > ma5, price > ma9
    return f"ABOVE {MA_FAST} & {MA_SLOW} (YES)" if (a5 and a9) else (f"ABOVE {MA_FAST} only" if a5 else (f"ABOVE {MA_SLOW} only" if a9 else f"NO (below {MA_FAST} & {MA_SLOW})"))


def bos_confirmation_info(df: pd.DataFrame, p1: int, p2: int, current_price: float, direction: str) -> tuple[str, float | None]:
    if p2 - p1 < 2:
        return "N/A", None
    between = df.iloc[p1 + 1 : p2]
    if direction == "bear":
        mid_low = float(between["Low"].min())
        return (f"CONFIRMED (< ${mid_low:.2f})" if current_price < mid_low else f"PENDING (Watch < ${mid_low:.2f})"), round(mid_low, 2)
    mid_high = float(between["High"].max())
    return (f"CONFIRMED (> ${mid_high:.2f})" if current_price > mid_high else f"PENDING (Watch > ${mid_high:.2f})"), round(mid_high, 2)


def vol_confirmation_info(df: pd.DataFrame, p1: int, p2: int, last_idx: int) -> tuple[str, float | None, float | None]:
    if "Volume" not in df.columns or df["Volume"].isna().all() or last_idx < 1:
        return "N/A", None, None
    v1, v2 = float(df.loc[p1, "Volume"] or 0.0), float(df.loc[p2, "Volume"] or 0.0)
    p2_vol_ratio = (v2 / v1) if v1 > 0 else None
    hist_slice = df.loc[max(0, last_idx - 20) : last_idx - 1, "Volume"]
    vol_ma20 = float(hist_slice.mean()) if len(hist_slice) > 0 else 0.0
    curr_vol = float(df.loc[last_idx, "Volume"] or 0.0)
    rvol = (curr_vol / vol_ma20) if vol_ma20 > 0 else None
    rvol_tag = "VOL N/A" if rvol is None else ("LOW" if rvol < 0.70 else ("NORMAL" if rvol <= 1.20 else "SURGE"))
    ex_tag = "P2_EXHAUST" if (p2_vol_ratio is not None and p2_vol_ratio < 1.0) else "P2_HEAVY"
    rvol_disp = f"{rvol:.2f}x" if rvol is not None else "N/A"
    return f"{ex_tag} + {rvol_tag} (RVOL {rvol_disp})", (round(rvol, 2) if rvol is not None else None), (round(p2_vol_ratio, 2) if p2_vol_ratio is not None else None)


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


def _validate_leg_quote(row: pd.Series, spot: float, opt_type: str, check_liquidity: bool = True, max_sprd: float = MAX_SPREAD_PCT, min_oi: int = MIN_OPEN_INTEREST, min_mid: float = MIN_OPTION_MID) -> tuple[bool, list[str], dict]:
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
        flags.extend(["Bad Quote!", "Sprd N/A"])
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
    return len(flags) == 0, flags, {
        "strike": strike, "bid": round(bid, 2), "ask": round(ask, 2), "mid": round(mid, 2),
        "spread_pct": round(sprd_pct, 1) if sprd_pct is not None else None,
        "oi": oi, "vol": vol, "intrinsic": round(intrinsic, 2),
        "iv_decimal": iv_raw if iv_ok else None, "iv_pct": round(iv_pct, 1) if iv_ok else None,
    }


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
            for v in (ev if isinstance(ev, (list, tuple)) else ([ev] if ev is not None else [])):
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
    if not FETCH_SHORT_INTEREST or ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return None
    if ticker in _short_interest_cache:
        return _short_interest_cache[ticker]
    val = None
    try:
        raw = _safe_float((yf.Ticker(ticker).info or {}).get("shortPercentOfFloat"), None)
        if raw is not None and raw >= 0:
            val = round(raw * 100.0 if raw <= 1.5 else raw, 2)
    except Exception:
        val = None
    _short_interest_cache[ticker] = val
    return val


def get_earnings_info(ticker: str, current_price: float, contract_dte: int) -> dict:
    empty = {
        "summary": "N/A (ETF/Crypto)" if (ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD")) else "N/A",
        "earn_in_dte": False, "days_to_earnings": None, "earn_buffer_days": None,
        "days_to_ex_div": None, "earnings_implied_move_pct": None,
    }
    if ticker in NO_EARNINGS_TICKERS or ticker.startswith("^") or ticker.endswith("-USD"):
        return empty
    cache_key = (ticker, contract_dte)
    if cache_key in _earnings_info_cache:
        return _earnings_info_cache[cache_key]
    cal = _get_ticker_calendar(ticker)
    today = datetime.now(timezone.utc).date()
    earn_dt, ex_div_dt = cal["earnings_date"], cal["ex_div_date"]
    days_to_ex_div = (ex_div_dt - today).days if ex_div_dt is not None else None
    if earn_dt is None:
        empty["days_to_ex_div"] = days_to_ex_div
        _earnings_info_cache[cache_key] = empty
        return empty
    days_to_earn = (earn_dt - today).days
    buffer_days = days_to_earn - contract_dte
    in_dte = buffer_days <= 0
    imp_str, imp_move_pct_val = "Imp N/A", None
    post_earn_exps = [e for e in _get_expiries(ticker) if datetime.strptime(e, "%Y-%m-%d").date() >= earn_dt]
    if post_earn_exps and current_price > 0:
        calls, puts = _get_chain(ticker, post_earn_exps[0])
        if not calls.empty and not puts.empty:
            _, _, cm = _validate_leg_quote(calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]].iloc[0], current_price, "call", check_liquidity=False)
            _, _, pm = _validate_leg_quote(puts.iloc[(puts["strike"] - current_price).abs().argsort()[:1]].iloc[0], current_price, "put", check_liquidity=False)
            if cm["bid"] > 0 and pm["bid"] > 0 and (cm["mid"] + pm["mid"]) > 0:
                imp_move = cm["mid"] + pm["mid"]
                imp_move_pct_val = round((imp_move / current_price) * 100.0, 1)
                imp_str = f"Imp ±${imp_move:.2f} (±{imp_move_pct_val:.1f}%)"
    status = "[IN DTE!]" if in_dte else (f"[TIGHT +{buffer_days}d!]" if buffer_days < MIN_EARN_BUFFER_DAYS else f"Clear (+{buffer_days}d)")
    res = {
        "summary": f"{earn_dt.isoformat()} ({days_to_earn}d) | {imp_str} {status}",
        "earn_in_dte": in_dte, "days_to_earnings": days_to_earn, "earn_buffer_days": buffer_days,
        "days_to_ex_div": days_to_ex_div, "earnings_implied_move_pct": imp_move_pct_val,
    }
    _earnings_info_cache[cache_key] = res
    return res


def get_expiry_metrics_and_flow(ticker: str, current_price: float, direction: str, selected_expiry: str | None = None, selected_dte: int | None = None) -> dict:
    empty = {
        "flow_str": "N/A (No Options)", "iv_pct": None, "iv_skew": None, "exp_move_dte_pct": None,
        "exp_move_dte_usd": None, "exp_move_src": "none", "pc_vol_ratio": None,
        "call_wall": None, "put_wall": None, "align": "NONE", "total_flow_vol": 0, "flow_conflict": False,
    }
    expiries = _get_expiries(ticker)
    if not expiries or current_price <= 0:
        return empty
    flow_exp = selected_expiry or expiries[0]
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
    pc_vol, top_call_strike, top_put_strike, align, total_flow_vol = None, None, None, "MIXED", 0
    if not f_calls.empty and not f_puts.empty:
        lo_s, hi_s = current_price * (1.0 - WALL_MAX_PCT_FROM_SPOT), current_price * (1.0 + WALL_MAX_PCT_FROM_SPOT)
        fc, fp = f_calls.copy(), f_puts.copy()
        for col in ("volume", "openInterest", "bid"):
            fc[col], fp[col] = fc[col].fillna(0), fp[col].fillna(0)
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
        if pc_vol is not None:
            if direction == "bear":
                align = "ALIGNED (Bear Flow)" if pc_vol >= 1.2 else ("AGAINST (Call Flow)" if 0 < pc_vol <= 0.8 else "MIXED")
            else:
                align = "ALIGNED (Bull Flow)" if 0 < pc_vol <= 0.8 else ("AGAINST (Put Flow)" if pc_vol >= 1.2 else "MIXED")

    flow_conflict = align.startswith("AGAINST")
    target_exp = selected_expiry or flow_exp
    dte_use = selected_dte if selected_dte is not None else max(1, (datetime.strptime(target_exp, "%Y-%m-%d").date() - datetime.now(timezone.utc).date()).days)
    s_calls, s_puts = _get_chain(ticker, target_exp)
    atm_iv, iv_skew, exp_move_usd, exp_move_pct, exp_src = None, None, None, None, "none"
    if not s_calls.empty and not s_puts.empty:
        sc_live = s_calls[(s_calls["bid"].fillna(0) > 0) & (s_calls["ask"].fillna(0) >= s_calls["bid"].fillna(0))]
        sp_live = s_puts[(s_puts["bid"].fillna(0) > 0) & (s_puts["ask"].fillna(0) >= s_puts["bid"].fillna(0))]
        sc_pool, sp_pool = (sc_live if not sc_live.empty else s_calls), (sp_live if not sp_live.empty else s_puts)
        _, _, cm = _validate_leg_quote(sc_pool.iloc[(sc_pool["strike"] - current_price).abs().argsort()[:1]].iloc[0], current_price, "call", check_liquidity=False)
        _, _, pm = _validate_leg_quote(sp_pool.iloc[(sp_pool["strike"] - current_price).abs().argsort()[:1]].iloc[0], current_price, "put", check_liquidity=False)
        c_ok = cm["bid"] > 0 and cm["iv_pct"] is not None and cm["spread_pct"] is not None and cm["spread_pct"] <= MAX_SKEW_LEG_SPREAD_PCT
        p_ok = pm["bid"] > 0 and pm["iv_pct"] is not None and pm["spread_pct"] is not None and pm["spread_pct"] <= MAX_SKEW_LEG_SPREAD_PCT
        valid_ivs = [v for ok_f, v in ((c_ok, cm["iv_pct"]), (p_ok, pm["iv_pct"])) if ok_f and v is not None] or [v for v in (cm["iv_pct"], pm["iv_pct"]) if v is not None]
        if valid_ivs:
            atm_iv = sum(valid_ivs) / len(valid_ivs)
        if c_ok and p_ok:
            iv_skew = pm["iv_pct"] - cm["iv_pct"]
        if c_ok and p_ok and abs(cm["strike"] - pm["strike"]) <= max(0.01, current_price * 0.02):
            exp_move_usd = cm["mid"] + pm["mid"]
            exp_move_pct = (exp_move_usd / current_price) * 100.0
            exp_src = f"straddle_{dte_use}d"
        elif atm_iv is not None and dte_use > 0:
            exp_move_pct = atm_iv * math.sqrt(dte_use / 365.0)
            exp_move_usd = current_price * (exp_move_pct / 100.0)
            exp_src = f"iv_1sig_{dte_use}d"
    res = {
        "flow_str": f"{align} | {'IV %.1f%%' % atm_iv if atm_iv is not None else 'IV N/A'} ({'Skew %+.1f%%' % iv_skew if iv_skew is not None else 'Skew N/A'}) | {'Exp(%dd) ±$%.2f (±%.1f%%)' % (dte_use, exp_move_usd, exp_move_pct) if (exp_move_usd and exp_move_pct) else 'Exp N/A'} | {'P/C Vol %.2f (n=%d)' % (pc_vol, total_flow_vol) if pc_vol is not None else 'P/C Vol N/A'} | C:{_fmt_strike(top_call_strike) if top_call_strike is not None else 'N/A'} / P:{_fmt_strike(top_put_strike) if top_put_strike is not None else 'N/A'}",
        "iv_pct": round(atm_iv, 1) if atm_iv is not None else None,
        "iv_skew": round(iv_skew, 1) if iv_skew is not None else None,
        "exp_move_dte_pct": round(exp_move_pct, 2) if exp_move_pct is not None else None,
        "exp_move_dte_usd": round(exp_move_usd, 2) if exp_move_usd is not None else None,
        "exp_move_src": exp_src, "pc_vol_ratio": round(pc_vol, 2) if pc_vol is not None else None,
        "call_wall": round(top_call_strike, 2) if top_call_strike is not None else None,
        "put_wall": round(top_put_strike, 2) if top_put_strike is not None else None,
        "align": align, "total_flow_vol": total_flow_vol, "flow_conflict": flow_conflict,
    }
    _flow_cache[cache_key] = res
    return res


def _pick_expiry_for_dte(expiries: tuple[str, ...], target_dte: int, min_dte: int = MIN_DTE_FLOOR, max_dte: int = MAX_DTE_CAP, earn_date: date | None = None) -> tuple[str | None, int]:
    today = datetime.now(timezone.utc).date()
    in_window = [(e, datetime.strptime(e, "%Y-%m-%d").date(), (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in expiries]
    in_window = [(e, dt, dte, abs(dte - target_dte)) for e, dt, dte in in_window if min_dte <= dte <= max_dte]
    if in_window:
        if PREFER_PRE_EARNINGS_EXP and earn_date is not None:
            pre = [x for x in in_window if x[1] < earn_date]
            if pre:
                pre.sort(key=lambda x: x[3])
                return pre[0][0], pre[0][2]
        in_window.sort(key=lambda x: x[3])
        return in_window[0][0], in_window[0][2]
    return (None, 0) if HARD_FILTER_SWING_DTE else (None, 0)


def _edge_check_info(be_pct: float | None, exp_move_dte_pct: float | None, pop_approx: float | None = None, min_pop: float = MIN_POP_PCT) -> tuple[str, float | None]:
    if be_pct is None or exp_move_dte_pct is None or exp_move_dte_pct <= 0:
        return "N/A", None
    ratio = abs(be_pct) / exp_move_dte_pct
    if pop_approx is not None and pop_approx < min_pop:
        return "Low POP", round(ratio, 2)
    return ("Realistic" if ratio <= 0.80 else ("Fair" if ratio <= 1.05 else "Stretched")), round(ratio, 2)


def suggest_option_play(ticker: str, current_price: float, timeframe: str, signal: str, bos_confirm: str, ma_confirm: str, confluence_count: int = 1, iv_rank: float | None = None, dte_bucket: str = "SWING_15_45", min_dte: int = 15, max_dte: int = 44, target_dte: int = 30) -> dict:
    is_short_dte = (dte_bucket == "SHORT_7_14")
    use_max_sprd = SHORT_MAX_SPREAD_PCT if is_short_dte else MAX_SPREAD_PCT
    use_max_slip = SHORT_MAX_NET_SLIPPAGE_PCT if is_short_dte else MAX_NET_SPREAD_SLIPPAGE_PCT
    use_min_oi = SHORT_MIN_OI if is_short_dte else MIN_OPEN_INTEREST
    use_min_pop = SHORT_MIN_POP_PCT if is_short_dte else MIN_POP_PCT
    direction = "bull" if "BULLISH" in signal else "bear"
    is_bull = direction == "bull"
    opt_char, opt_type = ("C", "call") if is_bull else ("P", "put")

    base = {
        "play_text": "SPOT / SHARES ONLY (No Options)", "chart_status": "EARLY", "opt_info": get_expiry_metrics_and_flow(ticker, current_price, direction),
        "opt_structure": "NONE", "opt_exp": None, "dte": target_dte, "opt_type": None, "opt_long_strike": None, "opt_short_strike": None,
        "opt_bid": None, "opt_ask": None, "opt_mid": None, "opt_vol": None, "short_leg_oi": None, "short_leg_vol": None,
        "short_leg_bid": None, "short_leg_ask": None, "short_leg_spread_pct": None, "net_spread_slippage_pct": None,
        "max_profit": None, "debit_rr_ratio": None, "wide_leg": None, "be_pct": None, "be_vs_exp_dte": None, "pop_approx": None,
        "oi": None, "vol_oi_num": None, "vol_oi_ratio": "N/A", "spread_pct": None, "delta": None, "gamma": None,
        "theta": None, "theta_pct_daily": None, "vega": None, "edge_check": "N/A", "is_liquid_valid": False,
        "earn_info": get_earnings_info(ticker, current_price, target_dte),
    }
    if ticker in NO_OPTIONS_TICKERS or ticker.startswith("^"):
        return base
    expiries = _get_expiries(ticker)
    if not expiries or current_price <= 0:
        return base
    expiry, actual_dte = _pick_expiry_for_dte(expiries, target_dte, min_dte, max_dte, _get_ticker_calendar(ticker)["earnings_date"])
    if expiry is None:
        return base
    base["opt_exp"], base["dte"], T = expiry, actual_dte, max(actual_dte, 1) / 365.0
    opt_info = get_expiry_metrics_and_flow(ticker, current_price, direction, expiry, actual_dte)
    base["opt_info"] = opt_info
    base["earn_info"] = get_earnings_info(ticker, current_price, actual_dte)
    iv, exp_dte_pct, options_flow = opt_info["iv_pct"], opt_info["exp_move_dte_pct"], opt_info["flow_str"]
    if "N/A (No Options)" in options_flow:
        return base
    bos_ok, ma_ok, aligned = bos_confirm.startswith("CONFIRMED"), "(YES)" in ma_confirm, "ALIGNED" in options_flow
    calls, puts = _get_chain(ticker, expiry)
    df_opt = calls if is_bull else puts
    if df_opt.empty:
        return base
    df_opt = df_opt.sort_values("strike").reset_index(drop=True)
    atm_idx = int((df_opt["strike"] - current_price).abs().idxmin())
    pref_idx = max(0, atm_idx - 1) if is_bull else min(len(df_opt) - 1, atm_idx + 1)

    chart_status = "TRIGGERED" if (bos_ok and ma_ok) else ("READY_PENDING_BOS" if ma_ok else "EARLY")
    prefix = "" if chart_status == "TRIGGERED" else ("READY: " if chart_status == "READY_PENDING_BOS" else "EARLY: ")

    def _vol_oi(v: int, o: int) -> tuple[float | None, str]:
        if o <= 0:
            return None, "N/A"
        r = v / o
        return round(r, 2), (f"{r:.2f}x (UNUSUAL FLOW!)" if (r >= 1.5 and v >= 500) else f"{r:.2f}x")

    def _pick_best_idx(start_idx: int) -> int:
        for off in ([0, -1, 1, -2, 2] if is_bull else [0, 1, -1, 2, -2]):
            cand = start_idx + off
            if 0 <= cand < len(df_opt) and _validate_leg_quote(df_opt.iloc[cand], current_price, opt_type, True, use_max_sprd, use_min_oi)[0]:
                return cand
        return start_idx

    def populate_single(row: pd.Series, pfx: str) -> dict:
        ok, flags, m = _validate_leg_quote(row, current_price, opt_type, True, use_max_sprd, use_min_oi)
        strike, px = m["strike"], m["mid"]
        leg_iv = m["iv_decimal"] or ((iv or 0.0) / 100.0)
        g = bs_greeks(current_price, strike, T, leg_iv, opt_type)
        th_pct = (abs(g["theta"]) / px * 100.0) if px > 0 else None
        be = strike + px if is_bull else strike - px
        be_pct = ((be - current_price) / current_price) * 100.0 if px > 0 else None
        pop = _calc_pop_approx(current_price, be, T, leg_iv, opt_type) if px > 0 else None
        edge_lbl, be_vs_exp = _edge_check_info(be_pct, exp_dte_pct, pop, use_min_pop)
        vn, vl = _vol_oi(m["vol"], m["oi"])
        base.update({
            "play_text": f"{pfx}{expiry} {_fmt_strike(strike)}{opt_char} @ ${px:.2f} (${px*100:.0f}/ct) | BE {_fmt_strike(be)} ({be_pct:+.1f}%) | OI {m['oi']}/V {m['vol']} | Sprd {m['spread_pct']}% | {_fmt_greeks(g)} | {actual_dte} DTE" if be_pct is not None else "Invalid quote",
            "chart_status": chart_status, "opt_structure": "OUTRIGHT", "opt_type": opt_char, "opt_long_strike": round(strike, 2),
            "opt_bid": m["bid"], "opt_ask": m["ask"], "opt_mid": m["mid"], "opt_vol": m["vol"], "be_pct": round(be_pct, 2) if be_pct is not None else None,
            "be_vs_exp_dte": be_vs_exp, "pop_approx": pop, "oi": m["oi"], "vol_oi_num": vn, "vol_oi_ratio": vl, "spread_pct": m["spread_pct"],
            "delta": round(g["delta"], 2), "gamma": round(g["gamma"], 4), "theta": round(_clean_zero(g["theta"], 0.0005), 3),
            "theta_pct_daily": round(th_pct, 2) if th_pct is not None else None, "vega": round(_clean_zero(g["vega"], 0.0005), 3),
            "edge_check": edge_lbl, "is_liquid_valid": ok,
        })
        return base

    def debit_spread_result(pfx: str) -> dict:
        long_row = df_opt.iloc[_pick_best_idx(atm_idx)]
        long_strike = float(long_row["strike"])
        target_short = current_price * (1.05 if is_bull else 0.95)
        cands = (df_opt[df_opt["strike"] > long_strike] if is_bull else df_opt[df_opt["strike"] < long_strike]).copy()
        if cands.empty:
            return populate_single(df_opt.iloc[pref_idx], f"{pfx}Buy ")
        cands["_dist"] = (cands["strike"] - target_short).abs()
        cands = cands.sort_values("_dist")
        short_row = cands.iloc[0]
        for _, crow in cands.head(6).iterrows():
            if _validate_leg_quote(crow, current_price, opt_type, True, use_max_sprd, use_min_oi)[0] and float(crow["strike"]) != long_strike:
                short_row = crow
                break
        ok_l, fl_l, ml = _validate_leg_quote(long_row, current_price, opt_type, True, use_max_sprd, use_min_oi)
        ok_s, fl_s, ms = _validate_leg_quote(short_row, current_price, opt_type, True, use_max_sprd, use_min_oi)
        width = abs(ms["strike"] - long_strike)
        debit = max(0.0, ml["mid"] - ms["mid"])
        max_profit = max(0.0, width - debit)
        net_slip = round((((ml["ask"] - ms["bid"]) - debit) / debit) * 100.0, 1) if (debit >= MIN_OPTION_MID and ml["ask"] > 0 and ms["bid"] > 0) else None
        be = long_strike + debit if is_bull else long_strike - debit
        be_pct = ((be - current_price) / current_price) * 100.0 if debit > 0 else None
        ls, ss = ml["spread_pct"], ms["spread_pct"]
        worst_sprd = max(ls, ss) if (ls is not None and ss is not None) else (ls if ls is not None else ss)
        wide_leg = "LONG" if (ls is not None and ss is not None and ls >= ss) else "SHORT"
        gl = bs_greeks(current_price, long_strike, T, ml["iv_decimal"] or ((iv or 0.0) / 100.0), opt_type)
        gs = bs_greeks(current_price, ms["strike"], T, ms["iv_decimal"] or ((iv or 0.0) / 100.0), opt_type)
        net_g = {k: _clean_zero(gl[k] - gs[k], 1e-5) for k in gl}
        pop = _calc_pop_approx(current_price, be, T, ml["iv_decimal"] or ((iv or 0.0) / 100.0), opt_type) if debit > 0 else None
        edge_lbl, be_vs_exp = _edge_check_info(be_pct, exp_dte_pct, pop, use_min_pop)
        vn, vl = _vol_oi(ml["vol"], ml["oi"])
        base.update({
            "play_text": f"{pfx}Buy {expiry} {_fmt_strike(long_strike)}{opt_char} / Sell {_fmt_strike(ms['strike'])}{opt_char} @ ${debit:.2f} (${debit*100:.0f}/ct, Max +${max_profit*100:.0f}) | BE {_fmt_strike(be)} ({be_pct:+.1f}%) | L:OI {ml['oi']}/V {ml['vol']} S:OI {ms['oi']}/V {ms['vol']} | MaxSprd {worst_sprd}%({wide_leg}) | {_fmt_greeks(net_g)} | {actual_dte} DTE" if be_pct is not None else "Invalid quote",
            "chart_status": chart_status, "opt_structure": "DEBIT_SPREAD", "opt_type": opt_char, "opt_long_strike": round(long_strike, 2), "opt_short_strike": round(ms["strike"], 2),
            "opt_bid": ml["bid"], "opt_ask": ml["ask"], "opt_mid": round(debit, 2), "opt_vol": ml["vol"], "short_leg_oi": ms["oi"], "short_leg_vol": ms["vol"],
            "short_leg_bid": ms["bid"], "short_leg_ask": ms["ask"], "short_leg_spread_pct": ms["spread_pct"], "net_spread_slippage_pct": net_slip,
            "max_profit": round(max_profit, 2), "debit_rr_ratio": round(max_profit / debit, 2) if debit >= MIN_OPTION_MID else None, "wide_leg": wide_leg,
            "be_pct": round(be_pct, 2) if be_pct is not None else None, "be_vs_exp_dte": be_vs_exp, "pop_approx": pop, "oi": min(ml["oi"], ms["oi"]),
            "vol_oi_num": vn, "vol_oi_ratio": vl, "spread_pct": round(worst_sprd, 1) if worst_sprd is not None else None,
            "delta": round(net_g["delta"], 2), "gamma": round(net_g["gamma"], 4), "theta": round(_clean_zero(net_g["theta"], 0.0005), 3),
            "theta_pct_daily": round((abs(net_g["theta"]) / debit) * 100.0, 2) if debit >= MIN_OPTION_MID else None,
            "vega": round(_clean_zero(net_g["vega"], 0.0005), 3), "edge_check": edge_lbl, "is_liquid_valid": ok_l and ok_s and (net_slip is None or net_slip <= use_max_slip),
        })
        return base

    if (iv_rank is not None and iv_rank >= 70.0) or (iv is not None and iv >= 40.0) or (iv is not None and iv >= 20.0 and not aligned):
        return debit_spread_result(prefix)
    return populate_single(df_opt.iloc[_pick_best_idx(pref_idx)], f"{prefix}Buy ")


def compute_score(s: dict) -> tuple[int, bool]:
    """Returns (score, hard_capped)."""
    score = 0
    is_bull = "BULLISH" in s["signal"]
    is_short_dte = (s.get("dte_bucket") == "SHORT_7_14")
    if s["bos_confirm"].startswith("CONFIRMED"):
        score += 15
    if "(YES)" in s["ma_confirm"]:
        score += 10
    if s.get("confluence_count", 1) >= 2:
        score += 8
    if s.get("div_type") == "REGULAR":
        score += 2
    if "ALIGNED" in s["options_flow"]:
        score += 10
    elif "MIXED" in s["options_flow"]:
        score += 4
    if s.get("flow_conflict"):
        score -= FLOW_CONFLICT_PENALTY
    if s.get("p2_stale_flag"):
        score -= STALE_P2_PENALTY

    # Unusual Whales full-day net premium (conviction-gated >= $25k / 0.025M)
    uw_net_m = _safe_float(s.get("uw_net_prem_m"), None)
    if uw_net_m is not None and abs(uw_net_m) >= UW_MIN_NET_PREM_M:
        if (is_bull and uw_net_m > 0) or ((not is_bull) and uw_net_m < 0):
            score += 6
        else:
            score -= 6

    # Unusual Whales Market Tide
    tide_dir = s.get("uw_mkt_tide_dir", "N/A")
    if tide_dir in ("BULL", "BEAR"):
        score += 4 if ((is_bull and tide_dir == "BULL") or ((not is_bull) and tide_dir == "BEAR")) else -4

    # Unusual Whales Flow Alert bias
    al_bias = s.get("uw_alert_bias", "NONE")
    if (is_bull and al_bias == "BULL") or ((not is_bull) and al_bias == "BEAR"):
        score += 3

    skew = s.get("iv_skew")
    if skew is not None:
        score += 8 if ((is_bull and skew <= 0) or (not is_bull and skew >= 2.0)) else (4 if ((is_bull and skew <= 3.0) or (not is_bull and skew >= 0)) else 0)

    # True 1-year Unusual Whales IV Rank (guard against 0.0 when hv_30 is missing, e.g., ANT)
    uw_ivr = _safe_float(s.get("uw_iv_rank"), None)
    if uw_ivr is not None and not (uw_ivr == 0.0 and s.get("hv_30") is None):
        if uw_ivr < 30.0:
            score += 6
        elif uw_ivr >= 70.0:
            score -= 4
    else:
        if "CHEAP" in s.get("iv_rank", ""):
            score += 6
        elif "RICH" in s.get("iv_rank", ""):
            score -= 4

    if "UNUSUAL FLOW!" in s.get("vol_oi_ratio", ""):
        score += 4
    if (is_bull and "Leader" in s.get("rs_vs_spy", "")) or ((not is_bull) and "Weak" in s.get("rs_vs_spy", "")):
        score += 5
    mkt_dir = "BULLISH" if is_bull else "BEARISH"
    if mkt_dir in s.get("mkt_trend", ""):
        score += 8
    if mkt_dir in s.get("sector_trend", ""):
        score += 7
    elif "N/A" in s.get("sector_trend", ""):
        score += 3
    if s.get("oi") is not None and s["oi"] >= (SHORT_MIN_OI if is_short_dte else MIN_OPEN_INTEREST):
        score += 10
    if s.get("spread_pct") is not None and s["spread_pct"] <= (SHORT_MAX_SPREAD_PCT if is_short_dte else MAX_SPREAD_PCT):
        score += 10
    elif s.get("spread_pct") is not None and s["spread_pct"] <= 20.0:
        score += 4
    earn_buf = s.get("earn_buffer_days")
    score += 7 if (earn_buf is None or earn_buf >= MIN_EARN_BUFFER_DAYS) else (2 if earn_buf > 0 else 0)
    score += 5 if s.get("edge_check") == "Realistic" else (2 if s.get("edge_check") == "Fair" else 0)
    rr = s.get("rr_ratio")
    if rr is not None:
        score += 5 if rr >= 2.0 else (-3 if rr < 1.0 else 0)
    opt_rr_t1 = s.get("opt_rr_to_t1")
    if opt_rr_t1 is not None:
        score += -12 if opt_rr_t1 < ACTIONABLE_MIN_OPT_RR_T1 else (5 if opt_rr_t1 >= 0.5 else 0)
    cp = s.get("current_price") or 0.0
    if is_bull and s.get("call_wall") and cp > 0 and ((s["call_wall"] - cp) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT:
        score -= 15
    elif (not is_bull) and s.get("put_wall") and cp > 0 and ((cp - s["put_wall"]) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT:
        score -= 15
    if s.get("rvol") is not None and s["rvol"] < ACTIONABLE_MIN_RVOL:
        score -= 10
    adx, pdi, mdi = s.get("adx_14"), s.get("plus_di"), s.get("minus_di")
    if adx is not None:
        if adx < ADX_CHOP_THRESHOLD:
            score -= 8
        elif adx >= ADX_TREND_THRESHOLD and pdi is not None and mdi is not None:
            score += 5 if ((is_bull and pdi > mdi) or ((not is_bull) and mdi > pdi)) else -6
    if s.get("bbw_state") == "SQUEEZE":
        score += 4
    if s.get("candle_tag") == "REJECT_WICK":
        score -= 8
    elif s.get("candle_tag") == "STRONG_CLOSE":
        score += 3
    if s.get("vwap_dist_pct") is not None and s.get("market_open", False):
        if (is_bull and s["vwap_dist_pct"] > VWAP_EXTENDED_PCT) or ((not is_bull) and s["vwap_dist_pct"] < -VWAP_EXTENDED_PCT):
            score -= 5
    if s.get("sr_check", "").startswith("WALL!"):
        score -= 5
    final = max(0, min(100, score))

    hard_capped = False
    if (s.get("oi") is not None and s["oi"] < HARD_CAP_MIN_OI) or (s.get("spread_pct") is not None and s["spread_pct"] > HARD_CAP_MAX_SPREAD_PCT):
        final = min(final, HARD_CAP_MAX_SCORE)
        hard_capped = True
    return final, hard_capped


def check_divergences(ticker: str, timeframe: str, df: pd.DataFrame, df_vwap_src: pd.DataFrame | None = None) -> list[dict]:
    if len(df) < max(RSI_PERIOD, MA_SLOW) + PIVOT_LEFT + PIVOT_RIGHT + 10:
        return []
    df = df.copy()
    df["RSI"] = wilder_rsi(df["Close"], RSI_PERIOD)
    df["MA5"], df["MA9"] = df["Close"].rolling(MA_FAST).mean(), df["Close"].rolling(MA_SLOW).mean()
    df = df.dropna(subset=["RSI", "MA5", "MA9"]).reset_index()
    time_col, last_idx = df.columns[0], len(df) - 1
    curr_time, curr_rsi, curr_px = pd.Timestamp(df.loc[last_idx, time_col]), float(df.loc[last_idx, "RSI"]), float(df.loc[last_idx, "Close"])
    curr_ma5, curr_ma9 = float(df.loc[last_idx, "MA5"]), float(df.loc[last_idx, "MA9"])
    adx_info = calc_adx_dmi(df, ADX_PERIOD)
    bbw_pct, bbw_state = calc_bbw_squeeze(df, BBW_PERIOD, BBW_LOOKBACK)
    vwap_dist_pct = calc_session_vwap_dist(df_vwap_src if df_vwap_src is not None else df, curr_px) if timeframe in ("30M", "1H", "2H", "4H") else None
    max_days = (MAX_WEEKS_AFTER_P2 * 7.0) if timeframe == "1W" else MAX_DAYS_AFTER_P2
    signals = []
    for direction, sig_label, mode, col in [("bear", "BEARISH (SHORT)", "high", "High"), ("bull", "BULLISH (LONG)", "low", "Low")]:
        pivots = find_pivots(df[col], PIVOT_LEFT, PIVOT_RIGHT, mode=mode)
        for idx in range(len(pivots) - 1, max(0, len(pivots) - 3), -1):
            p1, p2 = pivots[idx - 1], pivots[idx]
            days_ago = (curr_time - pd.Timestamp(df.loc[p2, time_col])).total_seconds() / 86400.0
            if (p2 - p1 <= LOOKBACK_BARS) and (0 <= days_ago <= max_days):
                pr1, pr2, r1, r2 = float(df.loc[p1, col]), float(df.loc[p2, col]), float(df.loc[p1, "RSI"]), float(df.loc[p2, "RSI"])
                if direction == "bear":
                    is_reg = pr2 > pr1 and (r1 - r2) >= MIN_RSI_GAP and r1 >= OVERBOUGHT_RSI and ((not REQUIRE_TURN_BACK) or curr_rsi < r2)
                    is_hid = INCLUDE_HIDDEN_DIV and pr2 < pr1 and (r2 - r1) >= MIN_RSI_GAP and r2 >= 55.0 and ((not REQUIRE_TURN_BACK) or curr_rsi < r2)
                else:
                    is_reg = pr2 < pr1 and (r2 - r1) >= MIN_RSI_GAP and r1 <= OVERSOLD_RSI and ((not REQUIRE_TURN_BACK) or curr_rsi > r2)
                    is_hid = INCLUDE_HIDDEN_DIV and pr2 > pr1 and (r1 - r2) >= MIN_RSI_GAP and r2 <= 45.0 and ((not REQUIRE_TURN_BACK) or curr_rsi > r2)
                if is_reg or is_hid:
                    bos_lbl, bos_lvl = bos_confirmation_info(df, p1, p2, curr_px, direction)
                    vol_lbl, rvol, p2_vr = vol_confirmation_info(df, p1, p2, last_idx)
                    cl_pct, c_tag = calc_candle_close_loc(df.loc[last_idx], direction)
                    stale = (days_ago > (STALE_P2_WEEKS_WEEKLY * 7.0)) if timeframe == "1W" else (days_ago > STALE_P2_DAYS_INTRADAY)
                    signals.append({
                        "ticker": ticker, "timeframe": timeframe, "signal": sig_label, "div_type": "REGULAR" if is_reg else "HIDDEN_CONT",
                        "direction": direction, "bos_confirm": bos_lbl, "bos_level": bos_lvl, "bos_confirmed_flag": bos_lbl.startswith("CONFIRMED"),
                        "dist_to_bos_pct": round(((curr_px - bos_lvl) / curr_px) * 100.0, 2) if bos_lvl else None,
                        "vol_confirm": vol_lbl, "rvol": rvol, "p2_vol_ratio": p2_vr, "low_rvol_mode": bool(rvol is not None and rvol < ACTIONABLE_MIN_RVOL),
                        "ma_confirm": ma_confirmation_label(curr_px, curr_ma5, curr_ma9, direction),
                        "pct_from_p2": f"{((curr_px - pr2) / pr2) * 100.0:+.2f}%" if pr2 else "+0.00%",
                        "pivot_1_time": str(df.loc[p1, time_col])[:16], "pivot_2_time": str(df.loc[p2, time_col])[:16],
                        "p2_price": round(pr2, 2), "pivot_2_rsi": round(r2, 2), "div_rsi_delta": round(abs(r2 - r1), 2),
                        "pivot_bars_apart": int(p2 - p1), "current_price": round(curr_px, 2), "current_rsi": round(curr_rsi, 2),
                        "age_label": f"{days_ago / 7.0:.1f}w ago" if timeframe == "1W" else f"{days_ago:.1f}d ago",
                        "p2_stale_flag": stale,
                        "adx_14": adx_info["adx"], "plus_di": adx_info["plus_di"], "minus_di": adx_info["minus_di"],
                        "bbw_pct": bbw_pct, "bbw_state": bbw_state, "vwap_dist_pct": vwap_dist_pct, "close_loc_pct": cl_pct, "candle_tag": c_tag,
                    })
                    break
    return signals


def add_mtf_confluence(signals: list[dict]) -> None:
    grouped = defaultdict(set)
    for s in signals:
        grouped[(s["ticker"], s["signal"])].add(s["timeframe"])
    for s in signals:
        tfs = sorted(grouped[(s["ticker"], s["signal"])], key=lambda x: TF_ORDER.get(x, 99))
        s["confluence_count"], s["mtf_confluence"] = len(tfs), (f"{len(tfs)}TF ({'+'.join(tfs)})" if len(tfs) > 1 else "1TF")


def load_seen() -> dict[str, dict]:
    if not os.path.exists(SEEN_FILE):
        return {}
    try:
        with open(SEEN_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_seen(seen: dict[str, dict]) -> None:
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(seen.items())), f, indent=2)


def main() -> None:
    os.makedirs("output", exist_ok=True)
    seen, seen_dirty, all_signals, daily_iv_to_log = load_seen(), False, [], {}
    mkt_trend = get_market_trend()
    vix_level, vix_5d_chg_pct = get_vix_context()
    quote_status, market_open = get_quote_status()
    fetch_uw_market_context()
    uw_status = f"ON (Tide: {_uw_market_tide['uw_mkt_tide_dir']})" if UW_API_KEY else "OFF (no UW_API_KEY)"
    print(f"Market Trend: {mkt_trend} | VIX: {vix_level} | Quote Status: {quote_status} | UW API: {uw_status}\n")

    for i, ticker in enumerate(TICKERS):
        if i > 0:
            time.sleep(REQUEST_SLEEP_SEC)
        try:
            df_30m = yf.download(ticker, period="60d", interval="30m", progress=False, auto_adjust=False)
            if not df_30m.empty:
                df_30m = normalize_df(df_30m)
                for tf, rule in (("30M", None), ("1H", "1h"), ("2H", "2h"), ("4H", "4h")):
                    all_signals.extend(check_divergences(ticker, tf, df_30m if rule is None else resample_ohlcv(df_30m, rule), df_vwap_src=df_30m))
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
    filtered = []

    for s_base in all_signals:
        df_1d = _daily_df_cache.get(s_base["ticker"])
        uw_snap = get_uw_flow_snapshot(s_base["ticker"], s_base.get("current_price", 0.0))
        for bucket_name, b_min, b_max, b_target in DTE_BUCKETS:
            s = dict(s_base)
            s.update(uw_snap)
            s["dte_bucket"] = bucket_name
            if bucket_name == "SHORT_7_14" and SHORT_REQUIRE_ACTIONABLE and not (s["bos_confirmed_flag"] and "(YES)" in s["ma_confirm"]):
                continue
            opt_res = suggest_option_play(s["ticker"], s["current_price"], s["timeframe"], s["signal"], s["bos_confirm"], s["ma_confirm"], s["confluence_count"], s.get("uw_iv_rank"), bucket_name, b_min, b_max, b_target)
            if opt_res["opt_exp"] is None or opt_res["opt_structure"] == "NONE":
                continue
            oi_info = opt_res["opt_info"]
            s["iv_pct"], s["iv_skew"] = oi_info["iv_pct"], oi_info["iv_skew"]
            vol_m = get_vol_metrics(df_1d, s["iv_pct"])
            earn = opt_res["earn_info"]
            if SKIP_EARNINGS_IN_DTE and earn.get("earn_in_dte"):
                continue
            if s["iv_pct"] is not None:
                daily_iv_to_log[s["ticker"]] = s["iv_pct"]

            uw_net_m = _safe_float(s.get("uw_net_prem_m"), None)
            is_bull = "BULLISH" in s["signal"]
            uw_dual_aligned = bool(uw_net_m is not None and abs(uw_net_m) >= UW_MIN_NET_PREM_M and ((is_bull and uw_net_m > 0) or ((not is_bull) and uw_net_m < 0)))
            flow_verdict = compute_flow_verdict(s["signal"], oi_info["flow_str"], uw_net_m, s.get("uw_flow_align", "N/A"))

            s.update({
                "uw_dual_aligned": uw_dual_aligned,
                "flow_verdict": flow_verdict,
                "options_flow": oi_info["flow_str"], "flow_conflict": oi_info["flow_conflict"], "total_flow_vol": oi_info["total_flow_vol"],
                "exp_move_dte_pct": oi_info["exp_move_dte_pct"], "exp_move_src": oi_info["exp_move_src"],
                "pc_vol_ratio": oi_info["pc_vol_ratio"], "call_wall": oi_info["call_wall"], "put_wall": oi_info["put_wall"],
                "hv_30": vol_m["hv_30"], "iv_hv_ratio": vol_m["iv_hv_ratio"], "hv_rank_1y": vol_m["hv_rank_1y"],
                "iv_pct_rank_hist": _get_hist_iv_percentile(s["ticker"], s["iv_pct"]), "iv_rank": vol_m["iv_rank"],
                "rs_vs_spy": get_rs_vs_spy(df_1d, s["direction"])[1],
                "best_option_play": opt_res["play_text"], "chart_status": opt_res["chart_status"],
                "opt_structure": opt_res["opt_structure"], "opt_exp": opt_res["opt_exp"], "opt_dte": opt_res["dte"],
                "opt_type": opt_res["opt_type"], "opt_long_strike": opt_res["opt_long_strike"], "opt_short_strike": opt_res["opt_short_strike"],
                "opt_bid": opt_res["opt_bid"], "opt_ask": opt_res["opt_ask"], "opt_mid": opt_res["opt_mid"], "opt_vol": opt_res["opt_vol"],
                "short_leg_oi": opt_res["short_leg_oi"], "short_leg_vol": opt_res["short_leg_vol"],
                "short_leg_bid": opt_res["short_leg_bid"], "short_leg_ask": opt_res["short_leg_ask"],
                "short_leg_spread_pct": opt_res["short_leg_spread_pct"], "net_spread_slippage_pct": opt_res["net_spread_slippage_pct"],
                "max_profit": opt_res["max_profit"], "debit_rr_ratio": opt_res["debit_rr_ratio"], "wide_leg": opt_res["wide_leg"],
                "be_pct": opt_res["be_pct"], "be_vs_exp_dte": opt_res["be_vs_exp_dte"], "pop_approx": opt_res["pop_approx"],
                "oi": opt_res["oi"], "vol_oi_num": opt_res["vol_oi_num"], "vol_oi_ratio": opt_res["vol_oi_ratio"],
                "spread_pct": opt_res["spread_pct"], "delta": opt_res["delta"], "gamma": opt_res["gamma"],
                "theta": opt_res["theta"], "theta_pct_daily": opt_res["theta_pct_daily"], "vega": opt_res["vega"],
                "edge_check": opt_res["edge_check"], "earnings_info": earn["summary"],
                "days_to_earnings": earn["days_to_earnings"], "earn_buffer_days": earn["earn_buffer_days"],
                "earnings_implied_move_pct": earn["earnings_implied_move_pct"], "days_to_ex_div": earn["days_to_ex_div"],
                "short_pct_float": get_short_pct_float(s["ticker"]), "mkt_trend": mkt_trend,
                "sector_trend": get_sector_trend(s["ticker"]), "vix_level": vix_level, "vix_5d_chg_pct": vix_5d_chg_pct,
                "quote_status": quote_status, "market_open": market_open, "scanned_at": now_utc,
            })
            dctx = get_daily_context(df_1d, s["current_price"])
            s.update(dctx)
            sr_lbl, nearest_sr, dist_sr = get_sr_context(df_1d, s["current_price"], s["direction"], s["be_pct"])
            s["sr_check"], s["sr_price"], s["dist_to_sr_pct"] = sr_lbl, nearest_sr, dist_sr
            s.update(compute_trade_levels(s["current_price"], s["p2_price"], s["direction"], df_1d, nearest_sr, oi_info.get("exp_move_dte_pct"), opt_res["dte"], s["iv_pct"]))

            rflags, blockers = [], []
            if earn.get("earn_in_dte"):
                rflags.append("EARN_IN_DTE"); blockers.append("EARN_IN_DTE")
            if (s.get("oi") is not None and s["oi"] < HARD_CAP_MIN_OI) or (s.get("spread_pct") is not None and s["spread_pct"] > MAX_SPREAD_PCT):
                rflags.append("ILLIQUID_QUOTE")
                if s.get("spread_pct") is not None and s["spread_pct"] > MAX_SPREAD_PCT:
                    blockers.append(f"SPRD_{s['spread_pct']:.0f}%")
                if s.get("oi") is not None and s["oi"] < HARD_CAP_MIN_OI:
                    blockers.append(f"LOW_OI_{s['oi']}")
            cp = s["current_price"]
            if ("BULLISH" in s["signal"] and s.get("call_wall") and ((s["call_wall"] - cp) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT) or ("BEARISH" in s["signal"] and s.get("put_wall") and ((cp - s["put_wall"]) / cp) * 100.0 < ACTIONABLE_MIN_WALL_DIST_PCT):
                rflags.append("WALL_BLOCKED"); blockers.append("WALL_DEALER")
            if s.get("uw_alert_conflict"):
                rflags.append("ALERT_CONFLICT"); blockers.append("ALERT_CONFLICT")
            if s.get("rvol") is not None and s["rvol"] < ACTIONABLE_MIN_RVOL:
                blockers.append(f"LOW_RVOL_{s['rvol']:.2f}")
            if s.get("flow_conflict"):
                blockers.append("FLOW_CONFLICT")
            if s.get("p2_stale_flag"):
                blockers.append("STALE_P2")

            s["opt_rr_to_t1"], s["opt_rr_to_t2"] = None, None
            if s["opt_mid"] and s["opt_mid"] >= MIN_OPTION_MID and s["opt_long_strike"] is not None:
                for tk, rk in (("target_1", "opt_rr_to_t1"), ("target_2", "opt_rr_to_t2")):
                    tp = s.get(tk)
                    if tp is not None:
                        intr = max(0.0, tp - s["opt_long_strike"]) if s["opt_type"] == "C" else max(0.0, s["opt_long_strike"] - tp)
                        if s["opt_structure"] == "DEBIT_SPREAD" and s["opt_short_strike"] is not None:
                            intr = min(intr, abs(s["opt_short_strike"] - s["opt_long_strike"]))
                        s[rk] = round((intr - s["opt_mid"]) / s["opt_mid"], 2)

            score_val, hard_capped = compute_score(s)
            s["score"] = score_val
            s["hard_capped"] = hard_capped
            if hard_capped:
                rflags.append("CAPPED")
            s["risk_flags"] = " | ".join(rflags) if rflags else "CLEAN"
            s["blockers"] = " | ".join(blockers) if blockers else "NONE"

            sid = f"{s['ticker']}_{bucket_name}_{s['timeframe']}_{s['signal']}_{s['div_type']}_{s['pivot_1_time']}_{s['pivot_2_time']}"
            s["sig_id"] = sid
            if sid not in seen:
                s["is_new"], s["first_seen_price"], s["pct_since_signal"] = True, s["current_price"], 0.0
                seen[sid] = {"first_seen_at": now_utc, "first_seen_price": s["current_price"]}
                seen_dirty = True
            else:
                fsp = _safe_float(seen[sid].get("first_seen_price"), s["current_price"]) or s["current_price"]
                s["is_new"], s["first_seen_price"] = False, round(fsp, 2)
                s["pct_since_signal"] = round(((s["current_price"] - fsp) / fsp) * 100.0, 2) if fsp > 0 else 0.0
            filtered.append(s)

    _append_iv_log(daily_iv_to_log)
    if filtered:
        df_out = pd.DataFrame(filtered).sort_values(by=["score", "confluence_count"], ascending=[False, False])
        df_out["is_best_tf_for_ticker"] = ~df_out.duplicated(subset=["ticker", "dte_bucket"], keep="first")
        if KEEP_BEST_TF_ONLY:
            df_out = df_out[df_out["is_best_tf_for_ticker"] == True].copy()
        update_outcomes_ledger(df_out.to_dict("records"), now_utc)
        df_out.drop(columns=DROP_EXPORT_COLS, errors="ignore").to_csv(OUTPUT_CSV, index=False)
        print(f"Saved {len(df_out)} setups to {OUTPUT_CSV} | Win/loss ledger updated in {OUTCOMES_FILE}")
    else:
        print("No qualifying 7-60 DTE setups found.")
    if seen_dirty:
        save_seen(seen)


if __name__ == "__main__":
    main()
