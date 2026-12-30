import os
import re
import time
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# ==============================================================================
# CONFIGURATION
# ==============================================================================
GITHUB_CSV_URL = os.getenv("GITHUB_CSV_URL", "").strip()
REQUEST_SLEEP_SEC = float(os.getenv("REQUEST_SLEEP_SEC", "0.5"))
MAX_TICKERS = int(os.getenv("MAX_TICKERS", "600"))

OUTPUT_TOP50_CSV = "top_50_long_term_plays.csv"
OUTPUT_BIG_BUYS_CSV = "top_20_big_player_buys.csv"

# Last 30 days (fd=30), open-market Purchases only (xp=1), >= $100K per filing (vl=100)
OPENINSIDER_URL = (
    "http://openinsider.com/screener?"
    "s=&o=&pl=&ph=&ll=&lh=&fd=30&fdr=&td=0&tdr=&fdlyl=&fdlyh=&daysago="
    "&xp=1&vl=100&vh=&ocl=&och=&sic1=-1&sicl=100&sich=9999&grp=0"
    "&nfl=&nfh=&nil=&nih=&nol=&noh=&v2l=&v2h=&oc2l=&oc2h=&sortcol=7&cnt=1000&page=1"
)

FALLBACK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "AVGO", "LLY", "JPM",
    "UNH", "V", "XOM", "MA", "COST", "HD", "PG", "JNJ", "ABBV", "BAC",
    "CRM", "NFLX", "CVX", "KO", "PEP", "MRK", "TMO", "AMD", "ADBE", "WMT",
    "CSCO", "LIN", "ACN", "MCD", "ABT", "ORCL", "IBM", "TXN", "QCOM", "INTU",
    "AMGN", "CAT", "GE", "VZ", "DIS", "CMCSA", "NOW", "SPGI", "ISRG", "BKNG",
    "GS", "BLK", "SYK", "RTX", "LOW", "AXP", "UBER", "TJX", "MDT", "ETN",
    "VRTX", "REGN", "BSX", "PGR", "CB", "SCHW", "DE", "ADP", "LMT", "FI",
    "CI", "PLD", "PANW", "SO", "DUK", "NEE", "CL", "MO", "SHW", "BMY",
    "GILD", "USB", "PNC", "TGT", "FDX", "UPS", "NSC", "CSX", "EMR", "ITW",
    "SLB", "COP", "EOG", "MPC", "PSX", "FANG", "FCX", "NEM", "SLV", "IWM",
]


def safe_round(val, digits=2):
    if val is None or pd.isna(val):
        return None
    try:
        return round(float(val), digits)
    except Exception:
        return None


def parse_money(val) -> float:
    if pd.isna(val):
        return 0.0
    s = re.sub(r"[^0-9.\-]", "", str(val))
    try:
        return abs(float(s))
    except ValueError:
        return 0.0


def calc_rsi_14(close_series: pd.Series) -> float | None:
    if close_series is None or len(close_series) < 20:
        return None
    delta = close_series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return safe_round(rsi.iloc[-1], 1)


def filter_company_headline(raw_news: list, ticker: str, short_name: str) -> str:
    if not raw_news:
        return ""
    clean_ticker = ticker.upper().replace("-", ".")
    first_word = ""
    if short_name:
        cleaned = short_name.strip().split()[0].strip(",.()").upper()
        if len(cleaned) >= 3:
            first_word = cleaned

    for item in raw_news[:8]:
        title = ((item.get("content") or {}).get("title") or item.get("title") or "").strip()
        if not title:
            continue
        title_up = title.upper()
        if clean_ticker in title_up or (first_word and first_word in title_up):
            return title[:120]

    return ""


# ==============================================================================
# 1. TOP 20 BIG PLAYER / SEC FORM 4 BUYING (LAST 30 DAYS)
# ==============================================================================
def fetch_form4_buys() -> tuple[pd.DataFrame, dict]:
    """
    Returns (top_20_df, buy_lookup_dict_in_millions_by_ticker).
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
        resp = requests.get(OPENINSIDER_URL, headers=headers, timeout=25)
        resp.raise_for_status()

        tables = pd.read_html(StringIO(resp.text))
        df = next((t for t in tables if any("Ticker" in str(c) for c in t.columns)), None)
        if df is None or df.empty:
            raise ValueError("Could not locate Form 4 table on OpenInsider response.")

        df.columns = [str(c).replace("\xa0", " ").strip() for c in df.columns]

        ticker_col = next(c for c in df.columns if "Ticker" in c)
        company_col = next((c for c in df.columns if "Company" in c), None)
        insider_col = next((c for c in df.columns if "Insider" in c), None)
        title_col = next((c for c in df.columns if "Title" in c), None)
        value_col = next(c for c in df.columns if "Value" in c)
        filing_col = next((c for c in df.columns if "Filing Date" in c), None)

        work = pd.DataFrame()
        work["Ticker"] = df[ticker_col].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
        work["Company"] = df[company_col].astype(str).str.strip() if company_col else ""
        work["Insider"] = df[insider_col].astype(str).str.strip() if insider_col else ""
        work["Title"] = df[title_col].astype(str).str.strip() if title_col else ""
        work["Value_USD"] = df[value_col].apply(parse_money)
        work["Filing_Date"] = df[filing_col].astype(str).str.strip() if filing_col else ""

        work = work[(work["Ticker"] != "") & (work["Ticker"] != "NAN") & (work["Value_USD"] > 0)]

        all_grouped = (
            work.groupby("Ticker", as_index=False)
            .agg(
                Company=("Company", "first"),
                Total_Bought_USD=("Value_USD", "sum"),
                Buy_Filings_Count=("Value_USD", "count"),
                Unique_Buyers=("Insider", "nunique"),
                Largest_Single_Buy_USD=("Value_USD", "max"),
                Most_Recent_Filing=("Filing_Date", "max"),
                Sample_Titles=("Title", lambda s: "; ".join(sorted(set(x for x in s if x))[:3])),
            )
            .sort_values("Total_Bought_USD", ascending=False)
            .reset_index(drop=True)
        )

        all_grouped["Total_Bought_M"] = (all_grouped["Total_Bought_USD"] / 1e6).round(2)
        all_grouped["Largest_Buy_M"] = (all_grouped["Largest_Single_Buy_USD"] / 1e6).round(2)

        buy_lookup = dict(zip(all_grouped["Ticker"], all_grouped["Total_Bought_M"]))

        cols = [
            "Ticker",
            "Company",
            "Total_Bought_M",
            "Buy_Filings_Count",
            "Unique_Buyers",
            "Largest_Buy_M",
            "Most_Recent_Filing",
            "Sample_Titles",
        ]
        top20 = all_grouped[cols].head(20).reset_index(drop=True)
        print(f"[INFO] Loaded Form 4 30D buys ({len(all_grouped)} unique tickers; top 20 saved).")
        return top20, buy_lookup
    except Exception as e:
        print(f"[WARN] Form 4 pull failed: {e}")
        err_df = pd.DataFrame([{"Ticker": "ERROR", "Company": str(e)}])
        return err_df, {}


# ==============================================================================
# 2. TICKER UNIVERSE (GITHUB CSV OR SPY / QQQ / DIA)
# ==============================================================================
def fetch_tickers_from_github(url: str) -> list[str]:
    if not url or "YOUR_USER" in url:
        return []
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        col = next((c for c in df.columns if c.strip().lower() in ["ticker", "symbol", "tickers"]), None)
        if not col:
            return []
        return (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(".", "-", regex=False)
            .unique()
            .tolist()
        )
    except Exception as e:
        print(f"[WARN] GitHub CSV load failed: {e}")
        return []


def fetch_index_constituents() -> list[str]:
    tickers = set()
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}

    for name, url in [
        ("SPY", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("QQQ", "https://en.wikipedia.org/wiki/Nasdaq-100"),
        ("DIA", "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"),
    ]:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            tables = pd.read_html(StringIO(r.text))
            df = next(t for t in tables if "Symbol" in t.columns or "Ticker" in t.columns)
            col = "Symbol" if "Symbol" in df.columns else "Ticker"
            tickers.update(df[col].astype(str).str.replace(".", "-", regex=False))
            print(f"[INFO] Loaded {name} (total unique: {len(tickers)})")
        except Exception as e:
            print(f"[WARN] {name} fetch failed: {e}")

    if not tickers:
        print(f"[WARN] Using built-in FALLBACK_TICKERS ({len(FALLBACK_TICKERS)} tickers).")
        return FALLBACK_TICKERS.copy()

    return sorted(tickers)


# ==============================================================================
# 3. MACRO CONTEXT & SINGLE-TICKER ANALYSIS
# ==============================================================================
def fetch_macro_news_summary() -> str:
    headlines = []
    for sym in ["SPY", "^TNX", "^VIX"]:
        try:
            for item in (yf.Ticker(sym).news or [])[:2]:
                title = (item.get("content") or {}).get("title") or item.get("title", "")
                if title:
                    headlines.append(f"[{sym}] {title}")
        except Exception:
            continue
    return " | ".join(headlines[:6]) if headlines else "Unavailable"


def analyze_ticker(ticker: str, macro_news: str, form4_lookup: dict) -> dict | None:
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        hist = tk.history(period="5y", auto_adjust=False)

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not price and not hist.empty:
            price = float(hist["Close"].iloc[-1])
        if not price or price <= 0:
            return None

        # Price, 5Y High & Trend Indicators (Zero extra API calls)
        high_5y = float(hist["High"].max()) if not hist.empty else float(info.get("fiftyTwoWeekHigh") or price)
        pct_down_ath = round(((price - high_5y) / high_5y) * 100, 2) if high_5y > 0 else 0.0

        close = hist["Close"].dropna() if (not hist.empty and "Close" in hist.columns) else pd.Series(dtype=float)
        sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
        sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
        pct_vs_200dma = safe_round(((price - sma_200) / sma_200) * 100, 2) if (sma_200 and sma_200 > 0) else None
        sma50_vs_200dma = safe_round(((sma_50 - sma_200) / sma_200) * 100, 2) if (sma_50 and sma_200 and sma_200 > 0) else None
        rsi_14 = calc_rsi_14(close)

        # Core Base Metrics
        volume = info.get("volume") or info.get("regularMarketVolume") or (int(hist["Volume"].iloc[-1]) if not hist.empty else 0)
        avg_volume = info.get("averageVolume") or 1
        market_cap = info.get("marketCap") or 0
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        peg_ratio = info.get("pegRatio")
        fcf = info.get("freeCashflow")
        fcf_yield = round((fcf / market_cap) * 100, 2) if (fcf and market_cap > 0) else None
        op_cash_flow = info.get("operatingCashflow")
        rev_growth = info.get("revenueGrowth")
        eps_growth = info.get("earningsGrowth")
        sector = info.get("sector", "Unknown")
        short_name = info.get("shortName", "")

        # Analyst Conviction & Dispersion
        target_mean = info.get("targetMeanPrice")
        target_high = info.get("targetHighPrice")
        target_low = info.get("targetLowPrice")
        upside_pct = round(((target_mean - price) / price) * 100, 2) if target_mean else None
        analyst_count = info.get("numberOfAnalystOpinions")
        rec_mean = info.get("recommendationMean")
        target_spread_pct = (
            safe_round(((target_high - target_low) / target_mean) * 100, 1)
            if (target_high is not None and target_low is not None and target_mean and target_mean > 0)
            else None
        )

        # Fixed Dividend Yield Calculation
        div_rate = info.get("dividendRate") or 0.0
        if div_rate > 0 and price > 0:
            div_yield = round((div_rate / price) * 100, 2)
        else:
            raw_dy = info.get("dividendYield") or 0.0
            div_yield = round(raw_dy * 100, 2) if 0 < raw_dy <= 0.20 else round(raw_dy, 2)
            if div_yield > 20:
                div_yield = 0.0

        # 10 Institutional Quality & Balance Sheet Metrics + Quick Ratio
        roe = info.get("returnOnEquity")
        roa = info.get("returnOnAssets")
        op_margin = info.get("operatingMargins")
        gross_margin = info.get("grossMargins")
        ev_ebitda = info.get("enterpriseToEbitda")
        debt_to_eq = info.get("debtToEquity")
        current_ratio = info.get("currentRatio")
        quick_ratio = info.get("quickRatio")
        net_income = info.get("netIncomeToCommon")
        fcf_conv = (fcf / net_income) if (fcf is not None and net_income and net_income > 0) else None

        total_debt = info.get("totalDebt")
        total_cash = info.get("totalCash")
        ebitda = info.get("ebitda")
        net_debt_ebitda = (
            (total_debt - (total_cash or 0)) / ebitda
            if (total_debt is not None and ebitda and ebitda > 0)
            else None
        )

        payout_ratio = info.get("payoutRatio")
        beta = info.get("beta")

        # Form 4 30-day buying cross-reference
        form4_buy_m = form4_lookup.get(ticker, 0.0)

        # Filtered Company-Specific News Headline
        latest_headline = filter_company_headline(tk.news or [], ticker, short_name)

        # Data Completeness Count (out of 20 core fields)
        core_fields = [
            trailing_pe, forward_pe, ev_ebitda, fcf, op_cash_flow, rev_growth, eps_growth,
            target_mean, analyst_count, roe, roa, op_margin, gross_margin, debt_to_eq,
            current_ratio, quick_ratio, net_debt_ebitda, beta, sma_200, rsi_14
        ]
        data_fields_ok = sum(1 for v in core_fields if v is not None and not pd.isna(v))

        # ------------------------------------------------------------------
        # BASE SCORING (Split Business Quality vs. Valuation / Entry Timing)
        # ------------------------------------------------------------------
        quality_score = 50.0
        score_2y, score_5y, score_10y = 50.0, 50.0, 50.0
        reasons = []
        inst_checks_passed = 0
        flags = []

        if form4_buy_m >= 1.0:
            flags.append("INSIDER_BUY_30D")
            score_2y += 4
            score_5y += 4
            reasons.append(f"Form 4 buys ${form4_buy_m:.1f}M (30d)")

        rev_growth_pct = rev_growth * 100 if rev_growth is not None else None
        eps_growth_pct = eps_growth * 100 if eps_growth is not None else None
        is_cyclical_peak_risk = (
            (forward_pe is not None and 0 < forward_pe < 6.0 and fcf_conv is not None and fcf_conv < 0.70)
            or (rev_growth_pct is not None and rev_growth_pct > 100 and fcf_conv is not None and fcf_conv < 0.70)
        )
        if is_cyclical_peak_risk:
            flags.append("CYCLICAL_PEAK_RISK")

        if forward_pe and 6.0 <= forward_pe < 22:
            score_2y += 10
            score_5y += 8
            reasons.append(f"Fwd P/E {forward_pe:.1f}x")
        elif forward_pe and 0 < forward_pe < 6.0:
            score_2y += 4
            score_5y += 2
            reasons.append(f"Low Fwd P/E {forward_pe:.1f}x (capped)")
        elif forward_pe and forward_pe > 40:
            score_2y -= 10
            score_5y -= 5

        if trailing_pe and forward_pe and forward_pe < trailing_pe * 0.85 and not is_cyclical_peak_risk:
            score_2y += 6
            reasons.append("Fwd EPS expanding")

        if target_spread_pct is not None and target_spread_pct > 60:
            flags.append("HIGH_DISPERSION")

        if upside_pct is not None and (analyst_count is None or analyst_count >= 5):
            if upside_pct >= 20:
                bonus = 12 if "HIGH_DISPERSION" not in flags else 6
                score_2y += bonus
                score_5y += bonus / 2
                reasons.append(f"{upside_pct:.1f}% upside ({analyst_count or '?'} analysts)")
            elif upside_pct >= 10:
                score_2y += 6
            elif upside_pct < -5:
                score_2y -= 8

        if fcf_yield is not None:
            if fcf_yield >= 5.0:
                score_5y += 12
                score_10y += 14
                quality_score += 8
                reasons.append(f"FCF yld {fcf_yield:.1f}%")
            elif fcf_yield >= 2.5:
                score_5y += 6
                score_10y += 8
                quality_score += 4
            elif fcf_yield < 0:
                score_5y -= 12
                score_10y -= 12
                quality_score -= 10

        if rev_growth_pct is not None:
            capped_rev = min(rev_growth_pct, 50.0)
            if capped_rev >= 12.0:
                score_5y += 10
                score_10y += 12
                reasons.append(f"Rev +{rev_growth_pct:.1f}%")
        if eps_growth_pct is not None:
            capped_eps = min(eps_growth_pct, 100.0)
            if capped_eps >= 15.0 and not is_cyclical_peak_risk:
                score_2y += 8
                score_5y += 8

        if peg_ratio is not None and 0 < peg_ratio <= 1.5:
            score_2y += 4
            score_5y += 4
        elif peg_ratio is not None and peg_ratio > 3.0:
            score_2y -= 4

        if pct_vs_200dma is not None and pct_vs_200dma < -15.0:
            flags.append("FALLING_KNIFE")
            score_2y -= 8
        elif -50 <= pct_down_ath <= -20 and (pct_vs_200dma is None or pct_vs_200dma >= -10.0):
            flags.append("VALUE_BASE")
            score_2y += 6
            score_5y += 8
            reasons.append(f"{abs(pct_down_ath):.1f}% off 5Y high")
        elif pct_down_ath < -65:
            score_2y -= 6

        if rsi_14 is not None and rsi_14 >= 72:
            flags.append("OVERBOUGHT_RSI")
            score_2y -= 4

        if div_yield >= 2.0:
            score_5y += 4
            score_10y += 8
            reasons.append(f"Div {div_yield:.2f}%")

        # 1. ROE
        if roe is not None:
            if roe >= 0.15:
                score_5y += 6
                score_10y += 8
                quality_score += 8
                inst_checks_passed += 1
                reasons.append(f"ROE {roe*100:.1f}%")
            elif roe < 0.05:
                score_5y -= 6
                score_10y -= 6
                quality_score -= 6

        # 2. ROA
        if roa is not None:
            if roa >= 0.07:
                score_5y += 4
                score_10y += 5
                quality_score += 6
                inst_checks_passed += 1
            elif roa < 0:
                score_5y -= 5
                quality_score -= 5

        # 3. Operating Margin
        if op_margin is not None:
            if op_margin >= 0.18:
                score_5y += 6
                score_10y += 8
                quality_score += 8
                inst_checks_passed += 1
                reasons.append(f"OpMgn {op_margin*100:.1f}%")
            elif op_margin < 0.05:
                score_5y -= 6
                quality_score -= 6

        # 4. Gross Margin
        if gross_margin is not None:
            if gross_margin >= 0.40:
                score_10y += 6
                quality_score += 5
                inst_checks_passed += 1
            elif gross_margin < 0.15:
                score_10y -= 4
                quality_score -= 4

        # 5. EV/EBITDA
        if ev_ebitda is not None and ev_ebitda > 0:
            if ev_ebitda < 14:
                score_2y += 6
                score_5y += 6
                inst_checks_passed += 1
                reasons.append(f"EV/EBITDA {ev_ebitda:.1f}x")
            elif ev_ebitda > 25:
                score_2y -= 6
                score_5y -= 4

        # 6. Debt-to-Equity
        if debt_to_eq is not None:
            if debt_to_eq < 80:
                score_5y += 5
                score_10y += 6
                quality_score += 6
                inst_checks_passed += 1
            elif debt_to_eq > 200:
                score_5y -= 6
                score_10y -= 8
                quality_score -= 6

        # 7. Current Ratio & Quick Ratio Check
        if current_ratio is not None:
            if current_ratio >= 1.5:
                score_2y += 4
                score_5y += 4
                quality_score += 4
                inst_checks_passed += 1
            elif current_ratio < 1.0:
                score_2y -= 6
                score_5y -= 4
                quality_score -= 4

        if quick_ratio is not None and quick_ratio < 0.8:
            score_2y -= 3
            quality_score -= 3

        # 8. FCF Conversion
        if fcf_conv is not None:
            if fcf_conv >= 0.85:
                score_5y += 6
                score_10y += 8
                quality_score += 8
                inst_checks_passed += 1
                reasons.append(f"FCF Conv {fcf_conv:.2f}x")
            elif fcf_conv < 0.50:
                score_5y -= 5
                quality_score -= 5

        # 9. Net Debt / EBITDA
        if net_debt_ebitda is not None:
            if net_debt_ebitda < 2.0:
                score_5y += 6
                score_10y += 6
                quality_score += 6
                inst_checks_passed += 1
            elif net_debt_ebitda > 4.0:
                score_5y -= 8
                score_10y -= 8
                quality_score -= 8

        # 10. Dividend Sustainability & Beta Risk
        if beta is not None and beta <= 1.2:
            score_10y += 4
            quality_score += 3
        elif beta is not None and beta > 1.7:
            score_2y -= 4
            score_10y -= 4

        if div_rate > 0 and payout_ratio is not None:
            if payout_ratio <= 0.65:
                score_10y += 4
                quality_score += 3
                inst_checks_passed += 1
            elif payout_ratio > 0.90:
                score_5y -= 5
                score_10y -= 6
                quality_score -= 5
        elif div_rate == 0 and (fcf_conv is not None and fcf_conv >= 0.85):
            inst_checks_passed += 1

        if avg_volume < 200_000:
            score_2y -= 15
            score_5y -= 10

        entry_flag = " | ".join(flags) if flags else "NORMAL"
        why = "; ".join(reasons) if reasons else "Balanced institutional profile"

        return {
            "Ticker": ticker,
            "Sector": sector,
            "Price": safe_round(price),
            "Volume": int(volume),
            "Trailing_PE": safe_round(trailing_pe),
            "Forward_PE": safe_round(forward_pe),
            "PEG_Ratio": safe_round(peg_ratio),
            "EV_EBITDA": safe_round(ev_ebitda),
            "Free_Cash_Flow_B": safe_round(fcf / 1e9) if fcf else None,
            "Op_Cash_Flow_B": safe_round(op_cash_flow / 1e9) if op_cash_flow else None,
            "FCF_Yield_Pct": fcf_yield,
            "FCF_Conversion": safe_round(fcf_conv),
            "ROE_Pct": safe_round(roe * 100, 1) if roe is not None else None,
            "ROA_Pct": safe_round(roa * 100, 1) if roa is not None else None,
            "Op_Margin_Pct": safe_round(op_margin * 100, 1) if op_margin is not None else None,
            "Gross_Margin_Pct": safe_round(gross_margin * 100, 1) if gross_margin is not None else None,
            "Debt_to_Equity_Pct": safe_round(debt_to_eq, 1),
            "Net_Debt_EBITDA": safe_round(net_debt_ebitda),
            "Current_Ratio": safe_round(current_ratio),
            "Quick_Ratio": safe_round(quick_ratio),
            "Payout_Ratio_Pct": safe_round(payout_ratio * 100, 1) if payout_ratio is not None else None,
            "Beta": safe_round(beta),
            "Pct_vs_200DMA": pct_vs_200dma,
            "SMA50_vs_200DMA_Pct": sma50_vs_200dma,
            "RSI_14": rsi_14,
            "Rev_Growth_Pct": safe_round(rev_growth_pct, 1),
            "EPS_Growth_Pct": safe_round(eps_growth_pct, 1),
            "Analyst_Target": safe_round(target_mean),
            "Upside_Pct": upside_pct,
            "Analyst_Count": int(analyst_count) if analyst_count is not None else None,
            "Rec_Mean": safe_round(rec_mean),
            "Target_Spread_Pct": target_spread_pct,
            "High_5Y": safe_round(high_5y),
            "Pct_Down_ATH": pct_down_ath,
            "Dividend_Rate": safe_round(div_rate),
            "Dividend_Yield_Pct": div_yield,
            "Form4_Buy_30D_M": form4_buy_m,
            "Inst_Checks_Passed": f"{inst_checks_passed}/10",
            "Data_Fields_OK": f"{data_fields_ok}/20",
            "Business_Quality": safe_round(quality_score, 1),
            "Entry_Flag": entry_flag,
            "Score_2Y": safe_round(score_2y, 1),
            "Score_5Y": safe_round(score_5y, 1),
            "Score_10Y": safe_round(score_10y, 1),
            "Composite_Score": 0.0,
            "Best_Horizon": "5Y",
            "Why": why,
            "Latest_News": latest_headline,
            "Macro_Context": macro_news[:180],
        }
    except Exception as e:
        print(f"[ERROR] {ticker}: {e}")
        return None


def apply_sector_relative_adjustments(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    sec_pe = df.groupby("Sector")["Forward_PE"].transform("median")
    sec_ev = df.groupby("Sector")["EV_EBITDA"].transform("median")

    df["Sector_Med_Fwd_PE"] = sec_pe.round(2)
    df["Sector_Med_EV_EBITDA"] = sec_ev.round(2)

    pe_adj, ev_adj = [], []
    for _, row in df.iterrows():
        adj_p = 0.0
        if pd.notna(row["Forward_PE"]) and pd.notna(row["Sector_Med_Fwd_PE"]) and row["Sector_Med_Fwd_PE"] > 0:
            if row["Forward_PE"] <= row["Sector_Med_Fwd_PE"] * 0.85:
                adj_p = 5.0
            elif row["Forward_PE"] >= row["Sector_Med_Fwd_PE"] * 1.25:
                adj_p = -4.0

        adj_e = 0.0
        if pd.notna(row["EV_EBITDA"]) and pd.notna(row["Sector_Med_EV_EBITDA"]) and row["Sector_Med_EV_EBITDA"] > 0:
            if row["EV_EBITDA"] <= row["Sector_Med_EV_EBITDA"] * 0.85:
                adj_e = 5.0
            elif row["EV_EBITDA"] >= row["Sector_Med_EV_EBITDA"] * 1.25:
                adj_e = -4.0

        pe_adj.append(adj_p)
        ev_adj.append(adj_e)

    df["Score_2Y"] = (df["Score_2Y"] + pd.Series(pe_adj) + pd.Series(ev_adj)).round(1)
    df["Score_5Y"] = (df["Score_5Y"] + pd.Series(pe_adj) + pd.Series(ev_adj)).round(1)
    df["Score_10Y"] = (df["Score_10Y"] + pd.Series(pe_adj) * 0.5 + pd.Series(ev_adj) * 0.5).round(1)

    df["Composite_Score"] = ((df["Score_2Y"] + df["Score_5Y"] + df["Score_10Y"]) / 3).round(2)
    df["Best_Horizon"] = df[["Score_2Y", "Score_5Y", "Score_10Y"]].idxmax(axis=1).map({
        "Score_2Y": "2Y",
        "Score_5Y": "5Y",
        "Score_10Y": "10Y",
    })
    return df


def main():
    # 1. Pull last 30 days Form 4 open-market purchases & save Top 20 CSV
    top20_buys, form4_lookup = fetch_form4_buys()
    top20_buys.to_csv(OUTPUT_BIG_BUYS_CSV, index=False)
    print(f"[DONE] Wrote {len(top20_buys)} rows to {OUTPUT_BIG_BUYS_CSV}")

    # 2. Load ticker universe & run long-term scanner
    tickers = fetch_tickers_from_github(GITHUB_CSV_URL) or fetch_index_constituents()
    if MAX_TICKERS and len(tickers) > MAX_TICKERS:
        tickers = tickers[:MAX_TICKERS]

    macro_news = fetch_macro_news_summary()
    results = []

    for idx, t in enumerate(tickers, 1):
        row = analyze_ticker(t, macro_news, form4_lookup)
        if row:
            results.append(row)
        if idx % 20 == 0 or idx == len(tickers):
            print(f"[PROGRESS] {idx}/{len(tickers)} scanned ({len(results)} valid)")
        time.sleep(REQUEST_SLEEP_SEC)

    if not results:
        pd.DataFrame([{"Ticker": "ERROR", "Why": "No data returned from yfinance"}]).to_csv(OUTPUT_TOP50_CSV, index=False)
        return

    df = pd.DataFrame(results)
    df = apply_sector_relative_adjustments(df)
    df = df.sort_values("Composite_Score", ascending=False).reset_index(drop=True)
    df.head(50).to_csv(OUTPUT_TOP50_CSV, index=False)
    print(f"[DONE] Wrote {min(len(df), 50)} rows to {OUTPUT_TOP50_CSV}")


if __name__ == "__main__":
    main()
