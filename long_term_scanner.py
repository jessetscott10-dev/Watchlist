import os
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
MAX_TICKERS = int(os.getenv("MAX_TICKERS", "150"))
OUTPUT_CSV = "top_50_long_term_plays.csv"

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


def analyze_ticker(ticker: str, macro_news: str) -> dict | None:
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        hist = tk.history(period="5y", auto_adjust=False)

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not price and not hist.empty:
            price = float(hist["Close"].iloc[-1])
        if not price or price <= 0:
            return None

        # Price & Drawdown
        high_5y = float(hist["High"].max()) if not hist.empty else float(info.get("fiftyTwoWeekHigh") or price)
        pct_down_ath = round(((price - high_5y) / high_5y) * 100, 2) if high_5y > 0 else 0.0

        # Core Base Metrics
        volume = info.get("volume") or info.get("regularMarketVolume") or (int(hist["Volume"].iloc[-1]) if not hist.empty else 0)
        avg_volume = info.get("averageVolume") or 1
        market_cap = info.get("marketCap") or 0
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        fcf = info.get("freeCashflow")
        fcf_yield = round((fcf / market_cap) * 100, 2) if (fcf and market_cap > 0) else None
        op_cash_flow = info.get("operatingCashflow")
        rev_growth = info.get("revenueGrowth")
        eps_growth = info.get("earningsGrowth")
        target_mean = info.get("targetMeanPrice")
        upside_pct = round(((target_mean - price) / price) * 100, 2) if target_mean else None
        sector = info.get("sector", "Unknown")

        # Fixed Dividend Yield Calculation (prevents Yahoo decimal/pct mixup bug)
        div_rate = info.get("dividendRate") or 0.0
        if div_rate > 0 and price > 0:
            div_yield = round((div_rate / price) * 100, 2)
        else:
            raw_dy = info.get("dividendYield") or 0.0
            div_yield = round(raw_dy * 100, 2) if 0 < raw_dy <= 0.20 else round(raw_dy, 2)
            if div_yield > 20:
                div_yield = 0.0

        # ------------------------------------------------------------------
        # 10 NEW INSTITUTIONAL QUALITY & BALANCE SHEET REQUIREMENTS
        # ------------------------------------------------------------------
        roe = info.get("returnOnEquity")            # decimal
        roa = info.get("returnOnAssets")            # decimal
        op_margin = info.get("operatingMargins")    # decimal
        gross_margin = info.get("grossMargins")     # decimal
        ev_ebitda = info.get("enterpriseToEbitda")  # ratio
        debt_to_eq = info.get("debtToEquity")       # percentage (e.g. 85.0 = 85%)
        current_ratio = info.get("currentRatio")    # ratio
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

        payout_ratio = info.get("payoutRatio")      # decimal
        beta = info.get("beta")

        raw_news = tk.news or []
        latest_headline = ""
        if raw_news:
            latest_headline = (raw_news[0].get("content") or {}).get("title") or raw_news[0].get("title", "")

        # ------------------------------------------------------------------
        # SCORING (0-100 baseline + bonuses/penalties) FOR 2Y / 5Y / 10Y
        # ------------------------------------------------------------------
        score_2y, score_5y, score_10y = 50.0, 50.0, 50.0
        reasons = []
        inst_checks_passed = 0

        # Original Core Valuation / Growth / Yield
        if forward_pe and 0 < forward_pe < 22:
            score_2y += 10
            score_5y += 8
            reasons.append(f"Fwd P/E {forward_pe:.1f}x")
        elif forward_pe and forward_pe > 40:
            score_2y -= 10
            score_5y -= 5

        if trailing_pe and forward_pe and forward_pe < trailing_pe * 0.85:
            score_2y += 6
            reasons.append("Fwd EPS expanding")

        if upside_pct is not None:
            if upside_pct >= 20:
                score_2y += 12
                score_5y += 6
                reasons.append(f"{upside_pct:.1f}% upside")
            elif upside_pct >= 10:
                score_2y += 6
            elif upside_pct < -5:
                score_2y -= 8

        if fcf_yield is not None:
            if fcf_yield >= 5.0:
                score_5y += 12
                score_10y += 14
                reasons.append(f"FCF yld {fcf_yield:.1f}%")
            elif fcf_yield >= 2.5:
                score_5y += 6
                score_10y += 8
            elif fcf_yield < 0:
                score_5y -= 12
                score_10y -= 12

        if rev_growth and rev_growth >= 0.12:
            score_5y += 10
            score_10y += 12
            reasons.append(f"Rev +{rev_growth*100:.1f}%")
        if eps_growth and eps_growth >= 0.15:
            score_2y += 8
            score_5y += 8

        if -50 <= pct_down_ath <= -20:
            score_2y += 6
            score_5y += 8
            reasons.append(f"{abs(pct_down_ath):.1f}% off 5Y high")
        elif pct_down_ath < -65:
            score_2y -= 6

        if div_yield >= 2.0:
            score_5y += 4
            score_10y += 8
            reasons.append(f"Div {div_yield:.2f}%")

        # 1. ROE
        if roe is not None:
            if roe >= 0.15:
                score_5y += 6
                score_10y += 8
                inst_checks_passed += 1
                reasons.append(f"ROE {roe*100:.1f}%")
            elif roe < 0.05:
                score_5y -= 6
                score_10y -= 6

        # 2. ROA
        if roa is not None:
            if roa >= 0.07:
                score_5y += 4
                score_10y += 5
                inst_checks_passed += 1
            elif roa < 0:
                score_5y -= 5

        # 3. Operating Margin
        if op_margin is not None:
            if op_margin >= 0.18:
                score_5y += 6
                score_10y += 8
                inst_checks_passed += 1
                reasons.append(f"OpMgn {op_margin*100:.1f}%")
            elif op_margin < 0.05:
                score_5y -= 6

        # 4. Gross Margin
        if gross_margin is not None:
            if gross_margin >= 0.40:
                score_10y += 6
                inst_checks_passed += 1
            elif gross_margin < 0.15:
                score_10y -= 4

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
                inst_checks_passed += 1
            elif debt_to_eq > 200:
                score_5y -= 6
                score_10y -= 8

        # 7. Current Ratio
        if current_ratio is not None:
            if current_ratio >= 1.5:
                score_2y += 4
                score_5y += 4
                inst_checks_passed += 1
            elif current_ratio < 1.0:
                score_2y -= 6
                score_5y -= 4

        # 8. FCF Conversion (FCF / Net Income)
        if fcf_conv is not None:
            if fcf_conv >= 0.85:
                score_5y += 6
                score_10y += 8
                inst_checks_passed += 1
                reasons.append(f"FCF Conv {fcf_conv:.2f}x")
            elif fcf_conv < 0.50:
                score_5y -= 5

        # 9. Net Debt / EBITDA
        if net_debt_ebitda is not None:
            if net_debt_ebitda < 2.0:
                score_5y += 6
                score_10y += 6
                inst_checks_passed += 1
            elif net_debt_ebitda > 4.0:
                score_5y -= 8
                score_10y -= 8

        # 10. Dividend Sustainability & Beta Risk Filter
        if beta is not None and beta <= 1.2:
            score_10y += 4
        elif beta is not None and beta > 1.7:
            score_2y -= 4
            score_10y -= 4

        if div_rate > 0 and payout_ratio is not None:
            if payout_ratio <= 0.65:
                score_10y += 4
                inst_checks_passed += 1
            elif payout_ratio > 0.90:
                score_5y -= 5
                score_10y -= 6
        elif div_rate == 0 and (fcf_conv is not None and fcf_conv >= 0.85):
            # Non-dividend compounders pass if reinvesting cash cleanly
            inst_checks_passed += 1

        # Liquidity guard
        if avg_volume < 200_000:
            score_2y -= 15
            score_5y -= 10

        horizons = {"2Y": score_2y, "5Y": score_5y, "10Y": score_10y}
        best_horizon = max(horizons, key=horizons.get)
        composite = round((score_2y + score_5y + score_10y) / 3, 2)
        why = "; ".join(reasons) if reasons else "Balanced institutional profile"

        return {
            "Ticker": ticker,
            "Sector": sector,
            "Price": safe_round(price),
            "Volume": int(volume),
            "Trailing_PE": safe_round(trailing_pe),
            "Forward_PE": safe_round(forward_pe),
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
            "Payout_Ratio_Pct": safe_round(payout_ratio * 100, 1) if payout_ratio is not None else None,
            "Beta": safe_round(beta),
            "Rev_Growth_Pct": safe_round(rev_growth * 100, 1) if rev_growth is not None else None,
            "EPS_Growth_Pct": safe_round(eps_growth * 100, 1) if eps_growth is not None else None,
            "Analyst_Target": safe_round(target_mean),
            "Upside_Pct": upside_pct,
            "High_5Y": safe_round(high_5y),
            "Pct_Down_ATH": pct_down_ath,
            "Dividend_Rate": safe_round(div_rate),
            "Dividend_Yield_Pct": div_yield,
            "Inst_Checks_Passed": f"{inst_checks_passed}/10",
            "Score_2Y": safe_round(score_2y, 1),
            "Score_5Y": safe_round(score_5y, 1),
            "Score_10Y": safe_round(score_10y, 1),
            "Composite_Score": composite,
            "Best_Horizon": best_horizon,
            "Why": why,
            "Latest_News": latest_headline[:120],
            "Macro_Context": macro_news[:180],
        }
    except Exception as e:
        print(f"[ERROR] {ticker}: {e}")
        return None


def main():
    tickers = fetch_tickers_from_github(GITHUB_CSV_URL) or fetch_index_constituents()
    if MAX_TICKERS and len(tickers) > MAX_TICKERS:
        tickers = tickers[:MAX_TICKERS]

    macro_news = fetch_macro_news_summary()
    results = []

    for idx, t in enumerate(tickers, 1):
        row = analyze_ticker(t, macro_news)
        if row:
            results.append(row)
        if idx % 20 == 0 or idx == len(tickers):
            print(f"[PROGRESS] {idx}/{len(tickers)} scanned ({len(results)} valid)")
        time.sleep(REQUEST_SLEEP_SEC)

    if not results:
        pd.DataFrame([{"Ticker": "ERROR", "Why": "No data returned from yfinance"}]).to_csv(OUTPUT_CSV, index=False)
        return

    df = pd.DataFrame(results).sort_values("Composite_Score", ascending=False).reset_index(drop=True)
    df.head(50).to_csv(OUTPUT_CSV, index=False)
    print(f"[DONE] Wrote {min(len(df), 50)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
