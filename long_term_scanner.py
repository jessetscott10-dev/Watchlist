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

        high_5y = float(hist["High"].max()) if not hist.empty else float(info.get("fiftyTwoWeekHigh") or price)
        pct_down_ath = round(((price - high_5y) / high_5y) * 100, 2) if high_5y > 0 else 0.0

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
        div_rate = info.get("dividendRate") or 0.0
        raw_div_yld = info.get("dividendYield") or 0.0
        div_yield = round(raw_div_yld * 100, 2) if 0 < raw_div_yld < 1 else round(raw_div_yld, 2)
        sector = info.get("sector", "Unknown")

        raw_news = tk.news or []
        latest_headline = ""
        if raw_news:
            latest_headline = (raw_news[0].get("content") or {}).get("title") or raw_news[0].get("title", "")

        score_2y, score_5y, score_10y = 50.0, 50.0, 50.0
        reasons = []

        if forward_pe and 0 < forward_pe < 22:
            score_2y += 12
            score_5y += 10
            reasons.append(f"Attractive fwd P/E ({forward_pe:.1f}x)")
        elif forward_pe and forward_pe > 40:
            score_2y -= 10
            score_5y -= 5

        if trailing_pe and forward_pe and forward_pe < trailing_pe * 0.85:
            score_2y += 8
            reasons.append("Forward EPS expanding")

        if upside_pct is not None:
            if upside_pct >= 20:
                score_2y += 15
                score_5y += 8
                reasons.append(f"{upside_pct:.1f}% analyst upside")
            elif upside_pct >= 10:
                score_2y += 8
            elif upside_pct < -5:
                score_2y -= 10

        if fcf_yield is not None:
            if fcf_yield >= 5.0:
                score_5y += 18
                score_10y += 20
                reasons.append(f"Strong FCF yield ({fcf_yield:.1f}%)")
            elif fcf_yield >= 2.5:
                score_5y += 10
                score_10y += 12
            elif fcf_yield < 0:
                score_5y -= 15
                score_10y -= 15

        if rev_growth and rev_growth >= 0.12:
            score_5y += 12
            score_10y += 15
            reasons.append(f"Rev growth +{rev_growth*100:.1f}%")
        if eps_growth and eps_growth >= 0.15:
            score_2y += 10
            score_5y += 10

        if -50 <= pct_down_ath <= -20:
            score_2y += 8
            score_5y += 10
            reasons.append(f"{abs(pct_down_ath):.1f}% off 5Y high")
        elif pct_down_ath < -65:
            score_2y -= 8

        if div_yield >= 2.0:
            score_5y += 6
            score_10y += 10
            reasons.append(f"{div_yield:.2f}% dividend yield")

        if avg_volume < 200_000:
            score_2y -= 15
            score_5y -= 10

        horizons = {"2Y": score_2y, "5Y": score_5y, "10Y": score_10y}
        best_horizon = max(horizons, key=horizons.get)
        composite = round((score_2y + score_5y + score_10y) / 3, 2)
        why = "; ".join(reasons) if reasons else "Balanced valuation and cash flow profile"

        return {
            "Ticker": ticker,
            "Sector": sector,
            "Price": round(price, 2),
            "Volume": int(volume),
            "Trailing_PE": round(trailing_pe, 2) if trailing_pe else None,
            "Forward_PE": round(forward_pe, 2) if forward_pe else None,
            "Free_Cash_Flow_B": round(fcf / 1e9, 2) if fcf else None,
            "Op_Cash_Flow_B": round(op_cash_flow / 1e9, 2) if op_cash_flow else None,
            "FCF_Yield_Pct": fcf_yield,
            "Rev_Growth_Pct": round(rev_growth * 100, 1) if rev_growth else None,
            "EPS_Growth_Pct": round(eps_growth * 100, 1) if eps_growth else None,
            "Analyst_Target": round(target_mean, 2) if target_mean else None,
            "Upside_Pct": upside_pct,
            "High_5Y": round(high_5y, 2),
            "Pct_Down_ATH": pct_down_ath,
            "Dividend_Rate": round(div_rate, 2),
            "Dividend_Yield_Pct": div_yield,
            "Score_2Y": round(score_2y, 1),
            "Score_5Y": round(score_5y, 1),
            "Score_10Y": round(score_10y, 1),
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
