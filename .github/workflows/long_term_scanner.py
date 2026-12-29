import os
import time
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# 1. Raw GitHub CSV URL containing a 'Ticker' or 'Symbol' column.
#    If left blank or unreachable, it falls back to pulling SPY/QQQ/DIA/IWM constituents.
GITHUB_CSV_URL = os.getenv(
    "GITHUB_CSV_URL",
    "https://raw.githubusercontent.com/YOUR_USER/YOUR_REPO/main/tickers.csv"
)

# 2. Pacing & Limits (Set MAX_TICKERS=None when running locally overnight)
REQUEST_SLEEP_SEC = 0.35      # Gentle pacing to avoid Yahoo 429 rate limits
MAX_TICKERS = int(os.getenv("MAX_TICKERS", "300"))  # Limit for GitHub Actions runs
OUTPUT_CSV = "top_50_long_term_plays.csv"

# 3. Alerting (Set as GitHub Secrets)
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
GMAIL_USER = os.getenv("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL", "")


# ==============================================================================
# 1. FETCH TICKERS (GITHUB CSV OR IWM / SPY / QQQ / DIA FALLBACK)
# ==============================================================================
def fetch_tickers_from_github(url: str) -> list[str]:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        col = next((c for c in df.columns if c.strip().lower() in ["ticker", "symbol", "tickers"]), None)
        if not col:
            raise ValueError(f"No Ticker/Symbol column found in {df.columns.tolist()}")
        tickers = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(".", "-", regex=False)  # BRK.B -> BRK-B for Yahoo
            .unique()
            .tolist()
        )
        print(f"[INFO] Loaded {len(tickers)} tickers from GitHub CSV.")
        return tickers
    except Exception as e:
        print(f"[WARN] Could not load GitHub CSV ({e}). Falling back to index ETFs.")
        return []


def fetch_index_constituents() -> list[str]:
    """Pulls constituents for SPY, QQQ, DIA, and IWM (via public iShares CSV for IWM)."""
    tickers = set()
    headers = {"User-Agent": "Mozilla/5.0"}

    # SPY (S&P 500)
    try:
        sp500 = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
        tickers.update(sp500["Symbol"].astype(str).str.replace(".", "-", regex=False))
    except Exception as e:
        print(f"[WARN] SPY fetch failed: {e}")

    # DIA (Dow 30)
    try:
        dia_tables = pd.read_html("https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average")
        dia_df = next(t for t in dia_tables if "Symbol" in t.columns)
        tickers.update(dia_df["Symbol"].astype(str).str.replace(".", "-", regex=False))
    except Exception as e:
        print(f"[WARN] DIA fetch failed: {e}")

    # QQQ (Nasdaq 100)
    try:
        qqq_tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100")
        qqq_df = next(t for t in qqq_tables if "Ticker" in t.columns or "Symbol" in t.columns)
        col = "Ticker" if "Ticker" in qqq_df.columns else "Symbol"
        tickers.update(qqq_df[col].astype(str).str.replace(".", "-", regex=False))
    except Exception as e:
        print(f"[WARN] QQQ fetch failed: {e}")

    # IWM (Russell 2000 - iShares public holdings CSV)
    try:
        iwm_url = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
        r = requests.get(iwm_url, headers=headers, timeout=20)
        lines = r.text.splitlines()
        start_idx = next(i for i, line in enumerate(lines) if line.startswith("Ticker,"))
        iwm_df = pd.read_csv(StringIO("\n".join(lines[start_idx:])))
        valid = iwm_df["Ticker"].dropna().astype(str).str.strip().str.upper()
        valid = valid[valid.str.match(r"^[A-Z.\-]{1,5}$")]
        tickers.update(valid.str.replace(".", "-", regex=False))
    except Exception as e:
        print(f"[WARN] IWM fetch failed: {e}")

    result = sorted(tickers)
    print(f"[INFO] Combined index constituents: {len(result)} unique tickers.")
    return result


# ==============================================================================
# 2. MACRO & COMPANY NEWS CONTEXT
# ==============================================================================
def fetch_macro_news_summary() -> str:
    """Pulls recent macro headlines from SPY, ^TNX (10Y Yield), and ^VIX."""
    headlines = []
    for sym in ["SPY", "^TNX", "^VIX"]:
        try:
            news = yf.Ticker(sym).news or []
            for item in news[:2]:
                title = item.get("content", {}).get("title") or item.get("title", "")
                if title:
                    headlines.append(f"[{sym}] {title}")
        except Exception:
            continue
    return " | ".join(headlines[:6]) if headlines else "No macro headlines fetched."


# ==============================================================================
# 3. ANALYZE SINGLE TICKER
# ==============================================================================
def analyze_ticker(ticker: str) -> dict | None:
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not price or price <= 0:
            return None

        # Historical All-Time High (ATH)
        hist = tk.history(period="max", auto_adjust=False)
        ath = float(hist["High"].max()) if not hist.empty else float(info.get("fiftyTwoWeekHigh") or price)
        pct_down_ath = round(((price - ath) / ath) * 100, 2) if ath > 0 else 0.0

        # Fundamentals & Forward Guidance Proxies
        volume = info.get("volume") or info.get("regularMarketVolume") or 0
        avg_volume = info.get("averageVolume") or 1
        market_cap = info.get("marketCap") or 0
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        fcf = info.get("freeCashflow")
        fcf_yield = round((fcf / market_cap) * 100, 2) if (fcf and market_cap > 0) else None
        op_cash_flow = info.get("operatingCashflow")
        rev_growth = info.get("revenueGrowth")  # decimal
        eps_growth = info.get("earningsGrowth")  # decimal
        target_mean = info.get("targetMeanPrice")
        upside_pct = round(((target_mean - price) / price) * 100, 2) if target_mean else None
        div_rate = info.get("dividendRate") or 0.0
        div_yield = round((info.get("dividendYield") or 0.0) * 100, 2) if info.get("dividendYield") and info.get("dividendYield") < 1 else round(info.get("dividendYield") or 0.0, 2)
        sector = info.get("sector", "Unknown")

        # Latest ticker-specific headline
        raw_news = tk.news or []
        latest_headline = ""
        if raw_news:
            latest_headline = raw_news[0].get("content", {}).get("title") or raw_news[0].get("title", "")

        # ------------------------------------------------------------------
        # SCORING LOGIC (0 - 100 Scale) FOR 2 / 5 / 10 YEAR HORIZONS
        # ------------------------------------------------------------------
        score_2y, score_5y, score_10y = 50.0, 50.0, 50.0
        reasons = []

        # Valuation (P/E compression / expansion)
        if forward_pe and 0 < forward_pe < 22:
            score_2y += 12
            score_5y += 10
            reasons.append(f"Attractive fwd P/E ({forward_pe:.1f}x)")
        elif forward_pe and forward_pe > 40:
            score_2y -= 10
            score_5y -= 5

        if trailing_pe and forward_pe and forward_pe < trailing_pe * 0.85:
            score_2y += 8
            reasons.append("Forward EPS expanding (>15% P/E drop)")

        # Analyst Target Upside (heaviest weight on 2Y)
        if upside_pct is not None:
            if upside_pct >= 20:
                score_2y += 15
                score_5y += 8
                reasons.append(f"{upside_pct:.1f}% analyst upside")
            elif upside_pct >= 10:
                score_2y += 8
            elif upside_pct < -5:
                score_2y -= 10

        # Free Cash Flow Yield (heaviest weight on 5Y & 10Y compounding)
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

        # Growth / Forward Guidance Proxy
        if rev_growth and rev_growth >= 0.12:
            score_5y += 12
            score_10y += 15
            reasons.append(f"Rev growth +{rev_growth*100:.1f}%")
        if eps_growth and eps_growth >= 0.15:
            score_2y += 10
            score_5y += 10

        # Drawdown from ATH (contrarian mean-reversion entry)
        if -50 <= pct_down_ath <= -20:
            score_2y += 8
            score_5y += 10
            reasons.append(f"{abs(pct_down_ath):.1f}% off ATH (discount entry)")
        elif pct_down_ath < -65:
            score_2y -= 8  # Potential value trap penalty

        # Dividend Yield & Compounding Income
        if div_yield >= 2.0:
            score_5y += 6
            score_10y += 10
            reasons.append(f"{div_yield:.2f}% dividend yield")

        # Liquidity guard
        if avg_volume < 200_000:
            score_2y -= 15
            score_5y -= 10

        # Determine Best Hold Horizon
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
            "ATH": round(ath, 2),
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
        }
    except Exception:
        return None


# ==============================================================================
# 4. SEND ALERTS (DISCORD + GMAIL)
# ==============================================================================
def send_alerts(top50_df: pd.DataFrame, macro_news: str):
    lines = [
        f"**Macro Backdrop:** {macro_news}\n",
        "**Top 50 Long-Term Plays (2Y / 5Y / 10Y Holds)**\n"
    ]
    for i, row in top50_df.iterrows():
        lines.append(
            f"{i+1}. **{row['Ticker']}** ({row['Best_Horizon']} | Score: {row['Composite_Score']}) "
            f"@ ${row['Price']} | Off ATH: {row['Pct_Down_ATH']}% | "
            f"Fwd P/E: {row['Forward_PE']} | FCF Yld: {row['FCF_Yield_Pct']}% | "
            f"Div: {row['Dividend_Yield_Pct']}% | Upside: {row['Upside_Pct']}%\n"
            f"   *Why:* {row['Why']}\n"
        )
    full_report = "\n".join(lines)

    # Discord (chunked under 2000-char limit)
    if DISCORD_WEBHOOK_URL:
        chunk = ""
        for line in lines:
            if len(chunk) + len(line) > 1850:
                requests.post(DISCORD_WEBHOOK_URL, json={"content": chunk})
                chunk = ""
            chunk += line
        if chunk:
            requests.post(DISCORD_WEBHOOK_URL, json={"content": chunk})
        print("[INFO] Discord report sent.")

    # Gmail SMTP
    if GMAIL_USER and GMAIL_APP_PASSWORD and RECIPIENT_EMAIL:
        msg = MIMEMultipart()
        msg["From"] = GMAIL_USER
        msg["To"] = RECIPIENT_EMAIL
        msg["Subject"] = "Top 50 Long-Term Stock Plays (2Y / 5Y / 10Y)"
        msg.attach(MIMEText(full_report, "plain"))
        with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
            attachment = MIMEText(f.read(), "csv")
            attachment.add_header("Content-Disposition", "attachment", filename=OUTPUT_CSV)
            msg.attach(attachment)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
            server.send_message(msg)
        print(f"[INFO] Email sent to {RECIPIENT_EMAIL}.")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    tickers = fetch_tickers_from_github(GITHUB_CSV_URL)
    if not tickers:
        tickers = fetch_index_constituents()

    if MAX_TICKERS and len(tickers) > MAX_TICKERS:
        print(f"[INFO] Capping run to first {MAX_TICKERS} tickers (set MAX_TICKERS env var to override).")
        tickers = tickers[:MAX_TICKERS]

    macro_news = fetch_macro_news_summary()
    print(f"[INFO] Macro context: {macro_news}")

    results = []
    for idx, t in enumerate(tickers, 1):
        row = analyze_ticker(t)
        if row:
            results.append(row)
        if idx % 25 == 0:
            print(f"[PROGRESS] Scanned {idx}/{len(tickers)} tickers ({len(results)} valid)...")
        time.sleep(REQUEST_SLEEP_SEC)

    if not results:
        print("[ERROR] No valid ticker data retrieved.")
        return

    df = pd.DataFrame(results).sort_values("Composite_Score", ascending=False).reset_index(drop=True)
    top50 = df.head(50).reset_index(drop=True)
    top50.to_csv(OUTPUT_CSV, index=False)
    print(f"[DONE] Saved Top 50 plays to {OUTPUT_CSV}.")

    send_alerts(top50, macro_news)


if __name__ == "__main__":
    main()
