# ============================================================
# FIN 330 Final Project — Stock Analytics & Portfolio Dashboard
# NDSU Green (#00583d) & Yellow (#ffc425) Theme
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SECTION 0: PAGE CONFIG & NDSU THEME  (Design — keep separate)
# ============================================================
# This block handles page layout and CSS styling.
# All design code lives here so the finance logic stays clean.

st.set_page_config(
    page_title="FIN 330 — Stock Analytics",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #f5f5f5; }

    [data-testid="stSidebar"] { background-color: #00583d; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    [data-testid="stSidebar"] label { color: #ffc425 !important; font-weight: bold; }

    .ndsu-header {
        background-color: #00583d;
        padding: 18px 30px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .ndsu-header h1 { color: #ffc425; margin: 0; font-size: 2rem; }
    .ndsu-header p  { color: #ffffff; margin: 4px 0 0 0; font-size: 1rem; }

    .section-title {
        background-color: #00583d;
        color: #ffc425;
        padding: 8px 16px;
        border-radius: 6px;
        font-size: 1.1rem;
        font-weight: bold;
        margin: 18px 0 10px 0;
    }

    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 2px solid #00583d;
        border-radius: 10px;
        padding: 10px;
    }
    [data-testid="stMetricLabel"] { color: #00583d !important; font-weight: bold; }
    [data-testid="stMetricValue"] { color: #00583d !important; }

    .stButton > button {
        background-color: #ffc425;
        color: #00583d;
        font-weight: bold;
        border: none;
        border-radius: 8px;
    }
    .stButton > button:hover { background-color: #00583d; color: #ffc425; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='ndsu-header'>
    <h1>📈 Stock Analytics & Portfolio Dashboard</h1>
    <p>FIN 330 Final Project &nbsp;|&nbsp; North Dakota State University</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTION: Safe single or multi-ticker download
# ============================================================
# yfinance sometimes returns multi-level columns even for one
# ticker. This function always returns a clean DataFrame of
# closing prices with simple column names (ticker symbols).

def get_close(tickers, period):
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    # Flatten multi-level columns if present (common in newer yfinance versions)
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw["Close"]
    else:
        # Single ticker returns flat columns — grab just Close
        raw = raw[["Close"]]
        if isinstance(tickers, str):
            raw.columns = [tickers]
    return raw.dropna()


# ============================================================
# SECTION 1: SIDEBAR — USER INPUTS
# ============================================================

with st.sidebar:
    st.markdown("## 🔍 Analysis Controls")
    st.markdown("---")

    # Stock picker for Part 1 — Mag-7 / large blue-chip stocks
    stock_options = {
        "Apple (AAPL)":     "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "NVIDIA (NVDA)":    "NVDA",
        "Alphabet (GOOGL)": "GOOGL",
        "Amazon (AMZN)":    "AMZN",
        "Meta (META)":      "META",
        "Tesla (TSLA)":     "TSLA",
    }
    selected_label = st.selectbox("Select a Stock (Part 1)", list(stock_options.keys()))
    ticker = stock_options[selected_label]

    st.markdown("---")
    st.markdown("### 📊 Portfolio Weights (Part 2)")
    st.caption("Weights must sum to **1.00**")

    # Portfolio: 5 pre-selected Mag-7 / blue-chip stocks
    portfolio_tickers = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]
    weights = []
    for t in portfolio_tickers:
        w = st.slider(f"{t}", 0.0, 1.0, 0.20, 0.05)
        weights.append(w)

    total_weight = round(sum(weights), 2)
    if abs(total_weight - 1.0) > 0.01:
        st.warning(f"⚠️ Weights sum to {total_weight:.2f} — must equal 1.00")
    else:
        st.success("✅ Weights sum to 1.00")


# ============================================================
# TABS
# ============================================================

tab1, tab2 = st.tabs(["📌 Part 1: Individual Stock Analysis", "📊 Part 2: Portfolio Dashboard"])


# ============================================================
# ---- PART 1: INDIVIDUAL STOCK ANALYSIS ----
# ============================================================

with tab1:

    st.markdown(f"<div class='section-title'>Analyzing: {selected_label}</div>", unsafe_allow_html=True)

    # ----------------------------------------------------------
    # STEP 1: DATA COLLECTION
    # Finance Theory: The closing price is the final agreed-upon
    # price of the trading day — the standard input for all
    # technical indicators because it captures the full day's
    # trading activity and investor sentiment.
    # ----------------------------------------------------------
    price_df = get_close(ticker, "6mo")
    close    = price_df[ticker]          # 1-D Series of closing prices

    if len(close) < 55:
        st.error("Not enough trading days returned. Try a different stock or period.")
        st.stop()

    current_price = float(close.iloc[-1])

    # ----------------------------------------------------------
    # STEP 2: MOVING AVERAGES
    # Finance Theory: Moving averages smooth out daily noise to
    # reveal the underlying trend. 20-day = short-term trend;
    # 50-day = medium-term trend. When price > MA20 > MA50,
    # bullish momentum is building across multiple time horizons.
    # ----------------------------------------------------------
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()

    ma_20 = float(ma20.iloc[-1])
    ma_50 = float(ma50.iloc[-1])

    # Trend signal: compare current price to both moving averages
    if current_price > ma_20 and ma_20 > ma_50:
        trend       = "📈 Strong Uptrend"
        trend_color = "green"
    elif current_price < ma_20 and ma_20 < ma_50:
        trend       = "📉 Strong Downtrend"
        trend_color = "red"
    else:
        trend       = "↔️ Mixed Trend"
        trend_color = "orange"

    # ----------------------------------------------------------
    # STEP 3: RSI — Relative Strength Index (14-day)
    # Finance Theory: RSI is a momentum oscillator (0–100 scale).
    # >70 = overbought (stock may be due for a pullback)
    # <30 = oversold  (stock may be due for a bounce)
    # Measures the speed and magnitude of recent price changes.
    # ----------------------------------------------------------
    delta  = close.diff()
    gains  = delta.clip(lower=0)       # only positive days
    losses = -delta.clip(upper=0)      # only negative days (flipped to positive)

    avg_gain = float(gains.rolling(14).mean().iloc[-1])
    avg_loss = float(losses.rolling(14).mean().iloc[-1])

    if avg_loss == 0:
        rsi = 100.0
    else:
        rs  = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    if rsi > 70:
        rsi_signal = "🔴 Overbought (>70) — Possible Sell Signal"
    elif rsi < 30:
        rsi_signal = "🟢 Oversold (<30) — Possible Buy Signal"
    else:
        rsi_signal = "🟡 Neutral (30–70)"

    # ----------------------------------------------------------
    # STEP 4: VOLATILITY (20-day Annualized)
    # Finance Theory: Volatility = std dev of daily returns scaled
    # to annual by multiplying by √252 (trading days per year).
    # High volatility = higher risk = wider price swings.
    # ----------------------------------------------------------
    daily_returns = close.pct_change()
    vol_20_annual = float(daily_returns.iloc[-20:].std() * np.sqrt(252)) * 100

    if vol_20_annual > 40:
        vol_label = "🔴 High (>40%)"
    elif vol_20_annual > 25:
        vol_label = "🟡 Medium (25–40%)"
    else:
        vol_label = "🟢 Low (<25%)"

    # ----------------------------------------------------------
    # STEP 5: TRADING RECOMMENDATION
    # Finance Theory: Combining trend (MA), momentum (RSI), and
    # risk (volatility) gives a more reliable signal than any
    # single indicator alone. Confluence of signals = confidence.
    # ----------------------------------------------------------
    if trend_color == "green" and rsi < 70:
        recommendation = "✅ BUY — Uptrend confirmed, momentum has room to grow"
    elif trend_color == "red" and rsi > 30:
        recommendation = "🚫 SELL — Downtrend confirmed, momentum is fading"
    else:
        recommendation = "⏸️ HOLD — Mixed signals, wait for clearer direction"

    # --- Metric Cards ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price",  f"${current_price:.2f}")
    c2.metric("20-Day MA",      f"${ma_20:.2f}")
    c3.metric("50-Day MA",      f"${ma_50:.2f}")
    c4.metric("RSI (14-day)",   f"{rsi:.1f}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Trend Signal",   trend)
    c6.metric("RSI Signal",     rsi_signal)
    c7.metric("Volatility",     f"{vol_20_annual:.1f}%  —  {vol_label}")

    st.markdown(f"### 🏁 Final Recommendation: {recommendation}")

    # ==========================================================
    # DESIGN BLOCK: Price vs. Moving Averages Chart
    # Green ▲ arrow = price crosses ABOVE MA50 (bullish)
    # Red   ▼ arrow = price crosses BELOW MA50 (bearish)
    # ==========================================================
    st.markdown("<div class='section-title'>Price vs. Moving Averages Chart</div>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#f5f5f5")
    ax.set_facecolor("#ffffff")

    ax.plot(close.index, close.values, label="Close Price", color="#00583d", linewidth=2)
    ax.plot(ma20.index,  ma20.values,  label="MA 20",       color="#ffc425", linewidth=1.8, linestyle="--")
    ax.plot(ma50.index,  ma50.values,  label="MA 50",       color="#cc0000", linewidth=1.8, linestyle="--")

    # Crossover arrows at the MA50 line
    price_arr = close.values
    ma50_arr  = ma50.values
    for i in range(1, len(price_arr)):
        if np.isnan(ma50_arr[i]) or np.isnan(ma50_arr[i - 1]):
            continue
        # Bullish crossover: price crosses ABOVE MA50
        if price_arr[i - 1] < ma50_arr[i - 1] and price_arr[i] > ma50_arr[i]:
            ax.annotate("▲", xy=(close.index[i], price_arr[i]),
                        fontsize=16, color="green", ha="center", va="bottom")
        # Bearish crossover: price crosses BELOW MA50
        if price_arr[i - 1] > ma50_arr[i - 1] and price_arr[i] < ma50_arr[i]:
            ax.annotate("▼", xy=(close.index[i], price_arr[i]),
                        fontsize=16, color="red", ha="center", va="top")

    ax.set_title(f"{ticker} — Price vs. Moving Averages (6 Months)",
                 color="#00583d", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.info("💡 **Moving Averages** smooth out daily price noise to show the trend. "
            "Green ▲ = price crossed above the 50-day MA (bullish). "
            "Red ▼ = price crossed below the 50-day MA (bearish).")

    # ==========================================================
    # DESIGN BLOCK: RSI Chart
    # ==========================================================
    st.markdown("<div class='section-title'>RSI Chart (14-Day Momentum)</div>", unsafe_allow_html=True)

    avg_gain_series = gains.rolling(14).mean()
    avg_loss_series = losses.rolling(14).mean().replace(0, 1e-10)
    rsi_series      = 100 - (100 / (1 + avg_gain_series / avg_loss_series))

    fig_rsi, ax_rsi = plt.subplots(figsize=(12, 3))
    fig_rsi.patch.set_facecolor("#f5f5f5")
    ax_rsi.set_facecolor("#ffffff")

    ax_rsi.plot(rsi_series.index, rsi_series.values, color="#00583d", linewidth=1.8, label="RSI")
    ax_rsi.axhline(70, color="red",   linestyle="--", linewidth=1.2, label="Overbought (70)")
    ax_rsi.axhline(30, color="green", linestyle="--", linewidth=1.2, label="Oversold (30)")
    ax_rsi.fill_between(rsi_series.index, 70, rsi_series.values,
                        where=(rsi_series > 70), alpha=0.2, color="red")
    ax_rsi.fill_between(rsi_series.index, 30, rsi_series.values,
                        where=(rsi_series < 30), alpha=0.2, color="green")
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_title("RSI (14-Day)", color="#00583d", fontsize=13, fontweight="bold")
    ax_rsi.set_ylabel("RSI")
    ax_rsi.legend(loc="upper left")
    ax_rsi.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_rsi)

    st.info("💡 **RSI (Relative Strength Index):** Momentum indicator on a 0–100 scale. "
            "Above 70 = heavily bought, possibly overvalued (overbought). "
            "Below 30 = heavily sold, possibly undervalued (oversold).")


# ============================================================
# ---- PART 2: PORTFOLIO PERFORMANCE DASHBOARD ----
# ============================================================

with tab2:

    st.markdown("<div class='section-title'>Portfolio Performance vs. S&P 500 (Benchmarked via SPY)</div>",
                unsafe_allow_html=True)

    if abs(total_weight - 1.0) > 0.01:
        st.error("⚠️ Set portfolio weights to sum to 1.00 in the sidebar first.")
        st.stop()

    # ----------------------------------------------------------
    # STEP 1 & 2: DATA COLLECTION — Portfolio + SPY Benchmark
    # Finance Theory: SPY is an ETF that tracks the S&P 500
    # index (^GSPC). It is the standard benchmark for U.S.
    # equity portfolios. Beating SPY = your stock picks added
    # value beyond what you'd get by just holding the market.
    # ----------------------------------------------------------
    @st.cache_data(ttl=3600)
    def load_portfolio(tickers):
        df = get_close(tickers, "1y")
        return df

    all_tickers = portfolio_tickers + ["SPY"]
    price_data  = load_portfolio(all_tickers)

    port_prices = price_data[portfolio_tickers]
    spy_prices  = price_data["SPY"]

    # ----------------------------------------------------------
    # STEP 3: CALCULATE RETURNS
    # Finance Theory: Daily % change puts all stocks on the same
    # scale regardless of their dollar price.
    # pct_change() = (today - yesterday) / yesterday
    # ----------------------------------------------------------
    port_returns = port_prices.pct_change().dropna()
    spy_returns  = spy_prices.pct_change().dropna()

    # ----------------------------------------------------------
    # STEP 4: PORTFOLIO DAILY RETURN (WEIGHTED)
    # Finance Theory: Each day's portfolio return is the weighted
    # average of each stock's return. Higher-weight stocks have
    # more influence on the total portfolio performance.
    # ----------------------------------------------------------
    weight_array    = np.array(weights)
    portfolio_daily = port_returns.dot(weight_array)

    # ----------------------------------------------------------
    # STEP 5: PERFORMANCE METRICS
    # ----------------------------------------------------------

    # Total Return: compound growth = (1+r1)*(1+r2)*...-1
    # Finance Theory: We compound daily returns because gains
    # build on prior gains — this is how real investing works.
    total_return     = float((1 + portfolio_daily).prod() - 1) * 100
    benchmark_return = float((1 + spy_returns).prod() - 1) * 100
    outperformance   = total_return - benchmark_return

    # Annualized Volatility: std dev × √252
    # Finance Theory: Annualizing lets us compare risk across
    # different time frames on a common annual basis.
    port_vol_annual  = float(portfolio_daily.std() * np.sqrt(252)) * 100
    spy_vol_annual   = float(spy_returns.std() * np.sqrt(252)) * 100

    # Sharpe Ratio = (Return - Risk-Free Rate) / Volatility
    # Finance Theory: Tells us return earned per unit of risk.
    # A Sharpe > 1.0 is considered efficient.
    # Risk-free rate ≈ 5% annual (approx. current T-bill rate).
    risk_free_daily = 0.05 / 252
    excess_returns  = portfolio_daily - risk_free_daily
    sharpe_ratio    = float((excess_returns.mean() / portfolio_daily.std()) * np.sqrt(252))

    # Individual stock total returns over 1 year
    stock_returns = (port_prices.iloc[-1] / port_prices.iloc[0] - 1) * 100

    # --- Metric Cards ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio Total Return",  f"{total_return:.2f}%")
    c2.metric("S&P 500 Return (SPY)",    f"{benchmark_return:.2f}%")
    c3.metric("Outperformance",          f"{outperformance:+.2f}%",
              delta=f"{outperformance:+.2f}%")

    c4, c5, c6 = st.columns(3)
    c4.metric("Portfolio Volatility",    f"{port_vol_annual:.1f}%")
    c5.metric("S&P 500 Volatility",      f"{spy_vol_annual:.1f}%")
    c6.metric("Sharpe Ratio",            f"{sharpe_ratio:.2f}")

    # ----------------------------------------------------------
    # STEP 6: INTERPRETATION
    # Finance Theory: Three key questions investors must answer —
    # (1) Did we beat the market? → compare returns to benchmark
    # (2) Were we riskier?        → compare volatility
    # (3) Was the risk worth it?  → Sharpe Ratio > 1.0
    # ----------------------------------------------------------
    st.markdown("### 🧠 Interpretation")

    if outperformance > 0:
        st.success(f"✅ Your portfolio **outperformed** the S&P 500 by **{outperformance:.2f}%** — your stock picks added value.")
    else:
        st.warning(f"⚠️ Your portfolio **underperformed** the S&P 500 by **{abs(outperformance):.2f}%** — the index beat active selection.")

    if port_vol_annual > spy_vol_annual:
        st.warning(f"⚠️ Your portfolio was **more volatile** ({port_vol_annual:.1f}%) than the S&P 500 ({spy_vol_annual:.1f}%) — you took on more risk.")
    else:
        st.success(f"✅ Your portfolio was **less volatile** ({port_vol_annual:.1f}%) than the S&P 500 ({spy_vol_annual:.1f}%) — you took on less risk.")

    if sharpe_ratio > 1.0:
        st.success(f"✅ Sharpe Ratio of **{sharpe_ratio:.2f}** — strong risk-adjusted returns (>1.0 is considered good).")
    elif sharpe_ratio > 0:
        st.info(f"ℹ️ Sharpe Ratio of **{sharpe_ratio:.2f}** — positive return per unit of risk, but room for improvement.")
    else:
        st.warning(f"⚠️ Sharpe Ratio of **{sharpe_ratio:.2f}** — returns did not compensate for the risk taken.")

    # ==========================================================
    # DESIGN BLOCK: Cumulative Return Chart
    # ==========================================================
    st.markdown("<div class='section-title'>Cumulative Return: Portfolio vs. S&P 500 (1 Year)</div>",
                unsafe_allow_html=True)

    port_cum = (1 + portfolio_daily).cumprod() - 1
    spy_cum  = (1 + spy_returns).cumprod() - 1

    fig2, ax2 = plt.subplots(figsize=(12, 5))
    fig2.patch.set_facecolor("#f5f5f5")
    ax2.set_facecolor("#ffffff")

    ax2.plot(port_cum.index, port_cum * 100, label="Your Portfolio", color="#00583d", linewidth=2.5)
    ax2.plot(spy_cum.index,  spy_cum  * 100, label="S&P 500 (SPY)",  color="#ffc425", linewidth=2, linestyle="--")
    ax2.fill_between(port_cum.index, port_cum * 100, spy_cum * 100,
                     where=(port_cum >= spy_cum), alpha=0.15, color="green", label="Outperforming")
    ax2.fill_between(port_cum.index, port_cum * 100, spy_cum * 100,
                     where=(port_cum < spy_cum),  alpha=0.15, color="red",   label="Underperforming")
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax2.set_title("1-Year Cumulative Return: Portfolio vs. Benchmark",
                  color="#00583d", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Cumulative Return (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

    st.info("💡 **Cumulative Return** shows how $1 invested at the start of the year grew over time. "
            "Green shading = your portfolio is beating the S&P 500. "
            "Red shading = the index is winning. Staying in the green zone means your stock picks added value.")

    # ==========================================================
    # DESIGN BLOCK: Individual Stock Returns Bar Chart
    # ==========================================================
    st.markdown("<div class='section-title'>Individual Stock Returns vs. SPY (1 Year)</div>",
                unsafe_allow_html=True)

    bar_colors = ["#00583d" if r > benchmark_return else "#cc0000" for r in stock_returns]
    fig3, ax3  = plt.subplots(figsize=(10, 4))
    fig3.patch.set_facecolor("#f5f5f5")
    ax3.set_facecolor("#ffffff")

    bars = ax3.bar(portfolio_tickers, stock_returns, color=bar_colors, edgecolor="white", linewidth=1.2)
    ax3.axhline(benchmark_return, color="#ffc425", linewidth=2, linestyle="--",
                label=f"SPY Benchmark ({benchmark_return:.1f}%)")
    ax3.set_title("Individual Stock 1-Year Returns vs. S&P 500",
                  color="#00583d", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Return (%)")
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, stock_returns):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig3)

    st.info("💡 Green bars beat the S&P 500; red bars did not. "
            "The yellow dashed line is the benchmark return. "
            "Stocks above the line were contributors; stocks below were a drag on performance.")

    # ==========================================================
    # DESIGN BLOCK: Portfolio Allocation Pie Chart
    # ==========================================================
    st.markdown("<div class='section-title'>Portfolio Weight Allocation</div>", unsafe_allow_html=True)

    ndsu_palette = ["#00583d", "#ffc425", "#2e8b57", "#ffdf80", "#004d35"]
    fig4, ax4   = plt.subplots(figsize=(6, 6))
    fig4.patch.set_facecolor("#f5f5f5")
    ax4.pie(weights, labels=portfolio_tickers, autopct="%1.1f%%",
            colors=ndsu_palette, startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax4.set_title("Portfolio Allocation", color="#00583d", fontsize=13, fontweight="bold")
    st.pyplot(fig4)

    # ==========================================================
    # SUMMARY & DETAIL TABLES
    # Finance Theory: Tables let you compare all metrics side by
    # side — essential for communicating results to stakeholders.
    # ==========================================================
    st.markdown("<div class='section-title'>Full Performance Summary</div>", unsafe_allow_html=True)

    summary_df = pd.DataFrame({
        "Metric":         ["Total Return (%)", "Annualized Volatility (%)", "Sharpe Ratio", "vs. S&P 500 (%)"],
        "Your Portfolio": [f"{total_return:.2f}%", f"{port_vol_annual:.1f}%", f"{sharpe_ratio:.2f}", f"{outperformance:+.2f}%"],
        "S&P 500 (SPY)":  [f"{benchmark_return:.2f}%", f"{spy_vol_annual:.1f}%", "—", "—"],
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown("<div class='section-title'>Individual Stock Detail</div>", unsafe_allow_html=True)

    detail_df = pd.DataFrame({
        "Ticker":         portfolio_tickers,
        "Weight":         [f"{w:.0%}" for w in weights],
        "1-Year Return":  [f"{r:.2f}%" for r in stock_returns],
        "vs. Benchmark":  [f"{r - benchmark_return:+.2f}%" for r in stock_returns],
    })
    st.dataframe(detail_df, use_container_width=True, hide_index=True)
