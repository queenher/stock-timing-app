import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Timing", layout="wide")
st.title("📈 Stock Timing App (Short + Long Term)")

# -----------------------------
# Utilities
# -----------------------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["RSI14"] = rsi(df["Close"], 14)

    # Bollinger Bands
    df["BB_MID"] = df["Close"].rolling(20).mean()
    df["BB_STD"] = df["Close"].rolling(20).std()
    df["BB_UP"]  = df["BB_MID"] + 2 * df["BB_STD"]
    df["BB_LOW"] = df["BB_MID"] - 2 * df["BB_STD"]

    # Returns & annualized volatility estimate
    df["RET"] = df["Close"].pct_change()
    df["VOL20"] = df["RET"].rolling(20).std() * np.sqrt(252)

    # ATR-ish proxy (simple true range rolling mean) for stops
    high_low = (df["High"] - df["Low"]).abs()
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    return df

@st.cache_data(ttl=3600)
def load_data(ticker: str, period: str):
    return yf.download(ticker, period=period, auto_adjust=True, progress=False)

def horizon_params(horizon: str):
    """
    Adjust thresholds based on horizon.
    Short-term: more sensitive, prefers mean reversion entries (RSI/Bollinger).
    Long-term: more trend-focused (SMA200, momentum confirmation).
    """
    if horizon == "Short-term (weeks–months)":
        return {
            "buy_score": 72,
            "sell_score": 40,
            "rsi_low_good": 35,
            "rsi_high_bad": 70,
            "vol_floor": 0.12,
            "vol_ceiling": 0.70,
        }
    else:  # Long-term
        return {
            "buy_score": 68,
            "sell_score": 42,
            "rsi_low_good": 40,
            "rsi_high_bad": 75,
            "vol_floor": 0.10,
            "vol_ceiling": 0.55,
        }

def strategy_weights(strategy: str, horizon: str):
    """
    Weights for score composition.
    Trend-following: heavy on trend filter + momentum confirmation.
    Dip-buying: heavy on mean reversion.
    Balanced: mix.
    """
    if strategy == "Trend-following":
        w = {"trend": 0.55, "rsi": 0.15, "bb": 0.10, "vol": 0.20}
    elif strategy == "Dip-buying":
        w = {"trend": 0.25, "rsi": 0.35, "bb": 0.25, "vol": 0.15}
    else:  # Balanced
        w = {"trend": 0.40, "rsi": 0.25, "bb": 0.20, "vol": 0.15}

    # Slight horizon tweak: long-term leans trendier
    if horizon == "Long-term (1–3 years)":
        w["trend"] = min(0.65, w["trend"] + 0.08)
        w["rsi"] = max(0.05, w["rsi"] - 0.04)
        w["bb"] = max(0.05, w["bb"] - 0.04)
        # renormalize
        s = sum(w.values())
        for k in w:
            w[k] /= s

    return w

def compute_score(row, risk_level: str, strategy: str, horizon: str) -> float:
    hp = horizon_params(horizon)
    w = strategy_weights(strategy, horizon)

    # Trend component: above SMA200 (long) or above SMA50 (short) helps
    if horizon == "Short-term (weeks–months)":
        trend_ref = row["SMA50"]
    else:
        trend_ref = row["SMA200"]
    trend = 1.0 if (pd.notna(trend_ref) and row["Close"] > trend_ref) else 0.0

    # RSI component: map RSI into 0..1
    r = row["RSI14"]
    if pd.isna(r):
        rsi_score = 0.0
    else:
        # lower RSI is "better entry", with a soft clamp
        rsi_score = np.clip((hp["rsi_high_bad"] - r) / (hp["rsi_high_bad"] - 20), 0, 1)

    # Bollinger position: closer to lower band is better for entry
    if pd.notna(row["BB_LOW"]) and pd.notna(row["BB_UP"]) and row["BB_UP"] > row["BB_LOW"]:
        pos = (row["Close"] - row["BB_LOW"]) / (row["BB_UP"] - row["BB_LOW"])  # 0..1
        bb_score = np.clip(1 - pos, 0, 1)
    else:
        bb_score = 0.0

    # Volatility penalty: normalize and penalize more for lower risk tolerance
    vol = row["VOL20"]
    if pd.isna(vol):
        vol_norm = 0.5
    else:
        vol_norm = np.clip((vol - hp["vol_floor"]) / (hp["vol_ceiling"] - hp["vol_floor"]), 0, 1)

    penalty_strength = {"low": 1.0, "medium": 0.6, "high": 0.3}[risk_level]
    vol_component = 1 - (vol_norm * penalty_strength)  # higher is better

    score = (
        w["trend"] * trend +
        w["rsi"]   * rsi_score +
        w["bb"]    * bb_score +
        w["vol"]   * vol_component
    )
    return float(np.clip(score, 0, 1) * 100)

def classify_zone(score: float):
    if score >= 70:
        return "✅ Buy Zone"
    if score >= 45:
        return "➖ Neutral"
    return "⚠️ Risky"

def risk_sizing(close: float, atr: float, equity: float, risk_pct: float, stop_atr_mult: float):
    """
    Simple position sizing:
    - Suggested stop distance = ATR * stop_atr_mult
    - $ risk per share = stop_distance
    - $ risk budget = equity * risk_pct
    - shares = risk_budget / risk_per_share
    """
    if any(pd.isna(x) for x in [close, atr]) or atr <= 0 or equity <= 0:
        return None

    stop_dist = atr * stop_atr_mult
    risk_budget = equity * risk_pct
    shares = risk_budget / stop_dist
    position_value = shares * close

    stop_price = close - stop_dist
    return {
        "stop_dist": stop_dist,
        "stop_price": stop_price,
        "shares": shares,
        "position_value": position_value
    }

def simple_backtest(df: pd.DataFrame, risk_level: str, strategy: str, horizon: str):
    hp = horizon_params(horizon)
    df = df.dropna().copy()
    df["Score"] = df.apply(lambda r: compute_score(r, risk_level, strategy, horizon), axis=1)

    in_pos = False
    entry_price = 0.0
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    trades = 0

    for i in range(len(df)):
        row = df.iloc[i]
        price = row["Close"]

        buy_signal = row["Score"] >= hp["buy_score"]
        # sell if score weakens OR trend breaks
        if horizon == "Short-term (weeks–months)":
            trend_break = price < row["SMA50"]
        else:
            trend_break = price < row["SMA200"]

        sell_signal = (row["Score"] <= hp["sell_score"]) or trend_break

        if (not in_pos) and buy_signal:
            in_pos = True
            entry_price = price
            trades += 1
        elif in_pos and sell_signal:
            in_pos = False
            equity *= price / entry_price

        mtm = equity * (price / entry_price) if in_pos else equity
        peak = max(peak, mtm)
        dd = (peak - mtm) / peak
        max_dd = max(max_dd, dd)

    if in_pos:
        equity *= df["Close"].iloc[-1] / entry_price

    total_return = equity - 1
    years = (df.index[-1] - df.index[0]).days / 365.25
    cagr = (equity ** (1/years) - 1) if years > 0 else np.nan

    return {"total_return": total_return, "cagr": cagr, "max_dd": max_dd, "trades": trades, "df": df}

# -----------------------------
# UI
# -----------------------------
with st.sidebar:
    st.header("Controls")
    horizon = st.selectbox("Entry horizon", ["Short-term (weeks–months)", "Long-term (1–3 years)"], index=0)
    strategy = st.selectbox("Strategy", ["Balanced", "Dip-buying", "Trend-following"], index=0)
    risk = st.selectbox("Risk tolerance", ["low", "medium", "high"], index=1)

    st.divider()
    st.subheader("Watchlist dashboard")
    wl_default = "AAPL, MSFT, NVDA, AMZN, TSLA, META"
    watchlist_text = st.text_area("Tickers (comma-separated)", value=wl_default, height=70)

    st.divider()
    st.subheader("Risk controls")
    equity = st.number_input("Account size ($)", min_value=0.0, value=5000.0, step=100.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1) / 100.0
    stop_mult = st.slider("Stop distance (ATR multiple)", min_value=0.5, max_value=4.0, value=2.0, step=0.5)

colA, colB = st.columns([1, 1])
ticker = colA.text_input("Analyze one ticker", value="AAPL")
history_window = colB.selectbox("History window (for backtest)", ["2y", "5y", "10y"], index=1)

run = st.button("Analyze", type="primary")

# -----------------------------
# Watchlist: "best entries today"
# -----------------------------
tickers = [t.strip().upper() for t in watchlist_text.split(",") if t.strip()]
if tickers:
    st.subheader("📋 Watchlist: Best entries today (ranked)")
    rows = []
    for t in tickers[:25]:  # guardrail
        try:
            data = load_data(t, "1y" if horizon == "Short-term (weeks–months)" else "5y")
            if data is None or data.empty:
                continue
            df = indicators(data)
            latest = df.dropna().iloc[-1]
            score = compute_score(latest, risk, strategy, horizon)
            zone = classify_zone(score)
            rows.append({
                "Ticker": t,
                "Score": round(score, 1),
                "Zone": zone,
                "Close": float(latest["Close"]),
                "Vol(ann.)": float(latest["VOL20"]) if pd.notna(latest["VOL20"]) else np.nan,
                "RSI14": float(latest["RSI14"]) if pd.notna(latest["RSI14"]) else np.nan
            })
        except Exception:
            continue

    if rows:
        wl_df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
        st.dataframe(wl_df, use_container_width=True, hide_index=True)
    else:
        st.info("No watchlist results yet (some tickers may have missing data).")

# -----------------------------
# Single ticker analysis
# -----------------------------
if run:
    data = load_data(ticker.upper(), history_window)
    if data is None or data.empty:
        st.error("No data found. Check the ticker.")
        st.stop()

    df = indicators(data).dropna()
    if df.empty:
        st.error("Not enough data to compute indicators for that ticker/time window.")
        st.stop()

    latest = df.iloc[-1]
    score = compute_score(latest, risk, strategy, horizon)
    zone = classify_zone(score)

    st.subheader(f"{ticker.upper()} timing score: {score:.1f}/100  →  {zone}")

    # Backtest
    bt = simple_backtest(indicators(data), risk, strategy, horizon)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Return (strategy)", f"{bt['total_return']*100:.1f}%")
    m2.metric("CAGR", f"{bt['cagr']*100:.1f}%")
    m3.metric("Max Drawdown", f"{bt['max_dd']*100:.1f}%")
    m4.metric("Trades", f"{bt['trades']}")

    # Risk controls: suggested position sizing + stop/target ideas
    sizing = risk_sizing(
        close=float(latest["Close"]),
        atr=float(latest["ATR14"]) if pd.notna(latest["ATR14"]) else np.nan,
        equity=float(equity),
        risk_pct=float(risk_pct),
        stop_atr_mult=float(stop_mult)
    )

    st.markdown("### 🛡️ Risk controls (suggestions)")
    if sizing is None:
        st.info("Sizing not available (ATR missing or invalid account size).")
    else:
        stop_price = sizing["stop_price"]
        stop_dist = sizing["stop_dist"]
        shares = sizing["shares"]
        pos_val = sizing["position_value"]

        # Simple take profit suggestion (R multiple)
        take_profit_price = float(latest["Close"]) + (stop_dist * 2)  # 2R target

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Suggested stop", f"${stop_price:,.2f}")
        c2.metric("Suggested shares", f"{shares:,.0f}")
        c3.metric("Position value", f"${pos_val:,.0f}")
        c4.metric("2R target", f"${take_profit_price:,.2f}")

        st.caption("Sizing uses: risk budget = account_size × risk%, risk/share = ATR × stop multiple. This is educational, not financial advice.")

    # Chart
    st.markdown("### 📊 Chart")
    plot_df = bt["df"].copy()

    fig = plt.figure()
    plt.plot(plot_df.index, plot_df["Close"], label="Close")
    plt.plot(plot_df.index, plot_df["SMA20"], label="SMA20")
    plt.plot(plot_df.index, plot_df["SMA50"], label="SMA50")
    plt.plot(plot_df.index, plot_df["SMA200"], label="SMA200")
    plt.plot(plot_df.index, plot_df["BB_UP"], label="BB Upper", linestyle="--")
    plt.plot(plot_df.index, plot_df["BB_LOW"], label="BB Lower", linestyle="--")
    plt.legend()
    plt.title(f"{ticker.upper()} — Price + Indicators")
    st.pyplot(fig)

    st.caption("Not financial advice. This app provides rules-based signals + historical backtests, not guaranteed outcomes.")