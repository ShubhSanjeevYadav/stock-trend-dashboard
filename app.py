# ---------------------------------------------------------------
# Stock Portfolio & Trend Prediction Dashboard
# Run with:  streamlit run app.py
# ---------------------------------------------------------------
import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Stock Dashboard", layout="wide")
st.title("📈 Stock Portfolio & Trend Prediction Dashboard")

# The default basket of NSE stocks (used for the dropdown AND the heatmap)
DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS",
                   "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]

# ---------------------------------------------------------------
# 1. SIDEBAR CONTROLS
# ---------------------------------------------------------------
st.sidebar.header("Controls")
selected = st.sidebar.selectbox("Select NSE stock", DEFAULT_TICKERS)
custom = st.sidebar.text_input("Or type a custom ticker (e.g. WIPRO.NS)").strip().upper()
period = st.sidebar.selectbox("Period", ["1y", "3y", "5y"], index=1)  # default "3y"

# A custom ticker (if typed) overrides the dropdown choice
ticker = custom if custom else selected
st.subheader(f"Showing: {ticker}  |  Period: {period}")

# ---------------------------------------------------------------
# 2. DATA PIPELINE (cached so Streamlit doesn't re-download on every click)
# ---------------------------------------------------------------
@st.cache_data
def load_data(ticker, period):
    """Download OHLCV data for ONE stock and drop missing rows."""
    df = yf.download(ticker, period=period, auto_adjust=True,
                     progress=False, multi_level_index=False)
    if df.empty:
        return df
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

@st.cache_data
def load_basket(tickers, period):
    """Download closing prices for the whole basket (one column per stock)."""
    prices = yf.download(list(tickers), period=period,
                         auto_adjust=True, progress=False)["Close"]
    # Drop stocks with too little history (e.g. recently re-listed tickers),
    # otherwise dropna() below would cut ALL stocks down to a few rows
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8))
    return prices.dropna()

df = load_data(ticker, period)
if df.empty:
    st.error(f"No data found for '{ticker}'. Check the ticker symbol (NSE tickers end in .NS).")
    st.stop()

# Daily percentage return = (today's close - yesterday's close) / yesterday's close
df["Daily Return"] = df["Close"].pct_change()

st.header("1. Recent Data")
summary = df.tail(10).copy()
summary["Daily Return %"] = (summary["Daily Return"] * 100).round(2)
st.dataframe(summary.drop(columns="Daily Return").round(2), use_container_width=True)

# ---------------------------------------------------------------
# 3. TECHNICAL ANALYSIS: Simple Moving Averages (SMA)
# ---------------------------------------------------------------
# SMA = average closing price over the last N days (smooths out noise)
df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["SMA_50"] = df["Close"].rolling(window=50).mean()

st.header("2. Price with 20-day & 50-day SMA")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df.index, df["Close"], label="Close", color="black", linewidth=1)
ax.plot(df.index, df["SMA_20"], label="20-day SMA", color="orange")
ax.plot(df.index, df["SMA_50"], label="50-day SMA", color="blue")
ax.set_ylabel("Price (INR)")
ax.legend()
st.pyplot(fig)
st.caption("When the 20 SMA crosses ABOVE the 50 SMA it is a bullish crossover; BELOW is bearish.")

# ---------------------------------------------------------------
# 4. PORTFOLIO CORRELATION HEATMAP
# ---------------------------------------------------------------
st.header("3. Correlation of Daily Returns (NSE Basket)")
basket = load_basket(tuple(DEFAULT_TICKERS), period)   # tuple -> hashable for caching
dropped = set(DEFAULT_TICKERS) - set(basket.columns)
if dropped:
    st.warning(f"Skipped (not enough history on Yahoo Finance): {', '.join(dropped)}")
corr = basket.pct_change().dropna().corr()              # correlation of daily returns
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)
st.caption("Values near +1 = stocks move together; near 0 = unrelated. Low correlation means better diversification.")

# ---------------------------------------------------------------
# 5. MACHINE LEARNING: predict NEXT-DAY closing price
# ---------------------------------------------------------------
st.header("4. Next-Day Close Prediction")

features = ["Close", "SMA_20", "SMA_50", "Daily Return"]
ml = df[features].copy()
ml["Target"] = ml["Close"].shift(-1)   # tomorrow's close becomes today's label
ml = ml.dropna()                       # removes rows where SMA / return / target is NaN

if len(ml) < 100:
    st.warning("Not enough data to train the models. Try a longer period.")
    st.stop()

X, y = ml[features], ml["Target"]

# Chronological split (NO shuffling - we must never train on the future)
split = int(len(ml) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
}

predictions = {}
cols = st.columns(2)   # show the two models' scores side by side
for col, (name, model) in zip(cols, models.items()):
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    col.subheader(name)
    col.metric("MAE (avg error, INR)", f"{mean_absolute_error(y_test, predictions[name]):.2f}")
    col.metric("R² Score", f"{r2_score(y_test, predictions[name]):.3f}")

# Plot actual vs predicted prices on the 20% test set
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(y_test.index, y_test, label="Actual", color="black")
for name, pred in predictions.items():
    ax.plot(y_test.index, pred, label=f"{name} (predicted)", linestyle="--")
ax.set_ylabel("Next-day Close (INR)")
ax.legend()
st.pyplot(fig)
st.caption("Educational project only - not financial advice.")
