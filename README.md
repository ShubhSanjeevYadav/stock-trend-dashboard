# 📈 Stock Portfolio & Trend Prediction Dashboard

An interactive Streamlit dashboard that fetches historical NSE stock data, performs technical analysis, studies how stocks in a basket move together, and predicts the next-day closing price using machine learning.

> **Disclaimer:** This is an educational project. It is not financial advice.

## Project Overview

The app pulls 1–5 years of daily OHLCV data from Yahoo Finance, cleans it with Pandas, and turns it into charts and insights: moving-average trends, a correlation heatmap across a basket of stocks, and a comparison of two ML models (Linear Regression vs. Random Forest) predicting the next trading day's closing price.

## Features

- **Sidebar controls:** choose from 6 NSE stocks or type any custom ticker; select a 1y / 3y / 5y period.
- **Automated data pipeline:** `yfinance` download wrapped in `@st.cache_data`, with missing values dropped.
- **Summary table:** recent OHLCV rows plus daily percentage returns.
- **Technical analysis:** 20-day and 50-day Simple Moving Averages plotted against the closing price (Matplotlib).
- **Portfolio correlation:** Seaborn heatmap of daily-return correlations across the NSE basket.
- **ML price prediction:** Linear Regression and Random Forest trained on Close, 20 SMA, 50 SMA and Daily Return, with MAE and R² shown side by side and an Actual vs. Predicted plot.
- **Time-aware evaluation:** chronological 80/20 train-test split (no shuffling, so no future data leaks into training).

## Dashboard Previews

### Moving Average Crossover (20-Day & 50-Day SMA)
![SMA Crossover](assets/sma_crossover.png)

### NSE Basket Return Correlation Heatmap
![Correlation Heatmap](assets/correlation_heatmap.png)

### Next-Day Close Price Prediction (Linear Regression vs. Random Forest)
![Price Prediction](assets/price_prediction.png)

## Tech Stack

Python · Pandas · NumPy · yfinance · Scikit-Learn · Matplotlib · Seaborn · Streamlit

## Local Setup

```bash
# 1. Clone or download this project, then enter the folder
cd stock-dashboard

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

## Project Structure

```
├── app.py              # entire Streamlit application
├── requirements.txt    # Python dependencies
└── README.md
```

## Notes & Limitations

- Data comes from Yahoo Finance via `yfinance` and needs an internet connection.
- NSE tickers end in `.NS` (e.g. `WIPRO.NS`).
- In October 2025 Tata Motors split into two listed companies. The passenger-vehicle business now trades as `TMPV.NS`, while `TATAMOTORS.NS` is the commercial-vehicle business with a shorter history. The app skips any basket stock with too little data when drawing the heatmap.
- The models use only price-based features, so they are a learning exercise rather than a trading system. Random Forests also cannot predict prices outside the range they saw in training, which can hurt accuracy on strongly trending stocks.
