import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from datetime import datetime

st.set_page_config(page_title="Portfolio Optimizer", layout="wide")

st.title("📈 Python Portfolio Builder & Optimizer")
st.write("Add stock tickers, assign or auto-optimize weights (max Sharpe). Uses historical prices from Yahoo Finance via `yfinance`.")

# ---------------------- Helper functions ----------------------
@st.cache_data
def fetch_prices(tickers, period="1y", interval="1d"):
    """Fetch adjusted close prices for given tickers."""
    import yfinance as yf
    data = yf.download(tickers, period=period, interval=interval, auto_adjust=False)
    # Case 1: If "Adj Close" exists, use it
    if "Adj Close" in data.columns:
        df = data["Adj Close"]

    # Case 2: For multi-ticker MultiIndex
    elif ("Adj Close", tickers[0]) in data.columns:
        df = data["Adj Close"]

    # Case 3: Fallback to "Close" if "Adj Close" not available
    else:
        df = data["Close"]

    return df.dropna()


def calc_returns_cov(prices, freq=252):
    """Compute annualized mean returns and covariance matrix from price series."""
    daily_ret = prices.pct_change().dropna()
    mean_daily = daily_ret.mean()
    cov_daily = daily_ret.cov()
    mean_ann = mean_daily * freq
    cov_ann = cov_daily * freq
    return mean_ann, cov_ann, daily_ret


def portfolio_performance(weights, mean_returns, cov_matrix, rf=0.0):
    """Return (volatility, returns, sharpe) for given weights."""
    returns = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (returns - rf) / vol if vol != 0 else 0.0
    return vol, returns, sharpe


def neg_sharpe(weights, mean_returns, cov_matrix, rf=0.0):
    _, _, sharpe = portfolio_performance(weights, mean_returns, cov_matrix, rf)
    return -sharpe


def minimize_volatility(weights, mean_returns, cov_matrix):
    vol, _, _ = portfolio_performance(weights, mean_returns, cov_matrix)
    return vol


def optimize_max_sharpe(mean_returns, cov_matrix, rf=0.0, bounds=None):
    n = len(mean_returns)
    init_guess = np.repeat(1/n, n)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    if bounds is None:
        bounds = tuple((0, 1) for _ in range(n))

    result = minimize(fun=neg_sharpe,
                      x0=init_guess,
                      args=(mean_returns, cov_matrix, rf),
                      method='SLSQP',
                      bounds=bounds,
                      constraints=constraints)
    return result


def optimize_min_vol(mean_returns, cov_matrix, bounds=None):
    n = len(mean_returns)
    init_guess = np.repeat(1/n, n)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    if bounds is None:
        bounds = tuple((0, 1) for _ in range(n))

    result = minimize(fun=minimize_volatility,
                      x0=init_guess,
                      args=(mean_returns, cov_matrix),
                      method='SLSQP',
                      bounds=bounds,
                      constraints=constraints)
    return result

# ---------------------- Sidebar inputs ----------------------
with st.sidebar:
    st.header("Inputs")
    tickers_input = st.text_input("Tickers (comma separated)", value="AAPL,MSFT,GOOG,AMZN,TSLA")
    period = st.selectbox("Historical period", options=["6mo", "1y", "2y", "5y"], index=1)
    rf = st.number_input("Risk-free rate (annual, in decimal)", min_value=0.0, max_value=1.0, value=0.03, step=0.005)
    allocation_mode = st.radio("Allocation mode", options=["Manual", "Optimize (Max Sharpe)", "Optimize (Min Volatility)"], index=1)
    allow_short = st.checkbox("Allow short positions (weights can be negative)", value=False)
    submit = st.button("Load & Run")

if not submit:
    st.info("Enter tickers and click 'Load & Run' in the sidebar to start.")
    st.stop()

# ---------------------- Main flow ----------------------
# Parse tickers
tickers = [t.strip().upper() for t in tickers_input.split(',') if t.strip()]
if len(tickers) == 0:
    st.error("Please enter at least one ticker.")
    st.stop()

st.write(f"**Tickers:** {', '.join(tickers)}")
# Fetch prices
with st.spinner("Fetching historical prices..."):
    prices = fetch_prices(tickers, period=period)

st.subheader("Price chart (Adj Close)")
st.line_chart(prices)

mean_ann, cov_ann, daily_ret = calc_returns_cov(prices)

st.subheader("Summary statistics")
col1, col2 = st.columns(2)
with col1:
    st.metric("Start Date", str(prices.index.min().date()))
    st.metric("End Date", str(prices.index.max().date()))
    st.write("Annualized expected returns:")
    st.write(mean_ann.sort_values(ascending=False).to_frame('Expected Return'))
with col2:
    st.write("Annualized covariance matrix:")
    st.write(cov_ann)

n = len(tickers)
# Bounds
if allow_short:
    bounds = tuple((-1, 1) for _ in range(n))
else:
    bounds = tuple((0, 1) for _ in range(n))

if allocation_mode == "Manual":
    st.subheader("Manual weight assignment")
    manual_weights = []
    st.write("Use sliders to set weights (they will be normalized to sum to 1).")
    cols = st.columns(min(5, n))
    for i, t in enumerate(tickers):
        with cols[i % len(cols)]:
            w = st.slider(f"{t}", min_value=-1.0 if allow_short else 0.0, max_value=1.0, value=float(1.0/n), step=0.01)
            manual_weights.append(w)
    w_raw = np.array(manual_weights)
    if w_raw.sum() == 0:
        st.warning("All weights sum to zero — normalizing to equal weight.")
        weights = np.repeat(1/n, n)
    else:
        weights = w_raw / w_raw.sum()
    st.write(pd.DataFrame({'Ticker': tickers, 'Weight': weights}).set_index('Ticker'))
else:
    st.subheader("Optimization")
    if allocation_mode == "Optimize (Max Sharpe)":
        result = optimize_max_sharpe(mean_ann.values, cov_ann.values, rf=rf, bounds=bounds)
    else:
        result = optimize_min_vol(mean_ann.values, cov_ann.values, bounds=bounds)

    if not result.success:
        st.error(f"Optimization failed: {result.message}")
        weights = np.repeat(1/n, n)
    else:
        weights = result.x

# Display performance
vol, ret, sharpe = portfolio_performance(weights, mean_ann.values, cov_ann.values, rf=rf)
st.subheader("Optimized Portfolio")
st.write(pd.DataFrame({'Ticker': tickers, 'Weight': weights}).set_index('Ticker'))
st.write(f"Expected annual return: {ret:.2%}")
st.write(f"Annual volatility: {vol:.2%}")
st.write(f"Sharpe ratio: {sharpe:.2f}")

# Allocation pie
st.subheader("Allocation")
fig1, ax1 = plt.subplots()
ax1.pie(weights, labels=tickers, autopct='%1.1f%%', startangle=90)
ax1.axis('equal')
st.pyplot(fig1)

# Simulate portfolio cumulative returns
st.subheader("Portfolio Cumulative Return vs Components")
portfolio_daily = (daily_ret @ weights)
cum_port = (1 + portfolio_daily).cumprod()
cum_assets = (1 + daily_ret).cumprod()

plot_df = pd.DataFrame(cum_assets)
plot_df['Portfolio'] = cum_port
st.line_chart(plot_df)

# Download weights
st.subheader("Export")
weights_df = pd.DataFrame({'Ticker': tickers, 'Weight': weights})
csv = weights_df.to_csv(index=False)
st.download_button(label="Download weights as CSV", data=csv, file_name='portfolio_weights.csv', mime='text/csv')

st.info("Notes: This app uses historical returns which are not guarantees of future performance. Use risk-free rate appropriate for your currency and horizon.")

# Footer
st.markdown("---")
st.markdown("**How to run:**\n1. Save this file as `streamlit_portfolio_optimizer.py`.\n2. Install dependencies: `pip install streamlit yfinance numpy pandas scipy matplotlib`.\n3. Run: `streamlit run streamlit_portfolio_optimizer.py`. ")
st.markdown("**Features:** manual weights, max-Sharpe optimization, min-volatility optimization, allow shorting toggle, CSV export.")
