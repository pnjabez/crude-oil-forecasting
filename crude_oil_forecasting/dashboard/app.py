import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import time

st.set_page_config(
    page_title="Crude Oil Forecast Dashboard",
    layout="wide"
)

st.title("🛢️ Crude Oil Forecast Dashboard")

# -------------------------
# MODEL SELECTION
# -------------------------
model_choice = st.selectbox(
    "Select Model",
    ["hgb", "xgb"]
)

# -------------------------
# API CALL FUNCTION
# -------------------------
def get_prediction(model):
    response = requests.get(
        f"http://127.0.0.1:8000/predict?model={model}"
    )
    return response.json()

# -------------------------
# FORECAST SECTION
# -------------------------
try:
    with st.spinner("Fetching latest forecast..."):
        data = get_prediction(model_choice)

    forecast = data["forecast"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Next Day Forecast", f"${forecast}")
    col2.metric("Model", data["model"])
    col3.metric("Horizon", data["horizon"])

    # Refresh button
    if st.button("🔄 Refresh Forecast"):
        data = get_prediction(model_choice)
        st.success(f"New Forecast: ${data['forecast']}")

except Exception as e:
    st.error(f"API Error: {e}")

st.divider()

# -------------------------
# HISTORICAL PRICE DATA
# -------------------------
df = pd.read_csv("data/raw/brent_daily.csv")
df["Date"] = pd.to_datetime(df["Date"])

fig = px.line(
    df,
    x="Date",
    y="Close",
    title="Brent Crude Historical Prices"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------------
# MODEL METRICS
# -------------------------
st.subheader("⚖️ Model Performance Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("HistGradientBoosting MAE", "1.43")
col2.metric("XGBoost MAE", "1.45")
col3.metric("R² Score", "0.9602")

st.divider()

# -------------------------
# LIVE PREDICTION ANALYTICS (UPGRADED)
# -------------------------
st.subheader("📊 Live Prediction Analytics")

try:
    history = pd.read_csv("data/predictions.csv")

    history["timestamp"] = pd.to_datetime(history["timestamp"])

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", len(history))
    col2.metric("Latest Forecast", history["forecast"].iloc[-1])
    col3.metric("Models Used", history["model"].nunique())

    st.dataframe(history.tail(20))

    # Trend Chart
    fig2 = px.line(
        history,
        x="timestamp",
        y="forecast",
        color="model",
        title="📈 Live Forecast Trend"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Model distribution
    fig3 = px.pie(
        history,
        names="model",
        title="⚖️ Model Usage Distribution"
    )

    st.plotly_chart(fig3)

except Exception:
    st.warning("No prediction history found yet. Call API first.")

# -------------------------
# AUTO REFRESH OPTION
# -------------------------
st.divider()

if st.button("🔄 Auto Refresh (5 sec)"):
    for i in range(5):
        time.sleep(1)
        st.rerun()