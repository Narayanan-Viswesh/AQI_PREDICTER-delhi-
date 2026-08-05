import streamlit as st
import pandas as pd
import joblib
from datetime import timedelta

from preprocessing import load_and_preprocess
from feature_engineering import engineer_features

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌫️",
    layout="centered"
)

# --------------------------------------------------
# AQI Category Helper
# --------------------------------------------------
def aqi_category(aqi):
    if aqi <= 50:
        return "Good 🟢"
    elif aqi <= 100:
        return "Satisfactory 🟡"
    elif aqi <= 200:
        return "Moderate 🟠"
    elif aqi <= 300:
        return "Poor 🔴"
    elif aqi <= 400:
        return "Very Poor 🟣"
    else:
        return "Severe ⚫"

# --------------------------------------------------
# Load Model & Data (Cached)
# --------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

@st.cache_data
def load_data():
    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    df = engineer_features(df, date_col)
    return df, date_col

model, scaler = load_model()
df, date_col = load_data()

# --------------------------------------------------
# FAST Future AQI Prediction (UI Optimized)
# --------------------------------------------------
def fast_future_predict(target_date):
    """
    Predict AQI for future dates using historical monthly averages.
    Fast and suitable for Streamlit UI.
    """

    month = target_date.month
    year = target_date.year

    # Filter historical data for same month
    monthly_data = df[df["month"] == month]

    if monthly_data.empty:
        raise ValueError("Insufficient historical data for this month")

    # Use mean of numeric features
    base_row = monthly_data.mean(numeric_only=True).to_frame().T

    # Update time-based features
    base_row["day"] = target_date.day
    base_row["month"] = month
    base_row["year"] = year
    base_row["day_of_week"] = target_date.dayofweek
    base_row["is_weekend"] = 1 if target_date.dayofweek >= 5 else 0

    X = base_row.drop(columns=["AQI"], errors="ignore")
    X = X.select_dtypes(include=["number"])

    X_scaled = scaler.transform(X)
    pred_aqi = model.predict(X_scaled)[0]

    return pred_aqi

# --------------------------------------------------
# UI
# --------------------------------------------------
st.title("🌫️ Air Quality Index (AQI) Predictor")

st.markdown(
    """
    This application predicts **Air Quality Index (AQI)** using a  
    **machine learning time-series model** trained on historical data.

    - Historical dates → exact prediction  
    - Future dates (till 2026) → trend-based forecast  
    """
)

st.subheader("📅 Select Prediction Mode")

mode = st.radio(
    "Choose prediction type:",
    ["Historical Date", "Future Date (Till 2026)"]
)

# --------------------------------------------------
# Historical AQI Prediction
# --------------------------------------------------
if mode == "Historical Date":
    available_dates = df[date_col].dt.date.unique()

    selected_date = st.date_input(
        "Select a historical date",
        min_value=min(available_dates),
        max_value=max(available_dates)
    )

    if st.button("🔍 Predict AQI"):
        selected_date = pd.to_datetime(selected_date)

        row = df[df[date_col] == selected_date]

        if row.empty:
            st.error("❌ Selected date not available in dataset.")
        else:
            X = row.drop(columns=["AQI", date_col])
            X = X.select_dtypes(include=["number"])
            X_scaled = scaler.transform(X)

            prediction = model.predict(X_scaled)[0]

            st.success(f"### 🌍 Predicted AQI: **{prediction:.2f}**")
            st.info(f"### 🏷️ AQI Category: **{aqi_category(prediction)}**")

# --------------------------------------------------
# Future AQI Prediction (FAST)
# --------------------------------------------------
else:
    future_date = st.date_input(
        "Select a future date (up to 2026)",
        min_value=df[date_col].max().date() + timedelta(days=1),
        max_value=pd.to_datetime("2026-12-31").date()
    )

    if st.button("🚀 Predict Future AQI"):
        future_date = pd.to_datetime(future_date)

        predicted_aqi = fast_future_predict(future_date)

        st.success(
            f"### 🌍 Predicted AQI for {future_date.date()}: **{predicted_aqi:.2f}**"
        )
        st.info(f"### 🏷️ AQI Category: **{aqi_category(predicted_aqi)}**")

        st.warning(
            "⚠️ Future AQI predictions are based on historical monthly trends and "
            "rolling averages. Actual AQI may vary due to environmental, policy, "
            "and climate changes."
        )

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning & Streamlit")
