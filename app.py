import streamlit as st

from sales_forecasting import (
    load_data,
    aggregate_data,
    preprocess_data,
    train_prophet_model,
    train_regression_model,
    calculate_metrics,
    plot_prophet_forecast,
    plot_regression,
    export_forecast,
    export_full_powerbi_data
)

# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="AI Sales Forecasting Dashboard",
    layout="wide"
)

st.title("📊 AI-Powered Sales Forecasting Dashboard")


# -------------------------------------------------
# Caching for Performance
# -------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare_data(file, freq):
    df = load_data(file)
    if freq != "Daily":
        df = aggregate_data(df, freq)
    df = preprocess_data(df)
    return df


@st.cache_resource(show_spinner=True)
def train_model(df, forecast_days):
    return train_prophet_model(df, forecast_days)


# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Retail Sales CSV",
    type=["csv"]
)

if uploaded_file is not None:

    # -------------------------------------------------
    # Data Frequency Selection
    # -------------------------------------------------
    freq = st.selectbox(
        "Select Data Frequency",
        ["Daily", "Weekly", "Monthly"]
    )

    df = load_and_prepare_data(uploaded_file, freq)

    # -------------------------------------------------
    # Data Preview
    # -------------------------------------------------
    st.subheader("📁 Historical Sales Data")
    st.dataframe(df.head())

    # -------------------------------------------------
    # Forecast Horizon
    # -------------------------------------------------
    forecast_days = st.slider(
        "Forecast Horizon (Days)",
        min_value=7,
        max_value=180,
        value=30
    )

    # -------------------------------------------------
    # Prophet Forecast
    # -------------------------------------------------
    model, forecast = train_model(df, forecast_days)

    st.subheader("🔮 Prophet Forecast")
    st.pyplot(plot_prophet_forecast(model, forecast))

    # -------------------------------------------------
    # Regression Baseline
    # -------------------------------------------------
    df_reg, reg_model = train_regression_model(df)

    st.subheader("📉 Linear Regression Baseline")
    st.pyplot(plot_regression(df_reg))

    # -------------------------------------------------
    # Evaluation Metrics
    # -------------------------------------------------
    mae, rmse = calculate_metrics(
        df_reg['sales'],
        df_reg['regression_pred']
    )

    st.subheader("📐 Evaluation Metrics (Regression)")
    col1, col2 = st.columns(2)
    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")

    # -------------------------------------------------
    # Power BI Export Section
    # -------------------------------------------------
    st.subheader("📊 Power BI Export")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("⬇ Export Forecast Only"):
            filename = export_forecast(forecast)
            st.success(f"Forecast exported as `{filename}`")

    with col2:
        if st.button("⬇ Export Actual + Forecast"):
            filename = export_full_powerbi_data(df, forecast)
            st.success(f"Power BI file exported as `{filename}`")

else:
    st.info("⬆ Please upload a retail sales CSV file to begin.")
