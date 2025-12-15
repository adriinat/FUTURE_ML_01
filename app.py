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
    export_forecast
)

st.set_page_config(page_title="AI Sales Forecasting Dashboard", layout="wide")
st.title(" AI-Powered Sales Forecasting Dashboard")

uploaded_file = st.file_uploader("Upload Retail Sales CSV", type=["csv"])

if uploaded_file:
    df = load_data(uploaded_file)

    # Aggregation option
    freq = st.selectbox("Select Data Frequency", ["Daily", "Weekly", "Monthly"])
    if freq != "Daily":
        df = aggregate_data(df, freq)

    df = preprocess_data(df)

    st.subheader(" Historical Data")
    st.dataframe(df.head())

    forecast_days = st.slider("Forecast Horizon", 7, 180, 30)

    # Prophet model
    model, forecast = train_prophet_model(df, forecast_days)

    st.subheader(" Prophet Forecast")
    st.pyplot(plot_prophet_forecast(model, forecast))

    # Regression baseline
    df_reg, reg_model = train_regression_model(df)
    st.subheader(" Regression Baseline")
    st.pyplot(plot_regression(df_reg))

    # Evaluation metrics
    mae, rmse = calculate_metrics(df_reg['sales'], df_reg['regression_pred'])

    st.subheader(" Evaluation Metrics (Regression)")
    col1, col2 = st.columns(2)
    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")

    # Export for Power BI
    if st.button("⬇ Export Forecast for Power BI"):
        filename = export_forecast(forecast)
        st.success(f"Forecast exported as {filename}")
