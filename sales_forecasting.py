import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

from prophet import Prophet
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Silence noisy Stan logs (optional but professional)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

# =====================================================
# DATA LOADING & CLEANING
# =====================================================

def load_data(file):
    """
    Load CSV data and create standardized 'date' and 'sales' columns.
    Works with most small Kaggle retail datasets.
    """
    df = pd.read_csv(file)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    # -------- DATE COLUMN --------
    date_candidates = [
        'date', 'order date', 'order_date',
        'invoice date', 'invoicedate'
    ]

    for col in date_candidates:
        if col in df.columns:
            df['date'] = pd.to_datetime(df[col], dayfirst=True)
            break
    else:
        raise ValueError("No date column found in dataset")

    # -------- SALES COLUMN --------
    if 'sales' in df.columns:
        df['sales'] = df['sales']

    elif 'revenue' in df.columns:
        df['sales'] = df['revenue']

    elif 'amount' in df.columns:
        df['sales'] = df['amount']

    elif 'quantity' in df.columns and 'unitprice' in df.columns:
        df['sales'] = df['quantity'] * df['unitprice']

    elif 'quantity' in df.columns and 'price' in df.columns:
        df['sales'] = df['quantity'] * df['price']

    elif 'quantity' in df.columns:
        # Proxy sales if no monetary value exists
        df['sales'] = df['quantity']

    else:
        # Last fallback: count transactions
        df['sales'] = 1

    df = df[['date', 'sales']]
    return df


# =====================================================
# AGGREGATION
# =====================================================

def aggregate_data(df, freq):
    """
    Aggregate data by Daily / Weekly / Monthly frequency.
    """
    df = df.set_index('date')

    if freq == "Weekly":
        df = df.resample('W').sum()
    elif freq == "Monthly":
        df = df.resample('M').sum()

    df = df.reset_index()
    return df


# =====================================================
# PREPROCESSING
# =====================================================

def preprocess_data(df):
    """
    Sort data and remove missing values.
    """
    df = df.sort_values('date')
    df = df.dropna()
    return df


# =====================================================
# PROPHET FORECASTING (STABLE)
# =====================================================

def train_prophet_model(df, forecast_days):
    """
    Train Prophet model and generate future forecast.
    Uses Newton optimizer for Windows stability.
    """
    prophet_df = df.rename(columns={'date': 'ds', 'sales': 'y'})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    # Force stable optimizer
    model.fit(prophet_df, algorithm="Newton")

    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)

    return model, forecast


# =====================================================
# REGRESSION BASELINE
# =====================================================

def train_regression_model(df):
    """
    Train a simple linear regression baseline.
    """
    df = df.copy()
    df['t'] = np.arange(len(df))

    X = df[['t']]
    y = df['sales']

    model = LinearRegression()
    model.fit(X, y)

    df['regression_pred'] = model.predict(X)
    return df, model


# =====================================================
# EVALUATION METRICS
# =====================================================

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = mse ** 0.5
    return mae, rmse



# =====================================================
# VISUALIZATION
# =====================================================

def plot_prophet_forecast(model, forecast):
    """
    Plot Prophet forecast using Matplotlib.
    """
    fig = model.plot(forecast)
    plt.title("Sales Forecast (Prophet)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    return fig


def plot_regression(df):
    """
    Plot regression baseline vs actual sales.
    """
    fig, ax = plt.subplots()
    ax.plot(df['date'], df['sales'], label="Actual")
    ax.plot(df['date'], df['regression_pred'], label="Regression")
    ax.legend()
    ax.set_title("Linear Regression Baseline")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    return fig


# =====================================================
# POWER BI EXPORTS
# =====================================================

def export_forecast(forecast, filename="forecast_powerbi.csv"):
    """
    Export forecast-only data for Power BI.
    """
    export_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    export_df.columns = ['date', 'forecast', 'lower_bound', 'upper_bound']
    export_df.to_csv(filename, index=False)
    return filename


def export_full_powerbi_data(df, forecast, filename="sales_powerbi_full.csv"):
    """
    Export actual + forecast data for Power BI comparison.
    """
    # Actual data
    actual_df = df.copy()
    actual_df['type'] = 'Actual'
    actual_df.rename(columns={'sales': 'value'}, inplace=True)

    # Forecast data
    forecast_df = forecast[['ds', 'yhat']].copy()
    forecast_df.rename(columns={'ds': 'date', 'yhat': 'value'}, inplace=True)
    forecast_df['type'] = 'Forecast'

    # Combine
    final_df = pd.concat(
        [
            actual_df[['date', 'value', 'type']],
            forecast_df[['date', 'value', 'type']]
        ],
        ignore_index=True
    )

    final_df.to_csv(filename, index=False)
    return filename
