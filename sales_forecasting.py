import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error



# Data Loading

def load_data(file):
    df = pd.read_csv(file)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    # Handle different date column names
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], dayfirst=True)
    elif 'order date' in df.columns:
        df['date'] = pd.to_datetime(df['order date'])
    elif 'order_date' in df.columns:
        df['date'] = pd.to_datetime(df['order_date'])
    else:
        raise ValueError("No date column found in dataset")

    # Handle sales column
    if 'sales' not in df.columns:
        raise ValueError("No sales column found in dataset")

    # Keep only required columns
    df = df[['date', 'sales']]

    return df




# Aggregation (Daily / Weekly / Monthly)

def aggregate_data(df, freq):
    df = df.set_index('date')

    if freq == "Weekly":
        df = df.resample('W').sum()
    elif freq == "Monthly":
        df = df.resample('M').sum()

    df = df.reset_index()
    return df



# Preprocessing

def preprocess_data(df):
    df = df.sort_values('date')
    df = df.dropna()
    return df



# Prophet Forecasting

def train_prophet_model(df, forecast_days):
    prophet_df = df.rename(columns={'date': 'ds', 'sales': 'y'})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)

    return model, forecast



# Regression Baseline

def train_regression_model(df):
    df = df.copy()
    df['t'] = np.arange(len(df))

    X = df[['t']]
    y = df['sales']

    model = LinearRegression()
    model.fit(X, y)

    df['regression_pred'] = model.predict(X)
    return df, model



# Evaluation Metrics

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    return mae, rmse



# Visualization

def plot_prophet_forecast(model, forecast):
    fig = model.plot(forecast)
    plt.title("Prophet Sales Forecast")
    return fig


def plot_regression(df):
    fig, ax = plt.subplots()
    ax.plot(df['date'], df['sales'], label="Actual")
    ax.plot(df['date'], df['regression_pred'], label="Regression")
    ax.legend()
    ax.set_title("Linear Regression Baseline")
    return fig



# Export for Power BI

def export_forecast(forecast, filename="forecast_powerbi.csv"):
    export_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    export_df.columns = ['date', 'forecast', 'lower_bound', 'upper_bound']
    export_df.to_csv(filename, index=False)
    return filename
