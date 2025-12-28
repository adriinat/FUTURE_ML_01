# AI-Powered Sales Forecasting Dashboard

An end-to-end **AI-powered sales forecasting system** that predicts future sales trends from historical retail data.  
The project integrates **machine learning forecasting**, **statistical baselines**, **interactive web dashboards**, and **Power BI business intelligence** for decision-making.


## Project Overview

This application enables users to:
- Upload retail sales data
- Analyze historical sales trends
- Forecast future sales using time series modeling
- Compare forecasts with a regression baseline
- Export predictions for Power BI dashboards

The system is designed with a clear separation between the **AI layer (Streamlit + Python)** and the **Business Intelligence layer (Power BI)**.



## Machine Learning & Forecasting Techniques Used

### Time Series Forecasting (Primary Model)
- **Facebook Prophet**
  - Captures trend, seasonality, and holiday effects
  - Robust to missing data and outliers
  - Optimized using Newton method for Windows stability

### Regression Baseline (Model Comparison)
- **Linear Regression**
  - Acts as a baseline model
  - Used to compare forecast performance
  - Helps validate Prophet predictions

### Feature Engineering
- Dynamic sales column creation
- Time index generation for regression
- Daily / Weekly / Monthly aggregation


## Evaluation Metrics

The regression baseline is evaluated using:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**

These metrics provide insight into prediction accuracy and error magnitude.


## Tech Stack

### Programming & ML
- Python
- Pandas
- NumPy
- Prophet
- Scikit-learn

### Visualization & UI
- Streamlit
- Matplotlib

### Business Intelligence
- Power BI Desktop

### Tools & Environment
- VS Code
- Git & GitHub
- Virtual Environment



