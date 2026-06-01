# Retail Sales Forecasting

## Overview
This project focuses on predicting future sales based on historical time-series data. It captures underlying trends and seasonality in the data to make accurate 30-day forecasts, a vital task in supply chain and retail data science.

## Skills Demonstrated
- Time Series Analysis
- Forecasting (Holt-Winters Exponential Smoothing)
- Data Generation and Temporal alignment
- Statsmodels library
- Evaluation Metrics (Mean Absolute Error)

## How to Run
1. Install dependencies from the root `requirements.txt`.
2. Run the script:
   ```bash
   python forecast.py
   ```
3. The script will train on 2 years of historical data, forecast the final 30 days, and evaluate its performance against the actual values.