import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def main():
    print("1. Generating Historical Sales Data (2 Years)...")
    np.random.seed(42)
    
    # 2 years of daily sales
    dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
    
    # Create artificial trend and seasonality (weekly and yearly)
    trend = np.linspace(100, 300, len(dates)) # Increasing sales over time
    seasonality = 50 * np.sin(np.linspace(0, 3.14 * 2 * 2, len(dates))) # Yearly cycles
    noise = np.random.normal(0, 15, len(dates))

    sales = trend + seasonality + noise
    df = pd.DataFrame({'Date': dates, 'Sales': sales}).set_index('Date')

    print("2. Splitting Data (Holding out the last 30 days)...")
    train = df.iloc[:-30]
    test = df.iloc[-30:]

    print("3. Training Holt-Winters Exponential Smoothing Model...")
    # Additive trend and seasonality with a yearly period (365 days)
    model = ExponentialSmoothing(
        train['Sales'], 
        trend='add', 
        seasonal='add', 
        seasonal_periods=365
    )
    fit_model = model.fit()

    print("4. Forecasting the next 30 days...")
    predictions = fit_model.forecast(30)

    print("5. Evaluating Forecast Accuracy...")
    mae = np.mean(np.abs(predictions.values - test['Sales'].values))
    print(f"Mean Absolute Error (MAE): {mae:.2f} units")

    print("\nLast 5 days of actual vs forecasted sales:")
    results = pd.DataFrame({
        'Actual_Sales': test['Sales'].values[-5:], 
        'Forecast': predictions.values[-5:]
    }, index=test.index[-5:])
    
    print(results.round(2))

if __name__ == "__main__":
    main()
