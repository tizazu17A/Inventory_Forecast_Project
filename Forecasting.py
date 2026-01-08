
# STEP-1 IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#STEP-2 LOAD CSV DATA

df = pd.read_csv("data/train.csv")
df['Date'] = pd.to_datetime(df['Date'])

#STEP-3 FILTER STORE & DEPT

df_filtered = df[(df['Store'] == 1) & (df['Dept'] == 1)].copy()
df_filtered.rename(columns={'Weekly_Sales': 'Demand'}, inplace=True)
df_filtered.set_index('Date', inplace=True)


# STEP-4 CURRENCY CONVERSION

usd_to_etb = 55
df_filtered['Demand_ETB'] = df_filtered['Demand'] * usd_to_etb


# STEP-5 FEATURE ENGINEERING

df_filtered['Week'] = np.arange(len(df_filtered))
df_filtered['Month'] = df_filtered.index.month

# STEP-6 MODEL TRAINING

X = df_filtered[['Week', 'Month']]
y = df_filtered['Demand_ETB']
model = LinearRegression()
model.fit(X, y)


# STEP-7 FORECAST NEXT 10 WEEKS

future_weeks = np.arange(len(df_filtered), len(df_filtered) + 4)
future_months = ((df_filtered.index[-1].month + np.arange(1, 5) - 1) % 12 + 1)

X_future = pd.DataFrame({
    'Week': future_weeks,
    'Month': future_months
})

forecast = model.predict(X_future)
print("Forecast (ETB):", forecast)


# STEP-8 STOCK-OUT DETECTION

current_stock = 1.5e5
stock_out = forecast > current_stock

future_dates = pd.date_range(
    start=df_filtered.index[-1] + pd.Timedelta(weeks=1),
    periods=4,
    freq='W'
)


# STEP-9 VISUALIZATION

plt.figure(figsize=(12, 5))
plt.plot(df_filtered.index, df_filtered['Demand_ETB'], label='Historical Demand')
plt.plot(future_dates, forecast, label='Forecast')
plt.scatter(future_dates[stock_out], forecast[stock_out],
            color='red', label='Stock-out Risk')

plt.title("Weekly Demand Forecast & Stock-out Risk (ETB)")
plt.xlabel("Date")
plt.ylabel("Demand (ETB)")
plt.legend()
plt.show()
