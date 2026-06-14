# Stock Price Prediction using Linear Regression

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


# Stock symbol
stock = "AAPL"   # Apple stock

# Download historical data
data = yf.download(
    stock,
    start="2018-01-01",
    end="2025-01-01",
    progress=False
)

print(data.head())

# Normalize yfinance column layout for single-ticker downloads
if isinstance(data.columns, pd.MultiIndex):
    close_frame = data.xs('Close', axis=1, level='Price')
    data = close_frame.rename(columns={close_frame.columns[0]: 'Close'})
else:
    data = data[['Close']].copy()


# Data preprocessing

data['Prediction'] = data['Close'].shift(-30)


# Remove empty values
data.dropna(inplace=True)


# Features and target
X = np.array(data[['Close']])

y = np.array(data['Prediction'])


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train model
model = LinearRegression()

model.fit(
    X_train,
    y_train
)


# Prediction
prediction = model.predict(X_test)


# Accuracy
error = mean_absolute_error(
    y_test,
    prediction
)

print(
    "Mean Absolute Error:",
    error
)


# Predict future price
latest_price = np.array(
    [[data['Close'].iloc[-1]]]
)

future_price = model.predict(
    latest_price
)


print(
    "Current Price:",
    latest_price[0][0]
)

print(
    "Predicted Future Price:",
    future_price[0]
)