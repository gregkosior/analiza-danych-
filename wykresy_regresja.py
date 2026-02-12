import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'BTC-USD', 'ETH-USD']
raw_data = yf.download(tickers, period='6mo')
if raw_data is None or 'Close' not in raw_data:
    raise ValueError("Failed to download data or 'Close' prices not found.")
data = raw_data['Close']

for ticker in tickers:
    prices = data[ticker].dropna()
    if len(prices) < 20:
        continue
    X = np.arange(len(prices)).reshape(-1, 1)
    y = prices.values
    model = LinearRegression()
    model.fit(X, y)
    # Przewidywanie na 5 dni do przodu
    next_days = np.arange(len(prices) + 5)
    predictions = model.predict(next_days.reshape(-1, 1))
    # Wykres
    plt.figure(figsize=(10, 5))
    plt.plot(prices.index, prices, label='Cena historyczna')
    plt.plot(prices.index, predictions[:len(prices)], label='Regresja liniowa', linestyle='--')
    # Prognoza na przyszłość
    future_index = pd.date_range(prices.index[-1], periods=6, freq='B')[1:]
    plt.plot(future_index, predictions[len(prices):], label='Prognoza (5 dni)', color='red', marker='o')
    plt.title(f'{ticker} - Regresja liniowa i prognoza')
    plt.xlabel('Data')
    plt.ylabel('Cena')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(f'{ticker}_regresja.png')
    plt.close()