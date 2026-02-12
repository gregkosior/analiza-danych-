import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'BTC-USD', 'ETH-USD']
data = yf.download(tickers, period='6mo')['Close']

for ticker in tickers:
    prices = data[ticker].dropna()
    if len(prices) < 20:
        continue
    sma_5 = prices.rolling(window=5).mean()
    sma_20 = prices.rolling(window=20).mean()
    plt.figure(figsize=(10, 5))
    plt.plot(prices, label='Cena')
    plt.plot(sma_5, label='SMA 5')
    plt.plot(sma_20, label='SMA 20')
    plt.title(f'{ticker} - Cena i średnie kroczące')
    plt.legend()
    plt.grid()
    plt.savefig(f'{ticker}_wykres.png')
    plt.close()