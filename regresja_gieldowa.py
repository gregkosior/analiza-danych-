import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'BTC-USD', 'ETH-USD']
downloaded_data = yf.download(tickers, period='6mo')
if downloaded_data is None or downloaded_data.empty:
    print("Error: Failed to download data")
    exit()
data = downloaded_data['Close']

results = []
for ticker in tickers:
    prices = data[ticker].dropna()
    if len(prices) < 20:
        results.append((ticker, 'BRAK DANYCH', '', ''))
        continue
    X = np.arange(len(prices)).reshape(-1, 1)
    y = prices.values
    model = LinearRegression()
    model.fit(X, y)
    # Przewidujemy cenę za 5 dni
    next_day = len(prices)
    next_5_days = np.arange(next_day, next_day+5).reshape(-1, 1)
    predictions = model.predict(next_5_days)
    results.append((ticker, round(prices.iloc[-1],2), [round(p,2) for p in predictions]))

df = pd.DataFrame(results, columns=['Rynek', 'Ostatnia cena', 'Prognoza na 5 dni'])
print(df)
df.to_csv('regresja_gieldowa.csv', index=False)