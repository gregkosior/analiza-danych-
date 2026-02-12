import yfinance as yf
import pandas as pd

# Lista 10 popularnych rynków (tickerów)
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'BTC-USD', 'ETH-USD']

# Pobierz dane z ostatnich 6 miesięcy
data = yf.download(tickers, period='6mo')['Close']

# Prosta analiza: sprawdź, czy cena rośnie (trend wzrostowy)
recommendations = []
for ticker in tickers:
    prices = data[ticker].dropna()
    if len(prices) < 2:
        recommendations.append((ticker, 'BRAK DANYCH'))
        continue
    if prices.iloc[-1] > prices.iloc[0]:
        recommendations.append((ticker, 'WARTO INWESTOWAĆ (trend wzrostowy)'))
    else:
        recommendations.append((ticker, 'NIE WARTO (trend spadkowy)'))

# Wyniki
df = pd.DataFrame(recommendations, columns=['Rynek', 'Rekomendacja'])
print(df)
df.to_csv('rekomendacje_gieldowe.csv', index=False)

# Analiza z wykorzystaniem SMA
results = []
for ticker in tickers:
    prices = data[ticker].dropna()
    if len(prices) < 20:
        results.append((ticker, 'BRAK DANYCH', '', ''))
        continue
    sma_5 = prices.rolling(window=5).mean()
    sma_20 = prices.rolling(window=20).mean()
    if sma_5.iloc[-1] > sma_20.iloc[-1]:
        sygnal = 'SYGNAŁ KUPNA'
    else:
        sygnal = 'SYGNAŁ SPRZEDAŻY'
    results.append((ticker, sygnal, round(sma_5.iloc[-1],2), round(sma_20.iloc[-1],2)))

df_sma = pd.DataFrame(results, columns=['Rynek', 'Sygnał', 'SMA_5', 'SMA_20'])
print(df_sma)
df_sma.to_csv('sygnaly_srednie.csv', index=False)