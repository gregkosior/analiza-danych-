import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Pobierz dane
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'BTC-USD', 'ETH-USD']
print("Pobieranie danych...")
data = yf.download(tickers, period='6mo')
if data is None:
    raise ValueError("Nie udało się pobrać danych z Yahoo Finance.")
data = data['Close']

# Funkcja do trenowania i oceny modelu
def train_and_evaluate(X_train, X_test, y_train, y_test, model, model_name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    return {
        'Model': model_name,
        'R2 Score': round(r2, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4)
    }

# Funkcja do prognozy na przyszłość
def predict_future(X, y, model, days=5):
    model.fit(X, y)
    next_days = np.arange(len(X), len(X) + days).reshape(-1, 1)
    return model.predict(next_days)

# Analiza dla każdego tickera
all_results = []

for ticker in tickers:
    print(f"\n{'='*60}")
    print(f"Analiza dla: {ticker}")
    print(f"{'='*60}")
    
    prices = data[ticker].dropna()
    
    if len(prices) < 30:
        print(f"Zbyt mało danych dla {ticker}")
        continue
    
    # Przygotowanie danych
    X = np.arange(len(prices)).reshape(-1, 1)
    y = prices.values
    
    # Podział na zbiory treningowy i testowy
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    ticker_results = []
    
    # 1. REGRESJA LINIOWA
    linear_model = LinearRegression()
    result = train_and_evaluate(X_train, X_test, y_train, y_test, linear_model, 'Liniowa')
    result['Ticker'] = ticker
    ticker_results.append(result)
    
    # Prognoza na 5 dni
    predictions_linear = predict_future(X, y, LinearRegression(), 5)
    result['Prognoza_5dni'] = [round(p, 2) for p in predictions_linear]
    
    # 2. REGRESJA RIDGE (z regularyzacją L2)
    ridge_model = Ridge(alpha=1.0)
    result = train_and_evaluate(X_train, X_test, y_train, y_test, ridge_model, 'Ridge (L2)')
    result['Ticker'] = ticker
    ticker_results.append(result)
    
    predictions_ridge = predict_future(X, y, Ridge(alpha=1.0), 5)
    result['Prognoza_5dni'] = [round(p, 2) for p in predictions_ridge]
    
    # 3. REGRESJA LASSO (z regularyzacją L1)
    lasso_model = Lasso(alpha=0.1)
    result = train_and_evaluate(X_train, X_test, y_train, y_test, lasso_model, 'Lasso (L1)')
    result['Ticker'] = ticker
    ticker_results.append(result)
    
    predictions_lasso = predict_future(X, y, Lasso(alpha=0.1), 5)
    result['Prognoza_5dni'] = [round(p, 2) for p in predictions_lasso]
    
    # 4. REGRESJA WIELOMIANOWA (stopień 2)
    poly_features = PolynomialFeatures(degree=2)
    X_train_poly = poly_features.fit_transform(X_train)
    X_test_poly = poly_features.transform(X_test)
    
    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)
    y_pred_poly = poly_model.predict(X_test_poly)
    
    r2 = r2_score(y_test, y_pred_poly)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_poly))
    mae = mean_absolute_error(y_test, y_pred_poly)
    
    result = {
        'Ticker': ticker,
        'Model': 'Wielomianowa (st.2)',
        'R2 Score': round(r2, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4)
    }
    
    # Prognoza dla modelu wielomianowego
    X_full_poly = poly_features.fit_transform(X)
    poly_model_full = LinearRegression()
    poly_model_full.fit(X_full_poly, y)
    next_days = np.arange(len(X), len(X) + 5).reshape(-1, 1)
    next_days_poly = poly_features.transform(next_days)
    predictions_poly = poly_model_full.predict(next_days_poly)
    result['Prognoza_5dni'] = [round(p, 2) for p in predictions_poly]
    
    ticker_results.append(result)
    
    # 5. REGRESJA WIELOMIANOWA (stopień 3)
    poly_features_3 = PolynomialFeatures(degree=3)
    X_train_poly3 = poly_features_3.fit_transform(X_train)
    X_test_poly3 = poly_features_3.transform(X_test)
    
    poly_model_3 = LinearRegression()
    poly_model_3.fit(X_train_poly3, y_train)
    y_pred_poly3 = poly_model_3.predict(X_test_poly3)
    
    r2 = r2_score(y_test, y_pred_poly3)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_poly3))
    mae = mean_absolute_error(y_test, y_pred_poly3)
    
    result = {
        'Ticker': ticker,
        'Model': 'Wielomianowa (st.3)',
        'R2 Score': round(r2, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4)
    }
    
    X_full_poly3 = poly_features_3.fit_transform(X)
    poly_model_full_3 = LinearRegression()
    poly_model_full_3.fit(X_full_poly3, y)
    next_days_poly3 = poly_features_3.transform(next_days)
    predictions_poly3 = poly_model_full_3.predict(next_days_poly3)
    result['Prognoza_5dni'] = [round(p, 2) for p in predictions_poly3]
    
    ticker_results.append(result)
    
    # Wyświetl wyniki dla tego tickera
    df_ticker = pd.DataFrame(ticker_results)
    print("\n" + df_ticker.to_string(index=False))
    
    # Znajdź najlepszy model (po R2)
    best_model = max(ticker_results, key=lambda x: x['R2 Score'])
    print(f"\n🏆 Najlepszy model dla {ticker}: {best_model['Model']}")
    print(f"   R² Score: {best_model['R2 Score']}")
    print(f"   Prognoza na 5 dni: {best_model['Prognoza_5dni']}")
    
    all_results.extend(ticker_results)

# Zbiorczy raport
print("\n" + "="*80)
print("PODSUMOWANIE - WSZYSTKIE MODELE I TICKERY")
print("="*80)

df_all = pd.DataFrame(all_results)
df_all = df_all[['Ticker', 'Model', 'R2 Score', 'RMSE', 'MAE', 'Prognoza_5dni']]
print("\n" + df_all.to_string(index=False))

# Zapisz wyniki
df_all.to_csv('porownanie_modeli.csv', index=False)
print("\n✅ Wyniki zapisane do: porownanie_modeli.csv")

# Analiza zbiorczasrednie wyniki per model
print("\n" + "="*80)
print("ŚREDNIE WYNIKI DLA KAŻDEGO TYPU MODELU")
print("="*80)

summary = df_all.groupby('Model').agg({
    'R2 Score': 'mean',
    'RMSE': 'mean',
    'MAE': 'mean'
}).round(4).sort_values('R2 Score', ascending=False)

print("\n" + summary.to_string())

# Najlepszy model ogólnie
best_overall = df_all.loc[df_all['R2 Score'].idxmax()]
print(f"\n🏆 NAJLEPSZY MODEL OGÓLNIE:")
print(f"   Ticker: {best_overall['Ticker']}")
print(f"   Model: {best_overall['Model']}")
print(f"   R² Score: {best_overall['R2 Score']}")
print(f"   RMSE: {best_overall['RMSE']}")
print(f"   Prognoza: {best_overall['Prognoza_5dni']}")

# Ranking tickerów (średni R2)
print("\n" + "="*80)
print("RANKING TICKERÓW (według średniego R² Score)")
print("="*80)

ticker_ranking = df_all.groupby('Ticker')['R2 Score'].mean().sort_values(ascending=False).round(4)
print("\n" + ticker_ranking.to_string())

print("\n✅ Analiza zakończona!")
