import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

# 1. Chargement des données brutes
df = pd.read_csv('../data/raw/sp500_historical.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.sort_index(inplace=True)
df.ffill(inplace=True)

# 2. Rendements Logarithmiques
df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
df['Target_Return_1d'] = df['Log_Return'].shift(-1)
df['Target_Binary'] = (df['Target_Return_1d'] > 0).astype(int)

# 3. Features
df['Vol_10d'] = df['Log_Return'].rolling(window=10).std() * np.sqrt(252)
df['Vol_20d'] = df['Log_Return'].rolling(window=20).std() * np.sqrt(252)
df['Vol_50d'] = df['Log_Return'].rolling(window=50).std() * np.sqrt(252)

df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['Momentum_20'] = df['Close'] / df['SMA_20']
df['Momentum_50'] = df['Close'] / df['SMA_50']
df['Range_Ratio'] = (df['High'] - df['Low']) / df['Close']

df.dropna(inplace=True)

# Etape 6
feature_cols = ['Log_Return', 'Vol_10d', 'Vol_20d', 'Vol_50d', 'Momentum_20', 'Momentum_50', 'Range_Ratio']
X = df[feature_cols]
y = df['Target_Binary']

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

pipe_logistic = make_pipeline(StandardScaler(), LogisticRegression())
pipe_logistic.fit(X_train, y_train)
auc_logistic = roc_auc_score(y_test, pipe_logistic.predict_proba(X_test)[:, 1])

rf_model = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
rf_model.fit(X_train, y_train)
auc_rf = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])

print(f"--- COMPARATIF AVEC SCALING & NON-LINÉARITÉ ---")
print(f"1. Logistic Regression (avec Normalisation) AUC : {auc_logistic:.4f}")
print(f"2. Random Forest (Capte les régimes de marché) AUC : {auc_rf:.4f}")
