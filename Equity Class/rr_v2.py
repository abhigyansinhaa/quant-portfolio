import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score

# =====================================================
# 1. LOAD DATA
# =====================================================
df = pd.read_csv("nifty50_eda_cleaned.csv")
# -----------------------------------------------------
# IMPORTANT: ensure returns are in DECIMAL form
# -----------------------------------------------------
df["Target_Return"] = df["Target_Return"] / 100

feature_cols = [
    "Lag_Return_1M", "Lag_Return_3M", "Lag_Return_6M", "Lag_Return_12M",
    "Rolling_Mean_3M", "Rolling_Vol_3M",
    "Rolling_Mean_6M", "Rolling_Vol_6M",
    "Rolling_Mean_12M", "Rolling_Vol_12M"
]

X = df[feature_cols]
y = df["Target_Return"]

# =====================================================
# 2. TRAIN / TEST SPLIT (TIME SERIES SAFE)
# =====================================================
train_size = int(len(df) * 0.8)

X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# =====================================================
# 3. FEATURE SCALING (NO LEAKAGE)
# =====================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# 4. RIDGE REGRESSION WITH TIMESERIES CV
# =====================================================
alphas = np.logspace(-4, 4, 50)
tscv = TimeSeriesSplit(n_splits=5)

ridge_cv = RidgeCV(
    alphas=alphas,
    cv=tscv,
    scoring="neg_mean_squared_error"
)

ridge_cv.fit(X_train_scaled, y_train)

ridge_model = Ridge(alpha=ridge_cv.alpha_)
ridge_model.fit(X_train_scaled, y_train)

print(f"Best Alpha (λ): {ridge_cv.alpha_:.6f}")

# =====================================================
# 5. PREDICTIONS
# =====================================================
y_train_pred = ridge_model.predict(X_train_scaled)
y_test_pred = ridge_model.predict(X_test_scaled)

# =====================================================
# 6. EVALUATION METRICS
# =====================================================
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def directional_accuracy(y_true, y_pred):
    return (np.sign(y_true) == np.sign(y_pred)).mean() * 100

print("\n--- MODEL PERFORMANCE ---")
print(f"Train RMSE: {rmse(y_train, y_train_pred):.4f}")
print(f"Test  RMSE: {rmse(y_test, y_test_pred):.4f}")
print(f"Train R²  : {r2_score(y_train, y_train_pred):.4f}")
print(f"Test  R²  : {r2_score(y_test, y_test_pred):.4f}")

print(f"Train Directional Accuracy: {directional_accuracy(y_train, y_train_pred):.2f}%")
print(f"Test  Directional Accuracy: {directional_accuracy(y_test, y_test_pred):.2f}%")

# =====================================================
# 7. FEATURE IMPORTANCE (INTERPRETABLE)
# =====================================================
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": ridge_model.coef_
}).sort_values(by="Coefficient", key=np.abs, ascending=False)

print("\n--- RIDGE COEFFICIENTS ---")
print(coef_df.to_string(index=False))

# =====================================================
# 8. EXPECTED RETURN μ FOR MARKOWITZ
# =====================================================
# Use ONLY OUT-OF-SAMPLE predictions (financially correct)

X_test_all_scaled = scaler.transform(X.iloc[train_size:])
monthly_mu = ridge_model.predict(X_test_all_scaled)

# Annualize (compound)
annual_mu = (1 + monthly_mu) ** 12 - 1

# Stable expected return (mean of recent predictions)
mu_equity = annual_mu.mean()

print("\n--- EXPECTED RETURN (μ) ---")
print(f"μ_equity (annualized): {mu_equity:.4f} ({mu_equity*100:.2f}%)")

# =====================================================
# 9. OPTIONAL: SIMPLE STRATEGY BACKTEST
# =====================================================
positions = np.sign(y_test_pred)
strategy_returns = positions * y_test.values

cagr = (1 + strategy_returns).prod() ** (12 / len(strategy_returns)) - 1
sharpe = np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(12)

print("\n--- STRATEGY METRICS ---")
print(f"CAGR   : {cagr:.2%}")
print(f"Sharpe : {sharpe:.2f}")
