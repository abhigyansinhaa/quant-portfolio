import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

# ============================================
# LOAD DATA & DEFINE FEATURES
# ============================================
df = pd.read_csv("hdfc_liquid_last_10_years_monthly_features.csv")

# Debt-appropriate features (leaner than equity - less noise)
feature_cols = [
    'Lag_Return_3M', 'Lag_Return_6M',
    'Rolling_Mean_6M', 'Rolling_Vol_6M', 'Rolling_Vol_12M'
]

X = df[feature_cols].copy()
y = df['Target_Return'].copy()

# Sanity check
assert X.isna().sum().sum() == 0, "NaN in features!"
assert y.isna().sum() == 0, "NaN in target!"

# ============================================
# TIME SERIES SPLIT (80/20)
# ============================================
train_size = int(len(X) * 0.8)

X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# ============================================
# FEATURE SCALING (NO LEAKAGE)
# ============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# RIDGECV WITH TIMESERIESSPLIT
# ============================================
alphas = np.logspace(-4, 4, 50)
tscv = TimeSeriesSplit(n_splits=5)

ridge_cv = RidgeCV(
    alphas=alphas,
    cv=tscv,
    scoring='neg_mean_squared_error'
)
ridge_cv.fit(X_train_scaled, y_train)

ridge_model = Ridge(alpha=ridge_cv.alpha_)
ridge_model.fit(X_train_scaled, y_train)

print(f"Best Alpha (λ): {ridge_cv.alpha_:.6f}")

# ============================================
# PREDICTIONS & EVALUATION
# ============================================
y_train_pred = ridge_model.predict(X_train_scaled)
y_test_pred = ridge_model.predict(X_test_scaled)

# Metrics
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def directional_accuracy(y_true, y_pred):
    return (np.sign(y_true + 1e-6) == np.sign(y_pred + 1e-6)).mean() * 100

print("\n--- MODEL PERFORMANCE ---")
print(f"Train RMSE: {rmse(y_train, y_train_pred):.4f}")
print(f"Test  RMSE: {rmse(y_test, y_test_pred):.4f}")
print(f"Train R²  : {r2_score(y_train, y_train_pred):.4f}")
print(f"Test  R²  : {r2_score(y_test, y_test_pred):.4f}")
print(f"Directional Accuracy - Train: {directional_accuracy(y_train, y_train_pred):.2f}%")
print(f"Directional Accuracy - Test : {directional_accuracy(y_test, y_test_pred):.2f}%")

# ============================================
# FEATURE COEFFICIENTS
# ============================================
coef_df = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': ridge_model.coef_
}).sort_values(by='Coefficient', key=np.abs, ascending=False)

print("\n--- RIDGE COEFFICIENTS ---")
print(coef_df.to_string(index=False))

# ============================================
# μ_debt FOR MARKOWITZ (OUT-OF-SAMPLE ONLY)
# ============================================
# Use ONLY test predictions (financially correct - no in-sample bias)
monthly_mu = y_test_pred / 100  # Convert % to decimal

# Annualize (compound)
annual_mu = (1 + monthly_mu) ** 12 - 1

# Stable expected return
mu_debt = np.median(annual_mu)

print("\n--- EXPECTED RETURN (μ) ---")
print(f"μ_debt (annualized): {mu_debt:.4f} ({mu_debt*100:.2f}%)")
