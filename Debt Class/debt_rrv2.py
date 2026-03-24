import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

# ============================================
# LOAD DATA
# ============================================
df = pd.read_csv("hdfc_liquid_last_10_years_monthly_features.csv")

feature_cols = [
    'Lag_Return_3M', 'Lag_Return_6M',
    'Rolling_Mean_6M', 'Rolling_Vol_6M', 'Rolling_Vol_12M'
]

X = df[feature_cols].copy()
y = df['Target_Return'].copy()

assert X.isna().sum().sum() == 0, "NaNs in features"
assert y.isna().sum() == 0, "NaNs in target"

# ============================================
# TRAIN / TEST SPLIT (TIME ORDERED)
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
# RIDGE WITH TIMESERIES CV
# ============================================
alphas = np.logspace(-4, 4, 50)
tscv = TimeSeriesSplit(n_splits=5)

ridge_cv = RidgeCV(alphas=alphas, cv=tscv, scoring="neg_mean_squared_error")
ridge_cv.fit(X_train_scaled, y_train)

ridge = Ridge(alpha=ridge_cv.alpha_)
ridge.fit(X_train_scaled, y_train)

print(f"Best Alpha (λ): {ridge_cv.alpha_:.6f}")

# ============================================
# PREDICTIONS
# ============================================
y_train_pred = ridge.predict(X_train_scaled)
y_test_pred = ridge.predict(X_test_scaled)

# ============================================
# MODEL PERFORMANCE
# ============================================
def delta_directional_accuracy(y_true, y_pred):
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return (true_dir == pred_dir).mean() * 100

print("\n--- MODEL PERFORMANCE ---")
print(f"Train RMSE: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")
print(f"Test  RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")
print(f"Train R²  : {r2_score(y_train, y_train_pred):.4f}")
print(f"Test  R²  : {r2_score(y_test, y_test_pred):.4f}")
print(f"Δ DA Train: {delta_directional_accuracy(y_train.values, y_train_pred):.2f}%")
print(f"Δ DA Test : {delta_directional_accuracy(y_test.values, y_test_pred):.2f}%")

# ============================================
# FEATURE COEFFICIENTS
# ============================================
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": ridge.coef_
}).sort_values(by="Coefficient", key=np.abs, ascending=False)

print("\n--- RIDGE COEFFICIENTS ---")
print(coef_df.to_string(index=False))

# ============================================
# EXPECTED RETURN μ_debt (OUT-OF-SAMPLE)
# ============================================
# Use realized out-of-sample returns, NOT predictions
realized_monthly = y_test.values / 100
annual_realized = (1 + realized_monthly) ** 12 - 1

# Conservative expected return
mu_debt = np.clip(
    np.median(annual_realized),
    0.03,   # lower bound (liquid fund reality)
    0.07    # upper bound (avoid optimizer dominance)
)

print("\n--- EXPECTED RETURN ---")
print(f"μ_debt (annualized): {mu_debt:.4f} ({mu_debt*100:.2f}%)")
