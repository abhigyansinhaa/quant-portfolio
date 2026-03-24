import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================
# LOAD DATA & DEFINE FEATURES
# ============================================
df = pd.read_csv("nifty50_eda_cleaned.csv")

feature_cols = [
    'Lag_Return_1M', 'Lag_Return_3M', 'Lag_Return_6M', 'Lag_Return_12M',
    'Rolling_Mean_3M', 'Rolling_Vol_3M', 'Rolling_Mean_6M', 'Rolling_Vol_6M',
    'Rolling_Mean_12M', 'Rolling_Vol_12M'
]

X = df[feature_cols]
y = df['Target_Return']

# ============================================
# TIME SERIES SPLIT (80/20)
# ============================================
train_size = int(len(X) * 0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ============================================
# FEATURE SCALING
# ============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# RIDGECV WITH TIMESERIESSPLIT
# ============================================
alphas = np.logspace(-4, 4, 50)
tscv = TimeSeriesSplit(n_splits=5)

ridge_cv = RidgeCV(alphas=alphas, cv=tscv, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train_scaled, y_train)

ridge_model = Ridge(alpha=ridge_cv.alpha_)
ridge_model.fit(X_train_scaled, y_train)

print(f"Best Alpha: {ridge_cv.alpha_:.6f}")

# ============================================
# PREDICTIONS & EVALUATION
# ============================================
y_train_pred = ridge_model.predict(X_train_scaled)
y_test_pred = ridge_model.predict(X_test_scaled)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print(f"\nTrain - RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")
print(f"Test  - RMSE: {test_rmse:.4f}, R²: {test_r2:.4f}")

# ============================================
# DIRECTIONAL ACCURACY
# ============================================
def directional_accuracy(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    correct = ((y_true > 0) == (y_pred > 0)).sum()
    return correct / len(y_true) * 100

train_dir_acc = directional_accuracy(y_train, y_train_pred)
test_dir_acc = directional_accuracy(y_test, y_test_pred)

print(f"\nDirectional Accuracy - Train: {train_dir_acc:.2f}%, Test: {test_dir_acc:.2f}%")

# ============================================
# FEATURE COEFFICIENTS
# ============================================
coef_df = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': ridge_model.coef_
}).sort_values(by='Coefficient', key=abs, ascending=False)

print(f"\nFeature Coefficients:")
print(coef_df.to_string(index=False))

# ============================================
# MEW (μ) FOR MARKOWITZ
# ============================================
X_all_scaled = scaler.transform(X)
mew_monthly = ridge_model.predict(X_all_scaled)

# Convert to annualized (compounded)
mew_monthly_decimal = mew_monthly / 100
mew_annualized_decimal = (1 + mew_monthly_decimal)**12 - 1

# Stable μ: average of last 12 months predictions
mu_equity = np.mean(mew_annualized_decimal[-12:])

print(f"\n--- Mew (μ) for Markowitz ---")
print(f"μ_equity (annualized): {mu_equity:.4f} ({mu_equity*100:.2f}%)")
