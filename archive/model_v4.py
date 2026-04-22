import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("sarajevo_final_dataset.csv")

# Convert datetime
df["datetime"] = pd.to_datetime(df["datetime"])

# =========================
# FEATURE ENGINEERING
# =========================

# Basic time features
df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["month"] = df["datetime"].dt.month

# Cyclical encoding
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# Lag features
df["pm25_lag1"] = df["pm25"].shift(1)
df["pm25_lag3"] = df["pm25"].shift(3)
df["pm25_lag6"] = df["pm25"].shift(6)
df["pm25_lag12"] = df["pm25"].shift(12)
df["pm25_lag24"] = df["pm25"].shift(24)

# Rolling features (past only, no leakage)
df["pm25_roll3"] = df["pm25"].shift(1).rolling(3).mean()
df["pm25_roll6"] = df["pm25"].shift(1).rolling(6).mean()
df["pm25_roll24"] = df["pm25"].shift(1).rolling(24).mean()

# Predict one hour ahead
df["target_pm25_next"] = df["pm25"].shift(-1)

# Drop rows with missing values caused by lags/rolling/target shift
df = df.dropna().reset_index(drop=True)

# Drop columns not needed as inputs
df = df.drop(columns=["datetime", "coverage", "completeness", "pm25"])

# Features and target
X = df.drop(columns=["target_pm25_next"])
y = df["target_pm25_next"]

# Time-based train/test split
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]
y_train = y[:split_index]
y_test = y[split_index:]

# =========================
# HELPER FUNCTION
# =========================
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n=== {name} ===")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    return y_pred, mae, rmse, r2

# =========================
# MODELS
# =========================

# 1. Linear Regression
lr = LinearRegression()
evaluate_model("Linear Regression V4", lr, X_train, X_test, y_train, y_test)

# 2. Ridge Regression
ridge = Ridge(alpha=1.0)
evaluate_model("Ridge Regression V4", ridge, X_train, X_test, y_train, y_test)

# 3. Gradient Boosting
gbr = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
evaluate_model("Gradient Boosting V4", gbr, X_train, X_test, y_train, y_test)

# 4. Extra Trees
etr = ExtraTreesRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
evaluate_model("Extra Trees V4", etr, X_train, X_test, y_train, y_test)