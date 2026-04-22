import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("sarajevo_final_dataset.csv")

# Convert datetime
df["datetime"] = pd.to_datetime(df["datetime"])

# ===== FEATURE ENGINEERING =====

# Time features
df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["month"] = df["datetime"].dt.month

# Lag features
df["pm25_lag1"] = df["pm25"].shift(1)
df["pm25_lag2"] = df["pm25"].shift(2)
df["pm25_lag3"] = df["pm25"].shift(3)

# NEW (V3)
df["pm25_lag24"] = df["pm25"].shift(24)

# Rolling mean (trend)
df["pm25_rolling3"] = df["pm25"].shift(1).rolling(3).mean()

# Drop missing values
df = df.dropna().reset_index(drop=True)

# Drop unused columns
df = df.drop(columns=["datetime", "coverage", "completeness"])

# Features and target
X = df.drop(columns=["pm25"])
y = df["pm25"]

# Time-based split
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]
y_train = y[:split_index]
y_test = y[split_index:]

# ===== MODEL 1: Linear Regression =====
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\n=== Linear Regression V3 ===")
print("MAE:", mean_absolute_error(y_test, y_pred_lr))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("R2:", r2_score(y_test, y_pred_lr))

# ===== MODEL 2: Random Forest (Improved) =====
rf = RandomForestRegressor(
    n_estimators=200,      # more trees
    max_depth=15,          # prevent overfitting
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\n=== Random Forest V3 ===")
print("MAE:", mean_absolute_error(y_test, y_pred_rf))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
print("R2:", r2_score(y_test, y_pred_rf))