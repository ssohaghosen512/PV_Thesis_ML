# ============================================================
# PV POWER PREDICTION USING MACHINE LEARNING
# Dataset: January - June 2025
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD DATA
# ============================================================

data = pd.read_csv("Combined_Solar_Field_Data_Jan_Jun_2025.csv")

print("Dataset loaded successfully!")
print("Number of rows:", len(data))
print("Number of columns:", len(data.columns))


# ============================================================
# 2. CHECK DATA
# ============================================================

print("\n===== COLUMN NAMES =====")
print(data.columns)

print("\n===== MISSING VALUES =====")
print(data.isnull().sum())


# ============================================================
# 3. CONVERT DATE AND TIME
# ============================================================

data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Sort data according to time
data = data.sort_values("Timestamp").reset_index(drop=True)

# Extract time-related features
data["Hour"] = data["Timestamp"].dt.hour
data["Month"] = data["Timestamp"].dt.month
data["Day"] = data["Timestamp"].dt.day


# ============================================================
# 4. BASIC DATA VISUALIZATION
# ============================================================

# ----- Irradiance vs Power -----

plt.figure(figsize=(8, 5))

plt.scatter(
    data["Irradiance(W/m²)"],
    data["Power_Tracking(W)"]
)

plt.xlabel("Irradiance (W/m²)")
plt.ylabel("PV Power (W)")
plt.title("Irradiance vs PV Power")
plt.grid(True)

plt.tight_layout()
plt.show()


# ----- Temperature vs Power -----

plt.figure(figsize=(8, 5))

plt.scatter(
    data["Temperature(°C)"],
    data["Power_Tracking(W)"]
)

plt.xlabel("Temperature (°C)")
plt.ylabel("PV Power (W)")
plt.title("Temperature vs PV Power")
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# 5. PREPARE DATA FOR MACHINE LEARNING
# ============================================================

# Input features
X = data[
    [
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Hour"
    ]
]

# Target variable
y = data["Power_Tracking(W)"]


print("\n===== ML DATA =====")

print("Input features:")
print(X.head())

print("\nTarget power:")
print(y.head())

print("\nInput shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# 6. TIME-BASED TRAINING AND TESTING
# ============================================================

# June data will be used for testing
test_mask = data["Month"] == 6

# January-May = Training
X_train = X[~test_mask]
y_train = y[~test_mask]

# June = Testing
X_test = X[test_mask]
y_test = y[test_mask]


print("\n===== TRAIN / TEST SPLIT =====")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining period:")
print(data.loc[~test_mask, "Timestamp"].min())
print("to")
print(data.loc[~test_mask, "Timestamp"].max())

print("\nTesting period:")
print(data.loc[test_mask, "Timestamp"].min())
print("to")
print(data.loc[test_mask, "Timestamp"].max())


# ============================================================
# 7. RANDOM FOREST MODEL
# ============================================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Random Forest
rf_model.fit(X_train, y_train)

print("\nRandom Forest training completed!")


# ============================================================
# 8. RANDOM FOREST PREDICTION
# ============================================================

y_pred_rf = rf_model.predict(X_test)


print("\n===== RANDOM FOREST SAMPLE PREDICTIONS =====")

for actual, predicted in zip(
    y_test.head(10),
    y_pred_rf[:10]
):

    print(
        "Actual:",
        round(actual, 4),
        "W | Predicted:",
        round(predicted, 4),
        "W"
    )


# ============================================================
# 9. RANDOM FOREST PERFORMANCE
# ============================================================

mae_rf = mean_absolute_error(
    y_test,
    y_pred_rf
)

rmse_rf = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred_rf
    )
)

r2_rf = r2_score(
    y_test,
    y_pred_rf
)


print("\n===== RANDOM FOREST PERFORMANCE =====")

print(
    "MAE  :",
    round(mae_rf, 4),
    "W"
)

print(
    "RMSE :",
    round(rmse_rf, 4),
    "W"
)

print(
    "R²   :",
    round(r2_rf, 4)
)

print(
    "R² Percentage:",
    round(r2_rf * 100, 2),
    "%"
)


# ============================================================
# 10. ACTUAL VS PREDICTED POWER
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    y_test.values[:200],
    label="Actual Power"
)

plt.plot(
    y_pred_rf[:200],
    label="Predicted Power"
)

plt.xlabel("Testing Samples")
plt.ylabel("PV Power (W)")

plt.title(
    "Actual vs Predicted PV Power - Random Forest"
)

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# 11. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

importance = rf_model.feature_importances_

feature_names = [
    "Irradiance",
    "Temperature",
    "Hour"
]


print("\n===== FEATURE IMPORTANCE =====")

for name, value in zip(
    feature_names,
    importance
):

    print(
        name,
        ":",
        round(value, 4)
    )


# Feature importance graph

plt.figure(figsize=(8, 5))

plt.bar(
    feature_names,
    importance
)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.title(
    "Feature Importance - Random Forest"
)

plt.tight_layout()
plt.show()


# ============================================================
# 12. LINEAR REGRESSION MODEL
# ============================================================

linear_model = LinearRegression()

# Train Linear Regression
linear_model.fit(
    X_train,
    y_train
)

print("\nLinear Regression training completed!")


# ============================================================
# 13. LINEAR REGRESSION PREDICTION
# ============================================================

y_pred_lr = linear_model.predict(
    X_test
)


# ============================================================
# 14. LINEAR REGRESSION PERFORMANCE
# ============================================================

mae_lr = mean_absolute_error(
    y_test,
    y_pred_lr
)

rmse_lr = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred_lr
    )
)

r2_lr = r2_score(
    y_test,
    y_pred_lr
)


print("\n===== LINEAR REGRESSION PERFORMANCE =====")

print(
    "MAE  :",
    round(mae_lr, 4),
    "W"
)

print(
    "RMSE :",
    round(rmse_lr, 4),
    "W"
)

print(
    "R²   :",
    round(r2_lr, 4)
)

print(
    "R² Percentage:",
    round(r2_lr * 100, 2),
    "%"
)


# ============================================================
# 15. MODEL COMPARISON
# ============================================================

print("\n===== MODEL COMPARISON =====")

print("\nRandom Forest:")
print(
    "MAE  :",
    round(mae_rf, 4),
    "W"
)

print(
    "RMSE :",
    round(rmse_rf, 4),
    "W"
)

print(
    "R²   :",
    round(r2_rf, 4)
)


print("\nLinear Regression:")

print(
    "MAE  :",
    round(mae_lr, 4),
    "W"
)

print(
    "RMSE :",
    round(rmse_lr, 4),
    "W"
)

print(
    "R²   :",
    round(r2_lr, 4)
)


# ============================================================
# 16. POWER DATA VALIDATION
# ============================================================

data["Calculated_Power(W)"] = (
    data["Voltage_Tracking(V)"] *
    data["Current_Tracking(A)"]
)

data["Power_Error(W)"] = (
    data["Power_Tracking(W)"] -
    data["Calculated_Power(W)"]
)


print("\n===== POWER DATA VALIDATION =====")

print(
    "Average Power Error:",
    round(
        data["Power_Error(W)"].abs().mean(),
        4
    ),
    "W"
)

print(
    "Average Actual Power:",
    round(
        data["Power_Tracking(W)"].mean(),
        4
    ),
    "W"
)

print(
    "Average Calculated Power:",
    round(
        data["Calculated_Power(W)"].mean(),
        4
    ),
    "W"
)


# ============================================================
# 17. FINAL STATUS
# ============================================================

print("\n========================================")
print("       MACHINE LEARNING COMPLETED")
print("========================================")

print("\nRandom Forest R²:",
      round(r2_rf * 100, 2), "%")

print("Linear Regression R²:",
      round(r2_lr * 100, 2), "%")

print("\n========================================")