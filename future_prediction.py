# ============================================================
# FUTURE PV POWER PREDICTION
# Final Model: Random Forest Regression
# ============================================================

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. LOAD HISTORICAL DATA
# ============================================================

data = pd.read_csv("Combined_Solar_Field_Data_Jan_Jun_2025.csv")

data["Timestamp"] = pd.to_datetime(data["Timestamp"])

data = data.sort_values("Timestamp").reset_index(drop=True)


# ============================================================
# 2. CREATE TIME FEATURES
# ============================================================

data["Hour"] = data["Timestamp"].dt.hour
data["Month"] = data["Timestamp"].dt.month


# ============================================================
# 3. SELECT INPUT FEATURES AND TARGET
# ============================================================

X = data[
    [
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Hour"
    ]
]

y = data["Power_Tracking(W)"]


# ============================================================
# 4. USE JANUARY-MAY FOR TRAINING
# ============================================================

train_mask = data["Month"] <= 5

X_train = X[train_mask]
y_train = y[train_mask]


# ============================================================
# 5. TRAIN FINAL RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Final Random Forest model trained successfully!")


# ============================================================
# 6. USER INPUT
# ============================================================

print("\n===== FUTURE PV POWER PREDICTION =====")

irradiance = float(
    input("Enter Irradiance (W/m²): ")
)

temperature = float(
    input("Enter Temperature (°C): ")
)

hour = float(
    input("Enter Hour (0-23): ")
)


# ============================================================
# 7. CREATE INPUT DATA
# ============================================================

future_data = pd.DataFrame({
    "Irradiance(W/m²)": [irradiance],
    "Temperature(°C)": [temperature],
    "Hour": [hour]
})


# ============================================================
# 8. PREDICT PV POWER
# ============================================================

predicted_power = model.predict(future_data)


# ============================================================
# 9. DISPLAY RESULT
# ============================================================

print("\n========================================")
print("       FUTURE PV POWER PREDICTION")
print("========================================")

print(
    "Irradiance   :",
    irradiance,
    "W/m²"
)

print(
    "Temperature  :",
    temperature,
    "°C"
)

print(
    "Hour         :",
    hour
)

print(
    "Predicted PV Power:",
    round(predicted_power[0], 4),
    "W"
)

print("========================================")