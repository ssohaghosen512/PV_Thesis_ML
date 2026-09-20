import pandas as pd
import matplotlib.pyplot as plt

# CSV data load
data = pd.read_csv("Combined_Solar_Field_Data_Jan_Jun_2025.csv")

# Irradiance vs Power graph
plt.scatter(data["Irradiance(W/m²)"], data["Power_Tracking(W)"])

plt.xlabel("Irradiance (W/m²)")
plt.ylabel("PV Power (W)")
plt.title("Irradiance vs PV Power")

plt.show()
# Convert Timestamp to date-time
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Time vs Power graph
plt.figure(figsize=(12, 5))
plt.plot(data["Timestamp"], data["Power_Tracking(W)"])

plt.xlabel("Date and Time")
plt.ylabel("PV Power (W)")
plt.title("PV Power Variation with Time")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()
# Select one day
one_day = data[data["Date"] == "2025-01-15"]

# Plot power during that day
plt.figure(figsize=(10, 5))
plt.plot(one_day["Timestamp"], one_day["Power_Tracking(W)"], marker="o")

plt.xlabel("Time")
plt.ylabel("PV Power (W)")
plt.title("Daily PV Power Profile - 15 January 2025")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()
# Temperature vs Power
plt.figure(figsize=(8, 5))

plt.scatter(data["Temperature(°C)"], data["Power_Tracking(W)"])

plt.xlabel("Temperature (°C)")
plt.ylabel("PV Power (W)")
plt.title("Temperature vs PV Power")

plt.tight_layout()
plt.show()
# Prepare data for Machine Learning

# Make sure Timestamp is datetime
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Extract hour from Timestamp
data["Hour"] = data["Timestamp"].dt.hour

# Select ML input features
X = data[[
    "Irradiance(W/m²)",
    "Temperature(°C)",
    "Hour"
]]

# Select target
y = data["Power_Tracking(W)"]

print("\nML Input Features:")
print(X.head())

print("\nML Target Power:")
print(y.head())

print("\nInput shape:", X.shape)
print("Target shape:", y.shape)
from sklearn.model_selection import train_test_split

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)
from sklearn.ensemble import RandomForestRegressor

# Create the ML model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

print("\nML model training completed!")
# Make predictions using testing data
y_pred = model.predict(X_test)

print("\nActual Power:")
print(y_test.head())

print("\nPredicted Power:")
print(y_pred[:5])
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Calculate model performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE  :", mae)
print("RMSE :", rmse)
print("R²   :", r2)