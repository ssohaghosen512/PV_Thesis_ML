# ============================================================
# ACTUAL VS PREDICTED PV POWER VALIDATION
# Dataset: January - June 2025
# Model: Random Forest Regression
# Training: January - May
# Testing: June
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

data = pd.read_csv(
    "Combined_Solar_Field_Data_Jan_Jun_2025.csv"
)

print("Dataset loaded successfully!")

print(
    "Total samples:",
    len(data)
)


# ============================================================
# 2. CONVERT TIMESTAMP
# ============================================================

data["Timestamp"] = pd.to_datetime(
    data["Timestamp"]
)

data = data.sort_values(
    "Timestamp"
).reset_index(drop=True)


# ============================================================
# 3. CREATE TIME FEATURES
# ============================================================

data["Hour"] = data["Timestamp"].dt.hour

data["Month"] = data["Timestamp"].dt.month


# ============================================================
# 4. INPUT FEATURES
# ============================================================

X = data[
    [
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Hour"
    ]
]


# ============================================================
# 5. TARGET VARIABLE
# ============================================================

y = data[
    "Power_Tracking(W)"
]


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

# January-May = Training
# June = Testing

train_mask = data["Month"] <= 5

test_mask = data["Month"] == 6


X_train = X[train_mask]

y_train = y[train_mask]


X_test = X[test_mask]

y_test = y[test_mask]


print("\n========================================")
print("        TRAIN / TEST DATA")
print("========================================")

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)

print(
    "\nTraining period:"
)

print(
    data.loc[
        train_mask,
        "Timestamp"
    ].min()
)

print(
    "to"
)

print(
    data.loc[
        train_mask,
        "Timestamp"
    ].max()
)


print(
    "\nTesting period:"
)

print(
    data.loc[
        test_mask,
        "Timestamp"
    ].min()
)

print(
    "to"
)

print(
    data.loc[
        test_mask,
        "Timestamp"
    ].max()
)


# ============================================================
# 7. CREATE RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(

    n_estimators=100,

    random_state=42

)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print(
    "\nRandom Forest training completed!"
)


# ============================================================
# 9. PREDICT JUNE POWER
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# 10. CALCULATE PERFORMANCE
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)


r2 = r2_score(
    y_test,
    y_pred
)


# ============================================================
# 11. DISPLAY PERFORMANCE
# ============================================================

print("\n========================================")
print("       MODEL VALIDATION RESULTS")
print("========================================")

print(
    "MAE  :",
    round(mae, 4),
    "W"
)

print(
    "RMSE :",
    round(rmse, 4),
    "W"
)

print(
    "R²   :",
    round(r2, 4)
)

print(
    "R² Percentage:",
    round(r2 * 100, 2),
    "%"
)


# ============================================================
# 12. SAMPLE ACTUAL VS PREDICTED VALUES
# ============================================================

comparison = pd.DataFrame({

    "Timestamp":
        data.loc[
            test_mask,
            "Timestamp"
        ].values,

    "Actual Power(W)":
        y_test.values,

    "Predicted Power(W)":
        y_pred

})


print("\n========================================")
print("      SAMPLE ACTUAL VS PREDICTED")
print("========================================")

print(
    comparison.head(15).to_string(
        index=False
    )
)


# ============================================================
# 13. SAVE COMPARISON DATA
# ============================================================

comparison.to_csv(
    "June_2025_Actual_vs_Predicted.csv",
    index=False
)


print(
    "\nComparison data saved successfully!"
)

print(
    "File: June_2025_Actual_vs_Predicted.csv"
)


# ============================================================
# 14. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(
    figsize=(12, 6)
)


plt.plot(

    y_test.values[:200],

    label="Actual PV Power",

    linewidth=2

)


plt.plot(

    y_pred[:200],

    label="Predicted PV Power",

    linewidth=2

)


plt.xlabel(
    "Testing Samples"
)


plt.ylabel(
    "PV Power (W)"
)


plt.title(
    "Actual vs Predicted PV Power - June 2025"
)


plt.legend()


plt.grid(
    True
)


plt.tight_layout()


# ============================================================
# 15. SAVE GRAPH
# ============================================================

plt.savefig(

    "June_2025_Actual_vs_Predicted.png",

    dpi=300,

    bbox_inches="tight"

)


print(
    "Graph saved successfully!"
)

print(
    "File: June_2025_Actual_vs_Predicted.png"
)


# ============================================================
# 16. SHOW GRAPH
# ============================================================

plt.show()


# ============================================================
# 17. FINAL STATUS
# ============================================================

print("\n========================================")
print("       VALIDATION COMPLETED")
print("========================================")

print(
    "Random Forest R²:",
    round(r2 * 100, 2),
    "%"
)

print(
    "MAE:",
    round(mae, 4),
    "W"
)

print(
    "RMSE:",
    round(rmse, 4),
    "W"
)

print("========================================")