# Sales Forecasting Model - Future Interns Task 1

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------------
# 1. Load Dataset
# -------------------------------
# Load the real sales dataset CSV file

df = pd.read_csv("sales_data.csv")

# -------------------------------
# 2. Data Cleaning
# -------------------------------
# Convert date column to datetime format

df["date"] = pd.to_datetime(df["date"])

# -------------------------------
# 3. Feature Engineering
# -------------------------------
# Extract time-based features from date

df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["weekday"] = df["date"].dt.weekday

# -------------------------------
# 4. Define Features and Target
# -------------------------------
X = df[["day", "month", "year", "weekday"]]
y = df["sales"]

# -------------------------------
# 5. Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# 7. Predictions
# -------------------------------
predictions = model.predict(X_test)

# -------------------------------
# 8. Model Evaluation
# -------------------------------
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("Model Evaluation")
print("MAE:", mae)
print("RMSE:", rmse)

# -------------------------------
# 9. Forecast Future Sales
# -------------------------------
# Predict sales for the next 30 days

future_dates = pd.date_range(start=df["date"].max(), periods=30)

future_df = pd.DataFrame({
    "day": future_dates.day,
    "month": future_dates.month,
    "year": future_dates.year,
    "weekday": future_dates.weekday
})

future_sales = model.predict(future_df)

# -------------------------------
# 10. Visualization
# -------------------------------
# Plot historical sales and forecast

plt.figure(figsize=(10,5))

plt.plot(df["date"], df["sales"], label="Historical Sales")
plt.plot(future_dates, future_sales, label="Forecast Sales", linestyle="dashed")

plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Sales Forecast")
plt.legend()

plt.savefig("sales_forecast.png")  # saves the graph
plt.show()
