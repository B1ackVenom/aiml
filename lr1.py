import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Labelled dataset: study hours (feature) and marks (target)
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
marks = np.array([34, 40, 45, 52, 56, 63, 69, 75, 82, 86])

# Split into 80% training and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    hours, marks, test_size=0.2, random_state=42
)

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data and evaluate performance
y_pred = model.predict(X_test)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")
print(f"Slope (w): {model.coef_[0]:.4f}")
print(f"Intercept (b): {model.intercept_:.4f}")
print("Actual   :", y_test)
print("Predicted:", np.round(y_pred, 2))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

# Predict marks for new study hours
new_hours = np.array([[4.5], [11]])
print("Predicted marks for 4.5 h and 11 h:", np.round(model.predict(new_hours), 2))

# Plot actual data points and fitted regression line
plt.scatter(hours, marks, color="blue", label="Actual Data")
plt.plot(hours, model.predict(hours), color="red", label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear Regression: Study Hours vs Marks")
plt.legend()
plt.grid(True)
plt.show()
