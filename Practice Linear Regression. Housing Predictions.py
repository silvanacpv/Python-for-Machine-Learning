# Import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Create dataset (small example)
# Features: Size (sq ft), Rooms
# Target: Price ($1000s)
data = pd.DataFrame({
    'Size': [50, 60, 80, 100, 120, 150],
    'Rooms': [1, 1, 2, 2, 3, 3],
    'Price': [150, 180, 200, 250, 280, 310]
})

# Split data into features (X) and target (y)
X = data[['Size', 'Rooms']]   # Features
y = data['Price']             # Target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)  # Train model

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))

# Plot predictions vs actual
plt.scatter(X_test['Size'], y_test, color='blue', label='Actual Price')
plt.scatter(X_test['Size'], y_pred, color='red', label='Predicted Price')
plt.xlabel('Size (sq ft)')
plt.ylabel('Price ($1000s)')
plt.title('Linear Regression: House Prices')
plt.legend()
plt.show()
