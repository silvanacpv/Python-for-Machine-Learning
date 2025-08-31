# Linear Regression
# Date: 30/08/2025

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Simple dataset
X = np.array([[1], [2], [3]])  # Feature
y = np.array([2, 3, 5])        # Target

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Mostrar coeficientes
print("Intercept (β0):", model.intercept_)
print("Coefficient (β1):", model.coef_)

# Predicciones en los datos originales
y_pred = model.predict(X)

# Graficar
plt.scatter(X, y, color='blue', label='Original Points')  # puntos originales
plt.plot(X, y_pred, color='red', label='Regression Line') # recta predicha
plt.xlabel('x')
plt.ylabel('y')
plt.title('Linear Regression Fit')
plt.legend()
plt.show()
