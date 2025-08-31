# Spanish:
# Cálculo manual de los coeficientes de la regresión lineal usando la fórmula de mínimos cuadrados.
# Se calculan los valores predichos por la recta de regresión y se genera la gráfica para comparar con los datos originales.
# Este procedimiento es equivalente a entrenar un modelo de LinearRegression con fit y luego predecir con predict().

# English:
# Manual calculation of the linear regression coefficients using the ordinary least squares formula.
# The predicted values from the regression line are calculated and plotted to compare with the original data.
# This procedure is equivalent to training a LinearRegression model with fit and then predicting with predict().

# Date: 30/08/2025

# Import libraries
import numpy as np
import matplotlib.pyplot as plt

# Small dataset
X = np.array([1, 2, 3]).reshape(-1, 1)  # Feature
y = np.array([2, 3, 5])                 # Target

# Calculate coefficients manually (like before)
beta_1 = np.sum((X.flatten() - X.mean()) * (y - y.mean())) / np.sum((X.flatten() - X.mean())**2)
beta_0 = y.mean() - beta_1 * X.mean()

# Predictions using the regression line
y_pred = beta_0 + beta_1 * X.flatten()

# Plotting
plt.scatter(X, y, color='blue', label='Original Points')   # original data points
plt.plot(X, y_pred, color='red', label='Regression Line')  # predicted regression line
plt.xlabel('x')
plt.ylabel('y')
plt.title('Linear Regression Fit')
plt.legend()
plt.show()
