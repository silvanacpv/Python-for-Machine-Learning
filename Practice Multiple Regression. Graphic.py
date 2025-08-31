# Multiple Regression: with two characteristics
# Date: 30/08/2025

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression

# Data: X1, X2
X = np.array([[1, 2],
              [2, 3],
              [3, 5],
              [4, 7]])
y = np.array([3, 4, 6, 8])

# Model
model = LinearRegression()
model.fit(X, y)

# Prepare regression surface
x1_surf, x2_surf = np.meshgrid(np.linspace(1,4,10), np.linspace(2,7,10))
y_surf = model.intercept_ + model.coef_[0]*x1_surf + model.coef_[1]*x2_surf

# 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:,0], X[:,1], y, color='blue', label='Original Points')
ax.plot_surface(x1_surf, x2_surf, y_surf, color='red', alpha=0.5)
ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('y')
plt.show()
