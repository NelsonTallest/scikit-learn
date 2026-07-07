"""
====================================================
Responsive Diabetes Prediction with Ridge Regression
====================================================

Improvements:
-------------
1. Uses all 10 diabetes features.
2. Standardizes data.
3. Uses Ridge Regression with hyperparameter tuning.
4. Compares Linear Regression and Ridge.
5. Produces responsive visualizations.
6. Includes residual analysis.
7. Includes feature importance analysis.
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================================
# Global Responsive Plot Settings
# ==========================================================

plt.style.use("default")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# ==========================================================
# Load Dataset
# ==========================================================

diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target

feature_names = diabetes.feature_names

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(f"Samples : {X.shape[0]}")
print(f"Features: {X.shape[1]}")

# ==========================================================
# Train/Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================================
# Linear Regression Baseline
# ==========================================================

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_pred = linear_pipeline.predict(X_test)

linear_mse = mean_squared_error(y_test, linear_pred)
linear_rmse = np.sqrt(linear_mse)
linear_r2 = r2_score(y_test, linear_pred)

# ==========================================================
# Ridge Regression with Hyperparameter Tuning
# ==========================================================

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

param_grid = {
    "model__alpha": [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100,
        1000
    ]
}

grid_search = GridSearchCV(
    ridge_pipeline,
    param_grid,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

ridge_pred = best_model.predict(X_test)

ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(ridge_mse)
ridge_r2 = r2_score(y_test, ridge_pred)

# ==========================================================
# Results
# ==========================================================

print("\n" + "=" * 60)
print("LINEAR REGRESSION")
print("=" * 60)

print(f"MSE  : {linear_mse:.2f}")
print(f"RMSE : {linear_rmse:.2f}")
print(f"R²   : {linear_r2:.4f}")

print("\n" + "=" * 60)
print("BEST RIDGE REGRESSION")
print("=" * 60)

print(f"Best Alpha : {grid_search.best_params_['model__alpha']}")
print(f"MSE        : {ridge_mse:.2f}")
print(f"RMSE       : {ridge_rmse:.2f}")
print(f"R²         : {ridge_r2:.4f}")

# ==========================================================
# Prediction Samples
# ==========================================================

print("\n" + "=" * 60)
print("ACTUAL VS PREDICTED")
print("=" * 60)

for actual, pred in zip(y_test[:10], ridge_pred[:10]):
    print(
        f"Actual: {actual:6.1f} | "
        f"Predicted: {pred:6.1f}"
    )

# ==========================================================
# Responsive Plot: Actual vs Predicted
# ==========================================================

fig, ax = plt.subplots(
    1,
    2,
    figsize=(14, 6),
    constrained_layout=True
)

# Linear

ax[0].scatter(
    y_test,
    linear_pred,
    s=60,
    alpha=0.7,
    edgecolor="black"
)

ax[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2,
    linestyle="--"
)

ax[0].set_title(
    f"Linear Regression\nR² = {linear_r2:.3f}"
)
ax[0].set_xlabel("Actual Values")
ax[0].set_ylabel("Predicted Values")
ax[0].grid(alpha=0.3)

# Ridge

ax[1].scatter(
    y_test,
    ridge_pred,
    s=60,
    alpha=0.7,
    edgecolor="black",
    color="green"
)

ax[1].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2,
    linestyle="--"
)

ax[1].set_title(
    f"Ridge Regression\nR² = {ridge_r2:.3f}"
)
ax[1].set_xlabel("Actual Values")
ax[1].set_ylabel("Predicted Values")
ax[1].grid(alpha=0.3)

plt.show()

# ==========================================================
# Residual Analysis
# ==========================================================

residuals = y_test - ridge_pred

fig, ax = plt.subplots(
    figsize=(10, 5),
    constrained_layout=True
)

ax.scatter(
    ridge_pred,
    residuals,
    s=60,
    alpha=0.7,
    edgecolor="black"
)

ax.axhline(
    y=0,
    color="red",
    linestyle="--",
    linewidth=2
)

ax.set_title("Residual Analysis")
ax.set_xlabel("Predicted Values")
ax.set_ylabel("Residuals")
ax.grid(alpha=0.3)

plt.show()

# ==========================================================
# Feature Importance
# ==========================================================

ridge_model = best_model.named_steps["model"]

coefficients = ridge_model.coef_

sorted_idx = np.argsort(np.abs(coefficients))[::-1]

sorted_features = np.array(feature_names)[sorted_idx]
sorted_coefficients = coefficients[sorted_idx]

fig, ax = plt.subplots(
    figsize=(12, 6),
    constrained_layout=True
)

colors = [
    "steelblue" if coef >= 0 else "tomato"
    for coef in sorted_coefficients
]

bars = ax.bar(
    sorted_features,
    sorted_coefficients,
    color=colors
)

ax.set_title("Feature Importance (Ridge Coefficients)")
ax.set_ylabel("Coefficient Value")
ax.grid(axis="y", alpha=0.3)

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right"
)

plt.show()

# ==========================================================
# R² Comparison Plot
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8, 5),
    constrained_layout=True
)

models = ["Linear", "Ridge"]

scores = [
    linear_r2,
    ridge_r2
]

bars = ax.bar(
    models,
    scores,
    color=["orange", "green"]
)

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height:.3f}",
        xy=(
            bar.get_x() + bar.get_width()/2,
            height
        ),
        ha="center",
        va="bottom"
    )

ax.set_ylim(0, 1)

ax.set_ylabel("R² Score")
ax.set_title("Model Performance Comparison")
ax.grid(axis="y", alpha=0.3)

plt.show()