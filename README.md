# California Housing Price Prediction

A regression pipeline built from scratch using NumPy to predict California
housing prices, implementing three distinct mathematical perspectives.

## Overview

All regression models are implemented manually without scikit-learn,
covering Numerical, Gradient Descent, and Statistical approaches.

## Implementations

- **Numerical** — RegularizedSimpleRegression (Normal Equations / OLS)
- **ML / Gradient Descent** — MultiLinearRegressionGD (batch GD, multiple features)
- **Statistical** — SimpleLinearRegressionStat (method of moments)

All three support Ridge (L2) and Lasso (L1) regularization.

## Dataset

California Housing Dataset (Kaggle / 1990 US Census)
20,000+ records | Target: median_house_value

## Preprocessing

- Median imputation for missing values
- IQR outlier clipping (Winsorization)
- One-hot encoding for categorical features
- Feature engineering (rooms_per_household, etc.)
- StandardScaler normalization
- Log transformation of target variable

## Model Comparison

| Specification | R² Score |
|---|---|
| Full Model (all features) | ~0.70 |
| Domain-Based (7 features) | ~0.63-0.65 |
| Single Predictor (median_income) | ~0.46 |

## Visualizations (Plotly)

- Correlation heatmap
- Regression scatter plot
- Gradient descent convergence plot
- Residual plots
- Coefficient bar chart
