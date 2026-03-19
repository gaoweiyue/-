# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 15:52:03 2026

@author: 余葵
"""

# train_ridge.py
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

# 加载数据
X_train, y_train, X_val, y_val, X_test, y_test = joblib.load('dataset_monthly.pkl')
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

# 时间序列交叉验证
tscv = TimeSeriesSplit(n_splits=3)

# 岭回归（自动选择alpha）
alphas = [0.1, 1.0, 10.0, 100.0]
ridge = RidgeCV(alphas=alphas, cv=tscv, scoring='r2')
ridge.fit(X_train, y_train)

print(f"最优alpha: {ridge.alpha_}")
print(f"交叉验证R²: {ridge.best_score_:.4f}")

# 验证与测试
y_pred_val = ridge.predict(X_val)
y_pred_test = ridge.predict(X_test)
print("验证集性能:", model_evaluate(y_val, y_pred_val))
print("测试集性能:", model_evaluate(y_test, y_pred_test))

joblib.dump(ridge, 'ridge_monthly.pkl')