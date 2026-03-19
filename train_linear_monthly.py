# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 07:24:13 2026

@author: 余葵
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

# 加载数据
X_train, y_train, X_val, y_val, X_test, y_test = joblib.load('dataset_monthly.pkl')
print(f"训练集样本数: {len(X_train)}, 特征数: {X_train.shape[1]}")

# 强制数值类型
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

# 时间序列交叉验证
tscv = TimeSeriesSplit(n_splits=3)  # 样本少，减少折数
lr = LinearRegression()

# 交叉验证得分
cv_scores = cross_val_score(lr, X_train, y_train, cv=tscv, scoring='r2')
print(f"交叉验证R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 训练并评估
lr.fit(X_train, y_train)
y_pred_val = lr.predict(X_val)
y_pred_test = lr.predict(X_test)
print("验证集性能:", model_evaluate(y_val, y_pred_val))
print("测试集性能:", model_evaluate(y_test, y_pred_test))

joblib.dump(lr, 'linear_monthly.pkl')