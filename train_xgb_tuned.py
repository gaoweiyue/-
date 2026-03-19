# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 07:24:15 2026

@author: 余葵
"""

# train_xgb_tuned.py
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

X_train, y_train, X_val, y_val, X_test, y_test = joblib.load('dataset_monthly.pkl')
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

tscv = TimeSeriesSplit(n_splits=3)
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    learning_rate=0.01,
    max_depth=3,
    n_estimators=50,
    reg_lambda=1.0,    # L2正则
    reg_alpha=0.1,     # L1正则
    subsample=0.7
)

# 可进一步微调上述参数，这里直接使用预设
xgb_model.fit(X_train, y_train)

# 交叉验证（手动计算平均R²）
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=tscv, scoring='r2')
print(f"交叉验证R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

y_pred_val = xgb_model.predict(X_val)
y_pred_test = xgb_model.predict(X_test)
print("验证集性能:", model_evaluate(y_val, y_pred_val))
print("测试集性能:", model_evaluate(y_test, y_pred_test))

joblib.dump(xgb_model, 'xgb_tuned_monthly.pkl')