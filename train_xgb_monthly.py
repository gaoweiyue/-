# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 07:24:15 2026

@author: 余葵
"""

import os
temp_dir = 'C:/temp'
os.environ['TEMP'] = temp_dir
os.environ['TMP'] = temp_dir
if not os.path.exists(temp_dir):
    os.makedirs(temp_dir)

import xgboost as xgb
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

X_train, y_train, X_val, y_val, X_test, y_test = joblib.load('dataset_split_monthly.pkl')
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

tscv = TimeSeriesSplit(n_splits=3)  # 样本少，减少折数
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
param_grid = {
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3,5,7],
    'n_estimators': [50,100,200],
    'subsample': [0.7,0.8,0.9]
}
grid = GridSearchCV(xgb_model, param_grid, cv=tscv, scoring='r2', n_jobs=1, verbose=1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("最优参数:", grid.best_params_)
print("交叉验证平均R²:", grid.best_score_)

y_pred_test = best.predict(X_test)
print("XGBoost测试集性能:", model_evaluate(y_test, y_pred_test))
joblib.dump(best, 'xgb_model_monthly.pkl')