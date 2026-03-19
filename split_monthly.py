# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 05:55:28 2026

@author: 余葵
"""

import pandas as pd
import joblib

def split_monthly(input_file='featured_monthly.csv'):
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    feature_cols = [c for c in df.columns if c != 'yield_10y']
    target = 'yield_10y'
    
    total = len(df)
    train_end = int(total * 0.7)
    val_end = int(total * 0.85)  # 70%训练，15%验证，15%测试
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    X_train, y_train = train_df[feature_cols], train_df[target]
    X_val, y_val = val_df[feature_cols], val_df[target]
    X_test, y_test = test_df[feature_cols], test_df[target]
    
    joblib.dump((X_train, y_train, X_val, y_val, X_test, y_test), 'dataset_monthly.pkl')
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test

if __name__ == "__main__":
    split_monthly()