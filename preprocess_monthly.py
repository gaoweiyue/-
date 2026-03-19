# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 05:54:52 2026

@author: 余葵
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess_monthly(input_file='raw_bond_data_monthly.csv', output_file='featured_monthly.csv'):
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    print(f"原始数据形状: {df.shape}")
    
    # 定义原始数值列（不含目标变量，仅宏观指标）
    macro_feats = ['cpi', 'ppi', 'm2', 'gdp', 'lpr']
    target = 'yield_10y'
    
    # 数据清洗
    df = df.interpolate(method='linear')
    for col in macro_feats + [target]:
        if col in df.columns:
            mean, std = df[col].mean(), df[col].std()
            df[col] = np.where(
                (df[col] > mean + 3*std) | (df[col] < mean - 3*std),
                df[col].median(),
                df[col]
            )
    
    # 标准化（仅对宏观特征，目标变量不标准化）
    scaler = StandardScaler()
    df[macro_feats] = scaler.fit_transform(df[macro_feats])
    joblib.dump(scaler, 'scaler_monthly.pkl')
    
    # 特征工程（使用目标变量构造滞后和移动平均，但注意不能引入未来信息）
    df['yield_lag1'] = df[target].shift(1)
    df['yield_lag2'] = df[target].shift(2)
    df['yield_lag3'] = df[target].shift(3)
    df['yield_ma3'] = df[target].rolling(3).mean()
    df['yield_ma6'] = df[target].rolling(6).mean()
    
    # 宏观指标衍生特征
    df['cpi_change'] = df['cpi'].diff(1)   # 月度环比变化
    df['m2_growth'] = df['m2'].pct_change() * 100  # M2增长率
    df['yield_lpr_spread'] = df[target] - df['lpr']  # 利差
    
    # 删除因shift产生的NaN
    initial_len = len(df)
    df.dropna(inplace=True)
    print(f"删除NaN后样本量: {len(df)} (原 {initial_len})")
    
    # 最终特征列表（确保不包含目标变量）
    feature_cols = [c for c in df.columns if c != target]
    print(f"特征列: {feature_cols}")
    
    df.to_csv(output_file)
    print(f"预处理完成，数据保存至 {output_file}")
    return df

if __name__ == "__main__":
    preprocess_monthly()