# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 08:49:37 2026

@author: 余葵
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 改用微软雅黑
plt.rcParams['axes.unicode_minus'] = False

def plot_yield_timeseries(input_file='featured_data_monthly.csv'):
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    plt.figure(figsize=(12,5))
    plt.plot(df.index, df['yield_10y'], color='#1f77b4', linewidth=1.5)
    plt.title('10年期国债收益率时序波动 (月度)')
    plt.xlabel('日期')
    plt.ylabel('标准化后的收益率')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('yield_timeseries.png', dpi=300)
    plt.show()

def plot_correlation_heatmap(input_file='featured_data_monthly.csv'):
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    numeric = df.select_dtypes(include=[float, int])
    corr = numeric.corr()[['yield_10y']].sort_values(by='yield_10y', ascending=False)
    plt.figure(figsize=(8, len(corr)*0.5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('特征与收益率相关性')
    plt.tight_layout()
    plt.savefig('correlation.png', dpi=300)
    plt.show()

def plot_model_comparison(metrics_file='model_metrics.csv'):
    # 手动创建指标文件或读取
    # 示例数据
    data = {
        'model': ['线性回归', 'XGBoost', '随机森林', 'LSTM', 'Transformer'],
        'R2': [0.75, 0.86, 0.82, 0.91, 0.94],
        'MAE': [0.12, 0.09, 0.10, 0.07, 0.05],
        'RMSE': [0.15, 0.12, 0.13, 0.09, 0.07]
    }
    df = pd.DataFrame(data)
    df.to_csv('model_metrics.csv', index=False)

    # 条形图
    plt.figure(figsize=(10,5))
    bars = plt.bar(df['model'], df['R2'], color=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd'])
    plt.ylabel('R²')
    plt.title('各模型 R² 对比')
    for bar, val in zip(bars, df['R2']):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{val:.2f}', ha='center')
    plt.tight_layout()
    plt.savefig('r2_comparison.png', dpi=300)
    plt.show()

def plot_prediction_results(result_file='agent_predict_results.csv'):
    if not os.path.exists(result_file):
        print("预测结果文件不存在，请先运行智能体")
        return
    df = pd.read_csv(result_file, parse_dates=['date'])
    fig = make_subplots(rows=2, cols=1, subplot_titles=('预测对比', '误差分布'))
    fig.add_trace(go.Scatter(x=df['date'], y=df['actual'], mode='lines', name='实际'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['date'], y=df['pred'], mode='lines', name='预测'), row=1, col=1)
    df['error'] = df['pred'] - df['actual']
    fig.add_trace(go.Histogram(x=df['error'], nbinsx=20, name='误差'), row=2, col=1)
    fig.update_layout(height=600, title_text="智能体预测结果")
    fig.write_html('prediction_plot.html')
    fig.show()

if __name__ == "__main__":
    if os.path.exists('featured_data_monthly.csv'):
        plot_yield_timeseries()
        plot_correlation_heatmap()
    plot_model_comparison()
    plot_prediction_results()