# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 02:55:38 2026

@author: 余葵
"""

import os
import re
import pandas as pd
import numpy as np
import joblib
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

load_dotenv()
API_KEY = "8858e3fbaef74a0289425b9534148d44.XWG0riPXiO2D17zO"
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"

llm = ChatOpenAI(
    model="glm-4-flash",
    openai_api_key=API_KEY,
    openai_api_base=BASE_URL,
    temperature=0.1,
    streaming=True
)

# ========== 加载已训练的模型 ==========
linear_model = joblib.load('linear_monthly.pkl') if os.path.exists('linear_monthly.pkl') else None
ridge_model = joblib.load('ridge_monthly.pkl') if os.path.exists('ridge_monthly.pkl') else None
xgb_model = joblib.load('xgb_tuned_monthly.pkl') if os.path.exists('xgb_tuned_monthly.pkl') else None
# 可根据需要加载其他模型

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

def clean_input(s):
    """清理输入字符串，去除引号、换行符和多余字符"""
    s = s.strip()
    s = s.replace('\n', '').replace('\r', '')
    # 去除首尾的引号
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1]
    # 去除可能残留的 'Observation' 字样
    s = s.replace('Observation', '').strip()
    return s

@tool
def data_process_and_feature_extract(data_path: str) -> str:
    """数据预处理与特征提取（此处返回模拟信息，实际可调用外部脚本）"""
    path = clean_input(data_path)
    # 实际应用中可调用预处理脚本生成 featured_monthly.csv
    return "特征提取完成，数据已保存为 featured_monthly.csv"

@tool
def data_analysis(input_str: str) -> str:
    """数据分析：描述性统计、相关性、平稳性检验"""
    try:
        path = clean_input(input_str)
        if not os.path.exists(path):
            path = 'featured_monthly.csv'
        data = pd.read_csv(path, index_col=0, parse_dates=True)
        numeric_data = data.select_dtypes(include=[np.number])
        stats = numeric_data.describe().round(4).to_string()
        corr = numeric_data.corr()['yield_10y'].sort_values(ascending=False).round(4).to_string()
        from statsmodels.tsa.stattools import adfuller
        adf = adfuller(data['yield_10y'].dropna())
        adf_result = f"ADF p值：{adf[1]:.4f}，{'平稳' if adf[1]<0.05 else '非平稳'}"
        return f"统计描述：\n{stats}\n\n与收益率相关性：\n{corr}\n\n平稳性：{adf_result}"
    except Exception as e:
        return f"分析失败：{str(e)}"

@tool
def yield_rate_predict(input_str: str) -> str:
    """
    收益率预测。输入格式: 'data_path,model_type'
    model_type 可选: linear / ridge / xgb （默认 linear）
    """
    try:
        s = clean_input(input_str)
        # 解析路径和模型类型
        parts = s.split(',')
        path = parts[0].strip()
        if len(parts) > 1:
            model_type = parts[1].strip().lower()
        else:
            model_type = 'linear'

        # 如果路径不存在，尝试默认文件
        if not os.path.exists(path):
            path = 'featured_monthly.csv'
            if not os.path.exists(path):
                return f"预测失败：数据文件 {path} 不存在"

        # 读取数据
        data = pd.read_csv(path, index_col=0, parse_dates=True)
        # 特征列：排除目标变量 yield_10y
        feature_cols = [c for c in data.select_dtypes(include=[np.number]).columns if c != 'yield_10y']
        X = data[feature_cols]
        y_true = data['yield_10y']

        # 根据模型类型选择模型
        if model_type == 'linear' and linear_model is not None:
            y_pred = linear_model.predict(X)
            model_name = "线性回归"
        elif model_type == 'ridge' and ridge_model is not None:
            y_pred = ridge_model.predict(X)
            model_name = "岭回归"
        elif model_type == 'xgb' and xgb_model is not None:
            y_pred = xgb_model.predict(X)
            model_name = "XGBoost"
        else:
            return f"不支持的模型类型或模型未加载: {model_type}"

        metrics = model_evaluate(y_true, y_pred)
        result = pd.DataFrame({'date': data.index, 'actual': y_true, 'pred': y_pred})
        out_path = 'agent_predict_results.csv'
        result.to_csv(out_path, index=False)
        return f"{model_name} 预测完成，结果已保存为 {out_path}：MAE={metrics['MAE']}, RMSE={metrics['RMSE']}, R²={metrics['R²']}"
    except Exception as e:
        return f"预测失败：{str(e)}"

@tool
def predict_result_visualize(input_str: str) -> str:
    """可视化预测结果。输入应为结果文件路径，默认使用 agent_predict_results.csv"""
    try:
        import plotly.graph_objects as go
        path = clean_input(input_str)
        if not os.path.exists(path):
            path = 'agent_predict_results.csv'
            if not os.path.exists(path):
                return "可视化失败：未找到预测结果文件"
        data = pd.read_csv(path, parse_dates=['date'])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data['date'], y=data['actual'], name='实际值'))
        fig.add_trace(go.Scatter(x=data['date'], y=data['pred'], name='预测值', line=dict(dash='dash')))
        fig.update_layout(title="收益率预测对比", xaxis_title="日期", yaxis_title="收益率")
        fig.write_html("predict_visual.html")
        return "可视化已保存至 predict_visual.html"
    except Exception as e:
        return f"可视化失败：{str(e)}"

tools = [data_process_and_feature_extract, data_analysis, yield_rate_predict, predict_result_visualize]

react_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

When using a tool, the Action Input must be a simple string without extra quotes. Examples:
- For data_analysis: "featured_monthly.csv"
- For yield_rate_predict: "featured_monthly.csv,linear" (or "featured_monthly.csv,ridge", "featured_monthly.csv,xgb")
- For predict_result_visualize: "agent_predict_results.csv"

Use the format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action (a string)
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

prompt = PromptTemplate.from_template(react_template)

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=5)

if __name__ == "__main__":
    result = agent_executor.invoke({"input": "基于featured_monthly.csv使用岭回归模型预测收益率并可视化"})
    print(result["output"])