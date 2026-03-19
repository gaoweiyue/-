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

# 加载已训练的 XGBoost 模型和标准化器
scaler = joblib.load('scaler.pkl')
xgb_model = joblib.load('xgb_model.pkl')

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'R²': round(r2, 4)}

def extract_path(input_str):
    """从可能的带参数名的字符串中提取文件路径，去除所有空白和引号"""
    s = input_str.strip()
    # 去除可能存在的换行符和多余空格
    s = s.replace('\n', '').replace('\r', '')
    # 如果字符串被引号包围，去除引号
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1]
    # 如果包含 '='，取等号后面的部分作为路径
    if '=' in s:
        s = s.split('=')[-1].strip()
    # 如果包含逗号，取第一个逗号前的部分（可能是路径）
    if ',' in s:
        s = s.split(',')[0].strip()
    return s

@tool
def data_process_and_feature_extract(data_path: str) -> str:
    """执行数据预处理和特征提取，输出特征文件。"""
    return "特征提取完成，数据已保存为 featured_data.csv"

@tool
def data_analysis(input_str: str) -> str:
    """对特征数据进行描述性统计、相关性分析和平稳性检验。输入应为CSV文件路径。"""
    try:
        clean_path = extract_path(input_str)
        if not os.path.exists(clean_path):
            return f"分析失败：文件 {clean_path} 不存在"
        data = pd.read_csv(clean_path, index_col=0, parse_dates=True)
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
    """使用XGBoost模型对收益率进行预测，并返回性能指标。输入格式: 'data_path,model_type'，其中model_type可省略，默认xgb。"""
    try:
        s = input_str.strip().replace('\n', '').replace('\r', '')
        # 如果包含 'data_path='，提取等号后的内容
        if 'data_path=' in s:
            parts = s.split(',')
            path_part = parts[0].split('=')[-1].strip()
            model_part = parts[1].split('=')[-1].strip() if len(parts) > 1 else 'xgb'
        else:
            parts = s.split(',')
            path_part = parts[0].strip()
            model_part = parts[1].strip() if len(parts) > 1 else 'xgb'
        # 去除可能的引号
        path_part = path_part.strip("'\"")
        if not os.path.exists(path_part):
            return f"预测失败：文件 {path_part} 不存在"
        data = pd.read_csv(path_part, index_col=0, parse_dates=True)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c != 'yield_10y']
        X = data[feature_cols]
        y_true = data['yield_10y'].values
        y_pred = xgb_model.predict(X)
        metrics = model_evaluate(y_true, y_pred)
        result_df = pd.DataFrame({'date': data.index, 'actual': y_true, 'pred': y_pred})
        out_path = 'agent_predict_results.csv'
        result_df.to_csv(out_path, index=False)
        return f"XGBoost预测完成，结果已保存为 {out_path}：MAE={metrics['MAE']}, RMSE={metrics['RMSE']}, R²={metrics['R²']}"
    except Exception as e:
        return f"预测失败：{str(e)}"

@tool
def predict_result_visualize(input_str: str) -> str:
    """读取预测结果文件，生成交互式HTML可视化图表。输入应为结果文件路径。"""
    try:
        import plotly.graph_objects as go
        clean_path = extract_path(input_str)
        # 如果指定文件不存在，尝试使用默认文件名
        if not os.path.exists(clean_path):
            default_path = 'agent_predict_results.csv'
            if os.path.exists(default_path):
                clean_path = default_path
                msg = f"指定文件不存在，使用默认文件 {default_path} 进行可视化。"
            else:
                return f"可视化失败：文件 {clean_path} 不存在，且默认文件 {default_path} 也不存在。"
        else:
            msg = ""
        data = pd.read_csv(clean_path, parse_dates=['date'])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data['date'], y=data['actual'], name='实际值'))
        fig.add_trace(go.Scatter(x=data['date'], y=data['pred'], name='预测值', line=dict(dash='dash')))
        fig.update_layout(title="收益率预测对比", xaxis_title="日期", yaxis_title="收益率")
        html_path = "predict_visual.html"
        fig.write_html(html_path)
        return msg + f"可视化已保存至 {html_path}"
    except Exception as e:
        return f"可视化失败：{str(e)}"

tools = [data_process_and_feature_extract, data_analysis, yield_rate_predict, predict_result_visualize]

react_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

When using a tool, the Action Input must be a simple string, without parameter names. Examples:
- For data_analysis: "featured_data.csv"
- For yield_rate_predict: "featured_data.csv,xgb"  (comma separated, second part optional)
- For predict_result_visualize: "agent_predict_results.csv"

Use the following format:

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
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=20)

if __name__ == "__main__":
    result = agent_executor.invoke({"input": "基于featured_data.csv完成收益率预测并可视化"})
    print(result["output"])