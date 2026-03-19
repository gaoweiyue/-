# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 02:54:57 2026

@author: 余葵
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from agent_core import agent_executor
import os
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="固定收益产品收益率预测智能体", layout="wide")
st.title("📈 交易所固定收益产品收益率预测智能体")

with st.sidebar:
    menu = st.radio("功能", ["数据上传与预处理", "数据分析", "收益率预测", "结果可视化", "智能问答"])
    st.markdown("---")
    st.header("预测参数设置")
    bond_type = st.selectbox(
        "选择固定收益产品",
        ["10年期国债(010107)", "5年期国债", "30年期国债"]
    )
    predict_period = st.slider("预测周期(月)", min_value=1, max_value=6, value=1)
    st.markdown("---")
    st.caption("西南财经大学 大数据管理与应用专业 毕业设计")
st.caption("作者：高溦悦 学号：42227035")

# ---------- 数据上传与预处理 ----------
if menu == "数据上传与预处理":
    st.header("📂 数据上传与预处理")
    uploaded = st.file_uploader("上传原始数据CSV", type="csv")
    if uploaded:
        with open("uploaded_raw.csv", "wb") as f:
            f.write(uploaded.getbuffer())
        st.success("上传成功")
        if st.button("执行预处理"):
            with st.spinner("处理中..."):
                res = agent_executor.invoke({"input": "基于uploaded_raw.csv完成数据预处理与特征提取"})
                output = res["output"]
                if "失败" in output:
                    st.error(output)
                else:
                    st.success(output)
            if os.path.exists("featured_data.csv"):
                df = pd.read_csv("featured_data.csv", index_col=0, parse_dates=True)
                st.dataframe(df.head())
                st.caption(f"数据形状：{df.shape}")

# ---------- 数据分析（自动排除非数值列）----------
elif menu == "数据分析":
    st.header("📊 数据分析")
    if not os.path.exists("featured_data_monthly.csv"):
        st.warning("请先完成数据预处理")
    else:
        data = pd.read_csv("featured_data_monthly.csv", index_col=0, parse_dates=True)
        numeric_data = data.select_dtypes(include=[np.number])
        with st.expander("基础统计描述", expanded=True):
            st.dataframe(numeric_data.describe().round(4))
        with st.expander("特征与收益率相关性"):
            if 'yield_10y' in numeric_data.columns:
                corr = numeric_data.corr()['yield_10y'].sort_values(ascending=False).round(4)
                st.dataframe(pd.DataFrame(corr).T)
            else:
                st.error("数据中未找到收益率列 'yield_10y'")
        with st.expander("平稳性检验 (ADF)"):
            if 'yield_10y' in data.columns:
                adf = adfuller(data['yield_10y'].dropna())
                st.write(f"ADF统计量: {adf[0]:.4f}")
                st.write(f"p值: {adf[1]:.4f}")
                st.write("结论:", "平稳" if adf[1] < 0.05 else "非平稳")
            else:
                st.error("数据中未找到收益率列")
        st.subheader("特征相关性热力图")
        corr_matrix = numeric_data.corr()
        fig = go.Figure(data=go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.columns, colorscale='RdBu', zmid=0))
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)


# ---------- 收益率预测（直接读取预测结果）----------
elif menu == "收益率预测":
    st.header("🔮 收益率预测结果")
    if not os.path.exists("agent_predict_results.csv"):
        st.warning("请先执行预测（可通过数据上传与预处理后的默认预测，或运行 agent_core.py 生成）")
    else:
        df = pd.read_csv("agent_predict_results.csv", parse_dates=['date'])
        st.dataframe(df)
        st.download_button("下载预测结果", df.to_csv(index=False), "predict_results.csv")
        if 'actual' in df.columns and 'pred' in df.columns:
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            mae = mean_absolute_error(df['actual'], df['pred'])
            rmse = np.sqrt(mean_squared_error(df['actual'], df['pred']))
            r2 = r2_score(df['actual'], df['pred'])
            col1, col2, col3 = st.columns(3)
            col1.metric("MAE", f"{mae:.4f}")
            col2.metric("RMSE", f"{rmse:.4f}")
            col3.metric("R²", f"{r2:.4f}")

# ---------- 结果可视化 ----------
elif menu == "结果可视化":
    st.header("📈 预测结果可视化")
    if not os.path.exists("agent_predict_results.csv"):
        st.warning("请先完成预测")
    else:
        df = pd.read_csv("agent_predict_results.csv", parse_dates=['date'])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['date'], y=df['actual'], name='实际收益率'))
        fig.add_trace(go.Scatter(x=df['date'], y=df['pred'], name='预测收益率', line=dict(dash='dash')))
        fig.update_layout(title="预测值 vs 实际值", xaxis_title="日期", yaxis_title="收益率")
        st.plotly_chart(fig, use_container_width=True)
        df['error'] = df['pred'] - df['actual']
        fig2 = go.Figure(data=[go.Histogram(x=df['error'], nbinsx=20)])
        fig2.update_layout(title="预测误差分布", xaxis_title="误差", yaxis_title="频数")
        st.plotly_chart(fig2, use_container_width=True)
        st.write(f"误差均值: {df['error'].mean():.4f}, 标准差: {df['error'].std():.4f}")

# ---------- 智能问答（保留智能体调用）----------
elif menu == "智能问答":
    st.header("💬 智能问答")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if prompt := st.chat_input("请输入您的问题"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                res = agent_executor.invoke({"input": prompt})
                answer = res["output"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})