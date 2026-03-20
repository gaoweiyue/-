# 交易所固定收益产品收益率预测智能体

本项目是本科毕业论文《交易所固定收益产品收益率预测智能体设计》的配套代码实现。  
系统以大模型智能体为核心调度单元，集成数据采集、特征工程、多模型预测、动态融合与可视化交互，实现固定收益产品收益率预测的端到端自动化。

## 📌 项目目标
- 构建一个面向小样本金融时间序列预测的 **智能体系统框架**
- 验证在低频（月度）数据下 **模型复杂度与数据规模匹配** 的必要性
- 实现 **多模型动态融合** 与 **结果可解释性**，提升预测稳定性
- 提供 **交互式网页**，支持零代码使用与自然语言问答

## 🧱 项目结构
```
├── data/                           # 数据文件夹
│   ├── raw/                        # 原始Excel数据（中债国债收益率曲线）
│   └── processed/                  # 预处理后数据（含特征工程）
├── src/
│   ├── data_fetcher.py             # 数据采集模块（AKShare + 本地Excel）
│   ├── preprocess.py               # 数据清洗、标准化、特征工程
│   ├── models/                     # 基础预测模型
│   │   ├── linear_model.py         # 线性回归、岭回归
│   │   ├── xgboost_model.py
│   │   ├── random_forest.py
│   │   └── arima_model.py
│   ├── agent_core.py               # 智能体核心（LangChain + 决策逻辑）
│   ├── fusion.py                   # 多模型动态加权融合
│   └── visualization.py            # 可视化图表生成
├── app.py                          # Streamlit 交互式网页入口
├── requirements.txt                # 依赖包列表
├── config.yaml                     # 配置文件（API密钥、数据路径等）
└── README.md                       # 项目说明
```

## ⚙️ 安装与运行

### 1. 环境要求
- Python 3.10 或更高版本
- 建议使用虚拟环境（conda 或 venv）

### 2. 克隆仓库
```
git clone https://github.com/gaoweiyue/fixed-income-agent.git
cd fixed-income-agent
```

### 3. 安装依赖
```
pip install -r requirements.txt
```

### 4. 配置大模型 API（用于智能问答）
在 `config.yaml` 中设置你的 API 密钥（智谱）：
```
llm:
  provider: "openai"
  api_key: "your-api-key"
  model: "gpt-3.5-turbo"
```
若不配置，智能问答功能将不可用，但预测与可视化仍可正常运行。

### 5. 准备数据
- 将下载的中债国债收益率曲线 Excel 文件放入 `data/raw/` 目录
- 运行 `python src/data_fetcher.py` 进行数据整合与预处理（会自动生成 `processed/final_data.csv`）

---

## 🚀 运行方法

### 启动交互式网页（推荐）
```
streamlit run app.py
```
浏览器打开 `http://localhost:8501` 即可使用。  
网页功能包括：
- 数据预览与预处理
- 特征分析与可视化
- 选择预测目标（10年期国债收益率）与周期
- 自动执行多模型融合预测
- 展示预测曲线、误差分析、模型权重
- 智能问答：输入自然语言问题，获取解释

### 仅运行智能体预测（命令行）
```
from src.agent_core import YieldAgent

agent = YieldAgent()
result = agent.predict(target="10y", horizon=1)
print(result)
```

## 📊 核心实验结果

- 在 **55个月度样本** 条件下，简单线性模型（岭回归）表现稳定，复杂模型（LSTM、Transformer）因过拟合严重失效。
- **多模型动态融合** 较单一模型提升预测稳定性（滚动验证 R² 平均提升约 3%）。
- **智能体框架** 通过感知‑决策‑执行‑输出四层结构，实现了全流程自动化，并通过功能测试与消融实验验证了各模块的有效性。

## 📚 开源库

论文中本系统使用的开源库：
- [AKShare](https://github.com/akfamily/akshare) – 金融数据接口
- [LangChain](https://www.langchain.com/) – 智能体框架
- [Streamlit](https://streamlit.io/) – 交互式网页
- XGBoost, scikit-learn, PyTorch 等

## 📄 许可证

本项目仅供学术研究使用。如需商业应用，请联系作者。

## ✉️ 联系方式

作者：高溦悦  
邮箱：gaoweiyue@example.com  
GitHub：[@gaoweiyue](https://github.com/gaoweiyue)
