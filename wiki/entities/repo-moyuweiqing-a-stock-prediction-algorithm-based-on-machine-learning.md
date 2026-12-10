---
type: entity
status: complete
project_id: repo-moyuweiqing-a-stock-prediction-algorithm-based-on-machine-learning
updated: '2026-12-10'
tags:
- repo
- github
summary: moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning 的独立仓库级详情；梳理独立时间序列预测、技术指标、简单回测及 pyecharts 可视化脚本结构与遗留依赖边界。
code: https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning
repository_owner: moyuweiqing
original:
- ../../sources/repos/repo-moyuweiqing-a-stock-prediction-algorithm-based-on-machine-learning.md
sources:
- ../../sources/repos/repo-moyuweiqing-a-stock-prediction-algorithm-based-on-machine-learning.md
related:
- ../methods/spatiotemporal-graph-forecasting.md
- ../methods/ai-benchmark-evaluation.md
---

# A-stock-prediction-algorithm-based-on-machine-learning 仓库详情 | moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning

## 一句话定义

`moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning` 是使用 `tushare`、`scikit-learn`、`keras`、`pmdarima` 与 `pyecharts` 演示多种股票价格预测算法、简单回测与 K 线可视化的独立 Python 脚本合集。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| LSTM | Long Short-Term Memory | 长短期记忆网络，仓内 `LSTM.py` 使用 Keras 构建双层 50 单元网络预测收盘价 |
| ARIMA | Autoregressive Integrated Moving Average | 自回归积分滑动平均模型，仓内 `AutoARIMA.py` 与 `mlpredict_line.py` 基于 `pmdarima` 调用 |
| RSI | Relative Strength Index | 相对强弱指数，传统技术面脚本基于 14 日涨跌幅比值统计超买/超卖区间分布 |
| SVM | Support Vector Machine | 支持向量机，仓内用于基于前日特征预测次日收盘价涨跌二分类 |

## 为什么重要

在时间序列建模教学与算法对比场景中，该仓库以极简独立脚本展示了经典统计模型（AutoARIMA、Prophet）、传统机器学习分类/回归（LR、DecisionTree、RandomForest、kNN、SVM、GaussianNB）与循环神经网络（LSTM）在同一行情接口下的实现差异，同时也提供了排查数据泄漏、时序切分错误及历史接口过时问题的典型对照样本。

## 核心机制与资料入口

仓库默认分支为 `master`，未设置统一包安装配置（无 `setup.py` / `requirements.txt`），所有算法各自封装为单文件类并在模块末尾直接实例化运行：

1. **机器学习与时序预测脚本（`机器学习算法/`）**：
   - `LSTM.py`（`LSTM_Predict`）：通过 `tushare.get_hist_data` 拉取历史行情，使用 `MinMaxScaler` 归一化后按 60 天滑动窗口构建序列样本，训练双层 `LSTM(50)` + `Dense(1)` 模型（1 epoch），对比验证段预测与真实收盘价曲线。
   - `AutoARIMA.py`（`AutoARIMA_pridict`）与 `Prophet.py`（`Prophet_Predict`）：分别提供一次性多步预测（`makePrediction`）与逐日滚动重拟合（`makePredictionByDay`）两种接口。
   - `DecisionTree.py`、`LR.py` 等通过 `shift` 构造次日涨跌二分类标签并调用 `scikit-learn` 拟合评估。
2. **传统技术指标与基本面脚本（`传统技术面算法/`、`基本面机器学习算法/`、`股票消息面分析/`）**：
   - `Moving_Average.py` 按滑动窗口递推预测未来 `day` 天均值；`Relative_strength_index.py` 计算 RSI 并统计 8 种区间后验涨跌计数；`NBM.py` 读取本地 `data2.csv` 中季度 ROE 指标以 `GaussianNB` 拟合。
3. **回测与可视化（`回测.py`、`visualization/`）**：
   - `回测.py` 定义 `Huice` 类，接收买卖日期与价格类型字典列表，按开盘/收盘/最高/最低价撮合计算印花税与佣金后的剩余头寸。
   - `visualization/KlineHistory.py` 与 `mlpredict_line.py` 使用 `pyecharts` 生成交互式 HTML 图表（`*-kline.html`、`*-mlpredict.html`）。

### 脚本执行流程

```mermaid
flowchart LR
    A["数据源 (tushare.get_hist_data / 本地 CSV)"] --> B["特征与窗口构造 (60日滑窗 / 次日涨跌标签 / 技术指标)"]
    B --> C["模型拟合与预测 (LSTM / AutoARIMA / Prophet / sklearn)"]
    C --> D["Huice 交易成本模拟 (回测.py)"]
    C --> E["Matplotlib 绘图 / Pyecharts HTML 导出"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "脚本顶层入口 (如 LSTM.py / 回测.py)"
    participant Tushare as "tushare.get_hist_data()"
    participant Prep as "DataFrame / MinMaxScaler"
    participant Model as "Keras LSTM / pmdarima / sklearn"
    participant Plot as "matplotlib / pyecharts"

    User->>Tushare: date_setting(stock_code, start_date, end_date)
    Tushare-->>User: 返回历史日线 DataFrame
    User->>Prep: 按 node 切分 train/valid 并构造滑窗或涨跌标签
    User->>Model: fit() 训练或拟合时序/分类模型
    Model->>Model: predict() 生成验证期预测序列
    User->>Plot: 反归一化后绘制对比曲线或 render HTML 文件
```

> 图依据：`机器学习算法/LSTM.py`、`机器学习算法/AutoARIMA.py`、`机器学习算法/Prophet.py`、`visualization/mlpredict_line.py` 与 `回测.py` 源码。

## 工程实践

- **接口过时与数据泄漏排查**：核对源码可见多项需注意的历史写法：`tushare.get_hist_data` 旧版接口已逐步下线，README 亦提示原部分包已不可用；`LR.py` / `DecisionTree.py` 使用已从新版 Pandas 移除的 `.ix` 索引，且 `LSTM.py` 对全集（含验证期）执行 `scaler.fit_transform(dataset)`、`DecisionTree.py` 存在正序/倒序索引与 `shift` 方向不一致隐患，实际研究或工程化时须重写为严格防泄漏的时间序列管线。
- **独立依赖安装**：需按目标脚本手动匹配兼容版本的 `pandas`、`scikit-learn`、`keras` / `tensorflow`、`pmdarima`、`prophet`（原 `fbprophet`）及 `pyecharts`。

## 局限

本文档是对上游提交 `f6a1a4f5e3` 的静态源码核对，并非回测收益或模型可用性验证报告。仓内脚本强依赖外部旧版 `tushare` 行情接口与历史 Python 库 API，未在本地实际运行，且仓库未附带 `LICENSE` 文件；此外 `README.md` 顶部包含与项目算法无关的第三方代理推广内容，阅读时应注意区分。

## 关联页面

- [spatiotemporal-graph-forecasting](../methods/spatiotemporal-graph-forecasting.md)
- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [上游 GitHub](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning)
- [核对的 README](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/README.md)
- [回测脚本 回测.py](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/%E5%9B%9E%E6%B5%8B.py)
- [LSTM 预测脚本](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E7%AE%97%E6%B3%95/LSTM.py)
- [Pyecharts 预测可视化 mlpredict_line.py](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/visualization/mlpredict_line.py)
- [档案与版本信息](../../sources/repos/repo-moyuweiqing-a-stock-prediction-algorithm-based-on-machine-learning.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
