# moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`回测.py`、`visualization/KlineHistory.py`、`visualization/mlpredict_line.py`、`传统技术面算法/Moving_Average.py`、`传统技术面算法/Relative_strength_index.py`、`基本面机器学习算法/NBM.py`、`机器学习算法/AutoARIMA.py`、`机器学习算法/DecisionTree.py`、`机器学习算法/LR.py`、`机器学习算法/LSTM.py` 与 `机器学习算法/Prophet.py`（提交 `f6a1a4f5e3`）。
- **通读：** 已完成
- **核对的提交：** `f6a1a4f5e305b59950a5b94180067a2bb265e235`
- **README：** https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/README.md
- **维护方短描述：** （陆续更新）重新整理过的基于机器学习的股票价格预测算法，里面包含了基本的回测系统以及各种不同的机器学习算法的股票价格预测，包含：LSTM算法、Prophet算法、AutoARIMA、朴素贝叶斯、SVM、随机森林等
- **核对结论：** 该仓库为基于 Python 编写的 A 股时间序列预测、技术指标、基本面分类与简单回测学习示例集合，按算法独立脚本组织，无统一包管理器、依赖锁文件或 CLI 调度框架。仓内模块分为四部分：传统技术面（移动平均 `Moving_Average.py`、相对强弱指数 `Relative_strength_index.py`）、机器学习与时间序列（`LSTM.py`、`Prophet.py`、`AutoARIMA.py`、`DecisionTree.py`、`LR.py`、`SVM.py`、`RandomForest.py`、`kNN.py`）、基本面与消息面（基于本地 CSV 的 `NBM.py` 与 `股票消息面分析/`）以及基于 `pyecharts` 的交互式 HTML 可视化（`KlineHistory.py`、`mlpredict_line.py`）和简单交易成本回测类 `Huice`（`回测.py`）。绝大多数预测脚本直接在模块顶层通过 `tushare.get_hist_data()` 拉取数据并运行，源码中包含已废弃 API（如 `pandas` `.ix`、`fbprophet`、`tushare` 旧接口，作者亦在 README 中提示部分旧包失效）；仓库未附带 `LICENSE` 文件，且 `README.md` 顶部包含第三方代理推广段落。本次核对仅基于静态源码检查，未执行数据拉取或模型运行。
- [README.md](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/README.md)
- [回测.py](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/%E5%9B%9E%E6%B5%8B.py)
- [机器学习算法/LSTM.py](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E7%AE%97%E6%B3%95/LSTM.py)
- [visualization/mlpredict_line.py](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning/blob/f6a1a4f5e305b59950a5b94180067a2bb265e235/visualization/mlpredict_line.py)
