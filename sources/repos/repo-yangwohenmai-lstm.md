# yangwohenmai/LSTM：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/yangwohenmai/LSTM
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、完整文件树（142 个路径）、`LSTM_Fly/1.LSTM回归网络(1→1).py` 至 `5.批次之间具有堆叠的LSTM.py`、`LSTM无框架源码实现/src/scenario_seqCurve.py`、`LSTM系列/LSTM单变量1-2` 及 `stock_predict/stock_predict_1.py`（pinned commit `174a2b239e6d31aa7cba359456db2fcb9647ed4c`）。
- **通读：** 已完成
- **核对的提交：** `174a2b239e6d31aa7cba359456db2fcb9647ed4c`
- **README：** https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/README.md
- **维护方短描述：** 基于LSTM的时间序列预测研究
- **核对结论：** 该仓库为中文长短期记忆网络（LSTM）时间序列分析教学与实验脚本合集，根目录未包含 `LICENSE` 文件。代码按专题散落在四个主要目录中：`LSTM系列/` 与 `长短期记忆(LSTM)/`（基于 Keras `Sequential` + `MinMaxScaler` 的洗发水销量、空气质量单变量/多变量/多步预测与数据准备示例）、`LSTM_Fly/`（基于 `airline-passengers.csv` 逐步演示 `1→1`、`3→1` 窗口、时间步长及 `stateful=True` 跨批次堆叠 LSTM）、`stock_predict/`（基于 TensorFlow 1.x `compat.v1` `MultiRNNCell([BasicLSTMCell])` + `dynamic_rnn` 的股票序列预测）以及 `LSTM无框架源码实现/`（`scenario_seqCurve.py` 串联纯 NumPy 手写 `LSTMLayer`/`FCLayer`/`Session` 训练循环）。部分脚本沿用早期 Keras / TensorFlow 1.x 接口与 Windows 路径写法。
- [README.md](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/README.md)
- [LSTM_Fly/5.批次之间具有堆叠的LSTM.py](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/LSTM_Fly/5.%E6%89%B9%E6%AC%A1%E4%B9%8B%E9%97%B4%E5%85%B7%E6%9C%89%E5%A0%86%E5%8F%A0%E7%9A%84LSTM.py)
- [stock_predict/stock_predict_1.py](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/stock_predict/stock_predict_1.py)
- [LSTM无框架源码实现/src/scenario_seqCurve.py](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/LSTM%E6%97%A0%E6%A1%86%E6%9E%B6%E6%BA%90%E7%A0%81%E5%AE%9E%E7%8E%B0/src/scenario_seqCurve.py)
