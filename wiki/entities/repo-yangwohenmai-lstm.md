---
type: entity
status: complete
project_id: repo-yangwohenmai-lstm
updated: '2026-12-10'
tags:
- repo
- github
summary: yangwohenmai/LSTM 是中文 LSTM 时间序列预测教学与代码合集，覆盖 Keras 单/多变量及 stateful 堆叠 LSTM、TensorFlow 1.x 股票序列预测与纯 NumPy 无框架 LSTM/RNN 实现。
code: https://github.com/yangwohenmai/LSTM
repository_owner: yangwohenmai
original:
- ../../sources/repos/repo-yangwohenmai-lstm.md
sources:
- ../../sources/repos/repo-yangwohenmai-lstm.md
related:
- ../methods/spatiotemporal-graph-forecasting.md
- ../methods/ai-benchmark-evaluation.md
---

# LSTM 仓库详情 | yangwohenmai/LSTM

## 一句话定义

`yangwohenmai/LSTM` 是一个面向入门与教学的中文 LSTM 时间序列预测脚本合集，包含 Keras 时间序列案例、TensorFlow 1.x 股票预测示例以及纯 NumPy 手写 RNN/LSTM/GRU 前向与反向传播源码。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| LSTM | Long Short-Term Memory | 长短期记忆网络，全仓库用于单步、多步与多变量序列建模的核心循环网络单元 |
| RMSE | Root Mean Squared Error | 均方根误差，`LSTM_Fly/` 与 `LSTM系列/` 用于评估反归一化后预测曲线误差的指标 |
| GRU | Gated Recurrent Unit | 门控循环单元，`LSTM无框架源码实现/` 中与 `LSTMLayer`/`BiLSTMLayer` 并列实现的底层循环层 |
| RNN | Recurrent Neural Network | 循环神经网络，对应仓库内纯 NumPy `RnnLayer` 与 TensorFlow `MultiRNNCell` 结构 |

## 为什么重要

在机器人传感滤波、关节状态预测与时序异常检测场景中，理解滑窗构造、时间步（timesteps）与特征维（features）的三维张量重塑、有状态（`stateful=True`）跨批次隐藏状态传递以及去趋势差分等基础工程步骤非常关键。该仓库通过按阶段递进的小型独立脚本，把这些概念以及无框架手写实现拆解得非常直观。

## 核心机制与资料入口

- **Keras 时序建模递进教程（`LSTM_Fly/` 与 `LSTM系列/`、`长短期记忆(LSTM)/`）**：使用 `airline-passengers.csv`、`shampoo-sales.csv` 与 `air_pollution.csv` 数据集，从最基础的 `1→1` 回归、`3→1` 特征窗口与 `3→1` 时间步重塑，逐步过渡到 `stateful=True` 跨批次状态保持（每个 epoch 手动调用 `model.reset_states()`）和 `return_sequences=True` 堆叠网络，并涵盖缺失值处理、差分去趋势与 `TimeDistributed` 用法。
- **TensorFlow 1.x 多层动态循环预测（`stock_predict/`）**：`stock_predict_1.py` 与 `stock_predict_2.py` 读入 `dataset_1.csv`/`dataset_2.csv`，经 Z-score 标准化后切分为 `time_step=20` 序列，通过 `tf.nn.rnn_cell.MultiRNNCell` 堆叠 2 层 `BasicLSTMCell` 与 `tf.nn.dynamic_rnn` 训练模型并保存检查点至 `model_save1/`/`model_save2/`。
- **纯 NumPy 无框架循环网络实现（`LSTM无框架源码实现/`）**：以 `src/scenario_seqCurve.py` 为入口，借助 `src/xDLbase/` 下的 `LSTMLayer`、`GRULayer`、`BiLSTMLayer`、`FCLayer`、`AdamOptimizer` 与 `Session`（无 PyTorch/TensorFlow 依赖）完成求和分类或正弦曲线序列拟合与可视化。

### 仓库内容模块

```mermaid
flowchart LR
    Repo["yangwohenmai/LSTM"] --> Keras["Keras 教程 (LSTM_Fly / LSTM系列 / 长短期记忆(LSTM))"]
    Repo --> TF1["TensorFlow 1.x 股票预测 (stock_predict/stock_predict_1.py)"]
    Repo --> Raw["纯 NumPy 无框架实现 (LSTM无框架源码实现/src/scenario_seqCurve.py)"]
    Keras --> Data["CSV 数据 -> MinMaxScaler / 差分 -> create_dataset 滑窗"]
    Data --> Fit["Sequential(LSTM + Dense) 训练与 RMSE 反缩放评估"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Script as "LSTM_Fly/*.py 或 stock_predict_1.py"
    participant Data as "pandas / MinMaxScaler"
    participant Model as "Keras Sequential 或 TF1 MultiRNNCell"
    participant Eval as "metrics & matplotlib"

    Script->>Data: "读取 CSV 序列并执行归一化或 Z-score 标准化"
    Script->>Data: "create_dataset() 构建监督滑窗样本并 reshape 为 3D 张量"
    loop "训练轮次 (epochs)"
        Script->>Model: "model.fit() 或 sess.run(train_op, loss)"
        opt "stateful=True 模式"
            Script->>Model: "每个 epoch 结束后调用 model.reset_states()"
        end
    end
    Script->>Model: "前向推理输出 trainPredict / testPredict"
    Script->>Data: "scaler.inverse_transform() 还原量纲"
    Script->>Eval: "计算 RMSE 并绘制预测与真实曲线对比"
```

> 图依据：基于 `LSTM_Fly/1.LSTM回归网络(1→1).py` 至 `5.批次之间具有堆叠的LSTM.py`、`stock_predict/stock_predict_1.py` 及 `LSTM无框架源码实现/src/scenario_seqCurve.py` 整理。

## 工程实践

- 运行各脚本时需将工作目录切换到对应子脚本所在文件夹，否则相对路径（如 `'airline-passengers.csv'`、`'/config/logging.conf'` 或 `'dataset_1.csv'`）会报文件找不到错误；此外 `stock_predict_1.py` 中硬编码了 Windows 反斜杠检查点路径 `model_save1\\modle.ckpt`，Linux 下需改为正斜杠。
- 多份脚本基于早期 Python / Pandas / TensorFlow 1.x 编写，包含 `from pandas import datetime`、`squeeze=True`、独立 `import keras` 与 `tensorflow.compat.v1` 等已弃用或移除的 API，现代环境下需按对应版本适配。
- `LSTM系列/LSTM单变量1/香皂销售预测.py` 为作者用于解释基准对照的滞后复制基线（注释亦自述其直接用上一时刻观测冒充预测），切勿误当作有效预测模型。

## 局限

本页面是在固定提交 `174a2b239e6d` 下的静态代码核对结果，未配置旧版 TensorFlow 1.x / Keras 环境运行训练脚本或验证股票与销量预测精度；仓库根目录无 `LICENSE` 声明文件，且多份脚本来源于经典中文/英文博客整理（子目录附有 `A_ReadMeLink.txt`），商用前需核查原始出处授权。

## 关联页面

- [spatiotemporal-graph-forecasting](../methods/spatiotemporal-graph-forecasting.md)
- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [上游 GitHub](https://github.com/yangwohenmai/LSTM)
- [核对的 README](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/README.md)
- [堆叠有状态 LSTM 脚本](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/LSTM_Fly/5.%E6%89%B9%E6%AC%A1%E4%B9%8B%E9%97%B4%E5%85%B7%E6%9C%89%E5%A0%86%E5%8F%A0%E7%9A%84LSTM.py)
- [TF1 股票预测脚本](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/stock_predict/stock_predict_1.py)
- [无框架序列脚本](https://github.com/yangwohenmai/LSTM/blob/174a2b239e6d31aa7cba359456db2fcb9647ed4c/LSTM%E6%97%A0%E6%A1%86%E6%9E%B6%E6%BA%90%E7%A0%81%E5%AE%9E%E7%8E%B0/src/scenario_seqCurve.py)
- [档案与版本信息](../../sources/repos/repo-yangwohenmai-lstm.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
