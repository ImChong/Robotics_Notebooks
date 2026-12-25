# BridgeData V2: A Dataset for Robot Learning at Scale

- **论文：** [CoRL 2023 / PMLR 229, 1723–1736](https://proceedings.mlr.press/v229/walke23a.html)；[arXiv:2308.12952](https://arxiv.org/abs/2308.12952)
- **作者：** Homer Walke、Kevin Black 等
- **机构：** 加州大学伯克利分校、斯坦福大学、Google DeepMind、卡内基梅隆大学
- **项目页：** <https://rail-berkeley.github.io/bridgedata/>
- **代码：** <https://github.com/rail-berkeley/bridge_data_v2>
- **数据：** <https://rail.eecs.berkeley.edu/datasets/bridge_release/data/>
- **权重：** <https://rail.eecs.berkeley.edu/datasets/bridge_release/checkpoints/>
- **通读：** 已完成
- **核对范围：** CoRL 正式 PDF（14页，§1–6、Fig.1–7、Table1–6、附录 A–D 与参考文献）；arXiv 15页版本核对同题名和附录结构，技术口径按正式版。官方项目页及仓库 README、LICENSE、Git tree、train.py 与 BridgeDataset 核心函数。
- **核验日期：** 2026-12-25

## 原文读法
50,365 人工示教 + 9,731 随机脚本轨迹 = 60,096，跨 24 个环境、13 类运动技能；同一具身 WidowX 250，5 Hz 控制与采集，不代表通用 50 Hz 策略。§5 表2–4 每任务十次；Fig.5 高多样性 13 技能与 3 技能约 27k / 28k 示教的未见任务对照 65%/30%，20 次/策略。Table6 两行 65%与70%的均值为67.5%，论文表列0.70，应保留原报告并提及汇总差异。

## 代码归档
[rail-berkeley/bridge_data_v2@bc60a35b701a12021c8c95e9d8601274d3acd928](https://github.com/rail-berkeley/bridge_data_v2/tree/bc60a35b701a12021c8c95e9d8601274d3acd928) MIT；README 有原始数据、TFRecord/RLDS、JAX 训练和真机控制器链接。实际 `BridgeDataset` 依次 decode/process/chunk/add_goals/unbatch，`experiments/train.py` 构建训练/验证集、创建 agent 并 update、保存 checkpoint。当前该仓 README 提供五种参考 checkpoint，ACT/RT-1 权重未提供；未下载数据、权重或运行训练。底层硬件控制器另仓，未核全部源码；该仓代码 MIT 不自动等于数据及全部权重的许可，需核单独条款。

- [知识节点](../../wiki/entities/painode-085-bridgedatav2.md)
