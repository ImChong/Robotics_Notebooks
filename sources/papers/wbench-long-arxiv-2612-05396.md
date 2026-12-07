# WBench-Long | Benchmarking Interactive World Models from Minute to Hour

- **类型：** 论文
- **版本：** arXiv:2612.05396v1；2026-12-03
- **作者：** Kaining Ying、Hengrui Hu、Siyu Ren、Fengjiao Chen、Xuezhi Cao、Henghui Ding
- **机构：** 复旦大学、美团 LongCat 团队
- **原文：** [arXiv HTML](https://arxiv.org/html/2612.05396v1) · [PDF](https://arxiv.org/pdf/2612.05396v1)
- **项目页：** [官方项目页与榜单](https://meituan-longcat.github.io/WBench/long/) · [项目页归档](../sites/wbench-long.md)
- **代码：** [官方 wbench-long 子目录](https://github.com/meituan-longcat/WBench/tree/main/wbench-long) · [源码归档](../repos/wbench-long.md)
- **数据：** [WBench-Long](https://huggingface.co/datasets/meituan-longcat/WBench-Long)
- **核对范围：** v1 第 1–6 节，附录 A 会话、B–D 指标与校验、E 时长及重启对照、F 模型接口、G 定性示例；与官方代码和项目页核对。
- **通读：** 已完成

## 原文核对

- 第 3 节：840 个主会话，120 个场景，七档 1 分钟至 1 小时；额外 L0 用于模型原生运动标定，不计入主集。
- 第 4 节：局部运动、离开和画面有效性门控、DreamSim 阈值 0.1；Revisit Excess 对相同门控下的 off-view 匹配率作扣除。
- 第 5 节：17 个开权重模型中仅 9 个原生支持连续一小时，6 个后段旋转误差显著上升。最强模型 2 分钟内回访通过 82.52%，超过 10 分钟 19.39%；不代表真实导航。
- 附录 D：人工校验与 oracle 注入故障用于衡量指标偏差，几何指标和旋转估计的人评一致度相对较低。

对 wiki 的映射：[WBench-Long](../../wiki/entities/paper-wbench-long.md)。
