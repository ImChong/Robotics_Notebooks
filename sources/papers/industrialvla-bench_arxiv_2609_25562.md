# IndustrialVLA-Bench: A Traceable Multi-Axis Evaluation of Open Robot Policy Models

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.25562>
- **代码：** <https://github.com/xiaoqi-7/IndustrialVLA-Bench>
- **入库日期：** 2026-09-23
- **索引来源：** [具身智能小站 12 篇盘点](../blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)（<https://mp.weixin.qq.com/s/ZYnIkrJ-9H5KQw2z-AT0qQ>）
- **一句话说明：** 多轴可追溯 VLA 评测：LIBERO / LIBERO-Plus / LIBERO-Para 分测干净能力、视觉鲁棒与指令敏感，并记录延迟、显存与证据等级。

## 核心摘录

1. 多轴可追溯 VLA 评测：LIBERO / LIBERO-Plus / LIBERO-Para 分测干净能力、视觉鲁棒与指令敏感，并记录延迟、显存与证据等级。
2. 六个系统 clean LIBERO 平均仅差 1.58 分，但鲁棒性与改写指令摘要可差 14.62 与 31.08 分——部署选型不能只看单一成功率。
3. 官方仓库含环境、启动脚本、逐种子结果与延迟/显存日志；权重与部分仿真资产需按各项目说明下载。

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-industrialvla-bench.md`](../../wiki/entities/paper-industrialvla-bench.md)
- 技术地图：[`wiki/overview/collab-wm-12-papers-technology-map.md`](../../wiki/overview/collab-wm-12-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/pdf/2609.25562v2>
- **核对范围：** v2 正文指标、表 1–5、讨论及附录协议。
- **通读：** 已完成

- **结果边界：** 表 3 Robust Avg. 只汇总六项非语言扰动；语言专测看表 4 LIBERO-Para，表 3 Language 不池化。NR/PV 行是暂定证据。
- **复核注意：** 只覆盖特选六个 checkpoint 和模拟任务，清洁条件总分差仅 1.58 个百分点，不能直接定义真实产线排序。
