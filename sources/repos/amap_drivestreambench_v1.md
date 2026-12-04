# AMAP-ML / DriveStreamBench v1.0.0

- **类型：** repo（评测代码、训练配方、数据工具）
- **作者来源：** [官方仓库](https://github.com/AMAP-ML/DriveStreamBench) · [v1.0.0 发布](https://github.com/AMAP-ML/DriveStreamBench/releases/tag/v1.0.0) · [固定代码标签](https://github.com/AMAP-ML/DriveStreamBench/tree/v1.0.0) · [Croissant 元数据](https://github.com/AMAP-ML/DriveStreamBench/releases/download/v1.0.0/croissant.json)
- **对应论文：** [arXiv v1 核读](../papers/drivestreambench_arxiv_2611_40972.md)
- **许可：** 评测代码 Apache-2.0，基准标注 CC BY 4.0。源媒体、第三方模型分别受各自许可约束。
- **核对范围：** 2026-12-04 核对 v1.0.0 发布说明、发布包、README、数据与评测文档、L4 会话循环、适配器和评分入口；没有复跑完整视频评测或训练模型。
- **通读：** 已完成

## 发布边界与复现

- 评测实现、CPU 示例、参考 SFT 数据转换及训练入口已公开。SFT 权重不在发布中。
- 数据压缩包包含十个标准标注 JSONL、源媒体引用、隐私掩码和预处理工具；不包含可直接复跑的原始视频。Core 媒体须经 nuPlan 合规获取，OOD 按发布说明合法获取和脱敏。
- 实测三个发布工件均通过发布方 SHA-256 校验；十个标准标注文件通过官方 schema 校验，共 26,853 条记录，L3/L4 共用事件并分别计记录。这不是 26,853 个独立视频。
- 解包后用 CPU 执行 `PYTHONPATH=. bash scripts/run_smoke_test.sh`：示例 schema、dummy 会话、预测和 manifest 写入、离线评分均通过；示例 Core Macro AlertScore@2s = 0.2500，与发布方预期一致，不是论文成绩。发布包上另跑官方测试，209 项测试及 27 个子测试通过。

## 代码入口

| 文件 | 功能 |
|---|---|
| `drivestreambench/inference/run_l4.py` | 读入会话标注、创建适配器、保存全部回合预测与运行清单 |
| `drivestreambench/protocol/runner.py` | 每个会话重置，按回合采样，记录回复和耗时，告警后仍保留后续决策 |
| `drivestreambench/protocol/frame_sampler.py` | 从有序源帧构造截至当前决策的观测窗口 |
| `scripts/evaluate.py`、`drivestreambench/metrics/alertscore.py` | 离线按首次非静默决策评分，区分告警命中与负例静默 |

对应 [DriveStreamBench 详情页](../../wiki/entities/paper-drivestreambench.md)。
