# TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.39292v1>（2026-11-29）
- **PDF：** <https://arxiv.org/pdf/2611.39292v1>
- **项目页：** <https://zeying-gong.github.io/TrackWAM-Web/>
- **代码：** <https://github.com/Zeying-Gong/TrackWAM>（Starter v1，不是完整论文模型）
- **作者：** Zeying Gong、Heting Ying、Peng Liu、Yangyi Zhong、Rong Li、Tiancheng Zhao、Junwei Liang
- **机构：** 香港科技大学（广州）、Om AI Research、浙江大学滨江研究院、香港科技大学
- **核对范围：** 2026-12-24 获取并通读 v1 PDF 全17页，主文 §1–7、参考文献、附录 A–E、图1–7及A–F、表1–5及A–I（PDF文本提取；非独立实验）。
- **通读：** 已完成

## 核心摘录与映射

1. §3–4 / 附录 A：冻结 ViT-B/14 与 DINO-Foresight 用因果32帧历史和4帧预测输入，目标读出含可见性、像素分布、3D点不确定度；Flow Matching 8×3动作增量。两阶段空间监督和 DAgger。对应 [TrackWAM](../../wiki/entities/paper-trackwam.md) 的论文流程。
2. §5 / Table1：912场景，35,003 episodes，三套评估各300，BFT成组共享前缀，DT五级外观相似。对应 [TrackWAM](../../wiki/entities/paper-trackwam.md) 的评测。
3. §6 / Table2–5, E：EVT三个任务SR92.2/84.3/76.1；ForkTrack SR49.0/33.7/56.7；Go2 12/15，平均100.2ms/P95103.9ms；消融真实空间监督与预测条件是不同比较。对应 [TrackWAM](../../wiki/entities/paper-trackwam.md) 的实验表。
4. Appendix A–E：32/8/16帧与2/4/8 Euler步；训练8 H100。Spot Habitat 与 Go2 Isaac Sim 摄像机高度/前偏/FOV一致，但本体尺寸、碰撞、提前终止不同；UWB噪声测试零延迟；真值框和语言首帧定位不同；失败110集、66超距、33停滞；真机 RGB-only FP16。对应 [TrackWAM](../../wiki/entities/paper-trackwam.md) 的边界。

## 开放状态

[代码归档](../repos/trackwam.md)、[项目页](../sites/trackwam.md)、[模型](../models/trackwam-v1-baseline.md)、[数据](../datasets/forktrack-bench.md)。公开基线4帧、7×4轨迹，不能用完整模型的实验结果作为其性能。
