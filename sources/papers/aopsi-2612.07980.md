# AOPSI: Assisted On-Policy Self-Improvement for World Action Models

- **作者：** Jaden Park、Yiqun Mei、Yong Jae Lee、Shraman Pramanick（Adobe Research、University of Wisconsin–Madison）
- **原文：** [arXiv:2612.07980v1](https://arxiv.org/abs/2612.07980v1) · [HTML](https://arxiv.org/html/2612.07980v1) · [PDF](https://arxiv.org/pdf/2612.07980v1)
- **提交：** 2026-12-04
- **核对范围：** v1 正文 §1–7 与补充材料；重点核对表 2–5、失败诊断、辅助采集、训练目标与检查点选择。
- **通读：** 已完成
- **发布：** 原文承诺公开代码、数据和检查点；2026-12-08 未确认 AOPSI 可下载产物。底座 Cosmos Policy 已有公开实现，不是本方法实现。
- **Wiki：** [AOPSI](../../wiki/entities/paper-aopsi.md)

表 2 是按 16 步执行后再规划、无评测辅助的仿真结果。原生 RoboCasa 共 3,600 次、组合任务共 1,956 次。AOPSI 相对于同训练预算直接续训的 RoboCasa / 首阶段 / 全组合成功率是 68.5% / 52.7% / 3.1%，对应对照 65.3% / 37.1% / 1.4%。评估时不调用辅助动作，不表示预训练不依赖人示范。
