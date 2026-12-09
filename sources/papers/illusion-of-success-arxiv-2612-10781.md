# The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies

- **类型：** paper
- **作者：** Hanyun Cui、Lingwei Cao、Kangye Ji、Yuan Meng、Zhi Wang。
- **机构：** 清华大学、华南理工大学。
- **版本：** arXiv:2612.10781v1，2026-12-07。
- **原文：** [摘要](https://arxiv.org/abs/2612.10781v1) · [HTML 全文](https://arxiv.org/html/2612.10781v1) · [PDF](https://arxiv.org/pdf/2612.10781v1)
- **核对范围：** 论文正文 I–VI、图 1–3、表 I–III；对照时域冻结假设、视锥检查、重采样和真机试验边界。正文标注代码将发布，未核实本作独立项目站、实现或权重。
- **通读：** 已完成

## 核对记录

| 原文定位 | 内容 | 对 wiki 的映射 |
|---|---|---|
| §III、图 1–2 | 连续停顿长于动作块实际执行窗口会产生全静止前缀；这与平滑减速仅拖慢任务不同。闭环反复观测近似同一画面可能自锁。 | 核心机制 |
| §IV、表 I–II | 同步裁剪静止图像、状态和动作，保护接触缓冲；几何安全检查筛掉关键点移出视野的新相机；部署时用冻结模型多样本诊断残留冻结。 | 工程实践 |
| §V-D、表 III、§VI | 仅暂停裁剪在 Franka FR3 两任务共 40 次，7/40 到 16/40。完整方案在真实相机扰动时尚缺更广泛试验。 | 实验与边界 |
