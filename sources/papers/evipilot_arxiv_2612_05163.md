# From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training

- **类型：** arXiv v1 预印本
- **原文：** [arXiv:2612.05163v1](https://arxiv.org/abs/2612.05163v1) · [HTML](https://arxiv.org/html/2612.05163v1) · [PDF](https://arxiv.org/pdf/2612.05163v1)
- **官方项目页：** [evipilot](https://xpeng-robotics.github.io/EviPilot/) · [项目归档](../sites/evipilot.md)
- **作者：** Zhe Hu、Rui Jiang、Ying Chen、Zhifeng Gu、Chunyu Sun、Weizhen Li、Lei Yi、Wenwei Zhang、Jing Li、Yixiao Ge
- **机构：** 小鹏机器人、香港理工大学
- **版本日期：** 2026-12-03
- **核对范围：** 25 页：正文 §§1–8、主表和附录 §§9–12（训练、评测、诊断及工具契约）
- **通读：** 已完成

## 版本与方法事实

1. 持久 Python 内核保留图像来源、坐标系和证据变量；模型提交完整代码单元调用定位、分割、重建和几何工具，也可直接回答。
2. 用 24,405 条已验证教师轨迹做 SFT（含 3,117 条错误恢复），再在 16,000 道固定观测问题上做同题 8 条轨迹的 GRPO。工具反馈作为上下文而非 SFT 目标。
3. 评测时冻结参数，适配器提供原生动作和新的观测，继续沿用同一取证接口。另有独立的 VIGIL 动态环境延续训练实验。

## 评测与许可

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 表 2：12 个离线基准宏平均 | 62.40 → 73.44（基座与 EviPilot 同一 harness） | 单个子集不保证都提升 |
| 表 5：VIGIL | 同一 harness 的基座 39.5，QA 后训练 50.5；另追加动态训练 55.4 | Score 不等于真机成功率，区分冷启动与追加训练 |
| EmbodiedBench | 同一 harness 基座 EB-ALF/EB-HAB 61.3% / 53.3%，EviPilot 70.7% / 63.7% | 高层环境动作，不是底层执行时序或真实机器人测试 |

论文使用 arXiv 永久非独占分发许可，不能推断代码、模型与训练数据许可。

## 对 wiki 的映射

- [EviPilot：从静态视觉问答到证据驱动的闭环执行](../../wiki/entities/paper-evipilot.md)
