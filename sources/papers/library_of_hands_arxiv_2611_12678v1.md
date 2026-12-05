# Library of Hands: Fix the Hands, Not the World Model

- **作者：** Hasaan Ahmad、Qizhen Ying、Yuxuan Sun、Tianjin Huang、Guangming Wang。
- **机构：** University of the West of England、University of Oxford、Imperial College London、University of Exeter、University of Cambridge。
- **版本：** arXiv:2611.12678v1，2026-11-09，27 页。
- **原文：** [arXiv](https://arxiv.org/abs/2611.12678v1) · [PDF](https://arxiv.org/pdf/2611.12678v1) · [HTML](https://arxiv.org/html/2611.12678v1)。
- **核对范围：** v1 正文 §1–7、算法 1、附录 A–D；重点对照表 3–5、12、19，区分锁定测试、返回子集与真实数据预训练。
- **通读：** 已完成

### 来源证据

- §2–3：预测器权重固定；从动作块前后的状态反演净动作，再估计命令与实际动作的映射。
- §4 与附录 C：有变化、已见映射返回及无变化分别统计；RoboCasa 为仿真环境，DROID 只提供真实数据预训练或离线分析素材。
- §6 和附录 D：回合内切换反应滞后，物理变化会导致错误拟合；理论预测和各实验门槛并非全部通过。
- **开放状态（2026-12-05）：** 原文公开算法和实验协议；未查到作者独立项目主页、LoH 实现、评估脚本或实验日志的公开入口。论文 TeX 和上游世界模型的既有权重不等于 LoH 复现包。
- **映射：** [Library of Hands](../../wiki/entities/paper-library-of-hands.md)。
