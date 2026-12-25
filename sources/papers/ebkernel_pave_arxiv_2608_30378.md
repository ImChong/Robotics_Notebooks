# PAVE: Separates Prediction from Preference in World-Action Policies

- **类型：** 论文 / arXiv 预印本
- **原文：** <https://arxiv.org/abs/2608.30378v3>；[PDF](https://arxiv.org/pdf/2608.30378v3)
- **作者：** Botong Zhao、Fang Yu、Tim Yu、Senhua Zhu、Xinyuan Chen、Yue Lu
- **机构：** 华东师范大学、具脑磐石（EBKernel Technologies）、上海人工智能实验室
- **版本：** v3，2026-09-18（arXiv v1/v3 页面元数据题名均为 PAVE: Predictive Alignment and Value-Guided Evolution for World-Action Policies；v3 PDF 首页题名为本页标题；同一 arXiv ID）
- **核验日期：** 2026-12-25
- **核对范围：** v3 PDF 26 页，§1–6、图1–5、表1–28、伦理/可复现性声明、附录 A.1–A.5、B.1–B.13、C.1–C.20；关联官方 Cog-WM 1.0 报告也核对。未获得项目训练、部署代码和完整评估记录，未运行。
- **通读：** 已完成
- **源码状态：** 论文与官方报告未给出可获取的本项目源码/权重。
- **知识节点：** [PAVE（EBKernel）](../../wiki/entities/paper-ebkernel-pave.md)

## 原文要点

- 有效失败轨迹用于预测实际后果，不无条件模仿行为。actor 的局部预测和按剩余轨迹比例选取的远期锚点训练同一 Qwen LoRA 表征。
- 冻结视觉编码器，离线 critic 的回报头输出状态价值分布，独立 action-conditioned JEPA 头辅助训练融合层。按 episode 双折交叉拟合计算片段优势，任务内前 30% 片段标正；正负动作均参与条件训练，部署固定 positive。
- v3 同数据匹配控制 LIBERO-Plus 82.0→87.0%，RoboTwin Random 40.7→45.2%；S1 两项真机任务分别 80.0→85.7%、84.7→92.0%，三个独立训练种子各每任务100评估次。
- 训练预测头与 critic 不进入在线前向；1.29B 的 actor、H200 63.60 ms p50/20 步动作块，仍需四次 flow-field 计算。置信区间、硬件安全与完整周转成本不可据此推断。

## 关联原始资料

- [Cog-WM 1.0 技术报告](../sites/ebkernel-cog-wm-1-0.md)
