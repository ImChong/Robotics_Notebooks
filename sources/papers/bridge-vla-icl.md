# Bind-and-Reconstruct Post-Training for VLA In-Context Learning

- **类型：** paper
- **作者或维护者：** Taewook Kang、Minjae Lee（两位同名作者）、Jonghyun Choi
- **机构：** 首尔大学、佐治亚理工学院
- **核对范围：** arXiv v1 正文 §§1–7 与方法、协议、资源、消融和局限附录 A、C、F.5、G.4–5、H。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.14355v1) · [PDF](https://arxiv.org/pdf/2612.14355v1) · [HTML](https://arxiv.org/html/2612.14355v1)
- **项目页：** https://twkang43.github.io/projects/bridge/

## 核心摘录

1. DemoBind 在示教内绑定动作、观测和指令 token；DARE 以共享动作头额外重建示教动作。DARE 的动作头读取示教动作位置之前的特征，但全上下文注意力仍可看见示教动作 token，因此不是只凭观测重建。损失只用于后训练；部署按观测重新检索示教并预测查询动作。 表 4 的三项留出任务各 24 回合；阶段部分得分平均 63.2%，最强对照 RICL 为 45.5%，不是完整回合成功率。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-bridge-vla-icl.md#核心原理)。
2. 论文覆盖多种 VLA 骨干与仿真基准；真机是在 UR10e 上对 GR00T N1.7 的指定设置。混入其他任务示教后仍可受益，但低于只从目标任务检索的设置。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-bridge-vla-icl.md#评测与证据)。
3. 不是免训练方法；它免去的是对每个新任务单独微调。任务相近≠示教一定适用，不把论文对比当所有骨干的增益。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-bridge-vla-icl.md#局限与风险)。
