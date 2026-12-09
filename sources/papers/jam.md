# JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control

- **类型：** paper
- **作者：** Yanxu Meng、Yibin Yan、Ya Zhang、Weidi Xie
- **机构：** 上海交通大学人工智能学院（School of Artificial Intelligence, Shanghai Jiao Tong University）
- **版本：** arXiv:2612.10944v1（2026-12-04）
- **原文：** [摘要](https://arxiv.org/abs/2612.10944v1) · [HTML](https://arxiv.org/html/2612.10944v1) · [PDF](https://arxiv.org/pdf/2612.10944v1)
- **项目页：** https://mengmouxu.github.io/Jam/
- **代码：** https://github.com/Mengmouxu/JAM
- **核对范围：** 正文 §1–7（动作条件与语言条件预测、动作标签、评测及局限），附录 A 模型与训练协议、B 特征诊断及系统延迟、补充示例。
- **通读：** 已完成

## 原文核对

1. 相机组压成单一状态 token，共享时序预测器；动作条件预测动力学，语言条件预测状态变化及动作块。图像读出用于诊断而非策略必需。
2. 论文表 1 与附录 B.3：LIBERO 的 25.7 ms 从已准备的 GPU 输入计到原生动作块，不是实时控制链路；98.4% 是四套件平均。
3. RoboTwin 以先前目标指令做位姿参考，测试 50 个双臂任务的 Clean 与 Random 设置，Base 平均 84.64%；无真机实验。
4. 表 3 同预算消融和 §5 表明联合预测有收益，但近接触几何、腕视角背景变化、罕有失败恢复样本仍是瓶颈。

对 wiki 的映射：[独立论文详情](../../wiki/entities/paper-jam.md)。
