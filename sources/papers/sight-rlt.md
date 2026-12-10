# Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models

- **类型：** paper
- **作者或维护者：** Zixuan Huang、Yanxiang Ma、Jianyuan Guo、Jiaqi Liu、Leyang Wang、Jiahang Bai、Ze Chen、Kaixin Liu、Erjin Zhou、Chang Xu
- **机构：** 香港城市大学、悉尼大学、Dexmal
- **核对范围：** arXiv v1，22 页，方法、仿真和真机对照、融合消融与随文附录
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.07033v1) · [PDF](https://arxiv.org/pdf/2612.07033v1) · [HTML](https://arxiv.org/html/2612.07033v1)
- **官方仓：** https://github.com/theSleepyPig/Sight-RLT
- **项目页：** https://thesleepypig.github.io/Sight-RLT-web/
- **固定源码入口：** [scripts/run.py](https://github.com/theSleepyPig/Sight-RLT/blob/99b0c81bbfe6b547d1a4be5f75b2bf6a1334865f/scripts/run.py)
- **附属资源：** https://huggingface.co/datasets/xuanzhu07/ManiSkill-Fine
- **附属资源：** https://huggingface.co/xuanzhu07/Sight-RLT

## 核心摘录

1. 先用有效 token 的通道均值作为无需训练的全局读出，Action-Q 则用动作示范训练视图内注意力，保留夹爪与物体附近的局部几何线索。Actor 与 critics 可根据当前条件决定如何使用各读出，而不是仅以重建原隐藏特征为目标。 对 wiki 的映射：[详情](../../wiki/entities/paper-sight-rlt.md#核心原理)。
2. 论文表 1，ManiSkill-Fine 四任务见过初始化平均成功率 61.84% 对 RLT 的 50.57%，未见初始化 40.52% 对 31.98%，均是仿真。表 3 的三项真机任务平均为 67.8% 和 53.3%，属不同实验，并非上述仿真套件的真机结果。 对 wiki 的映射：[详情](../../wiki/entities/paper-sight-rlt.md#评测)。
3. 公开代码以相同基础策略、交互预算和评测设置比较读出，不能把差值解读为任意 VLA 或任务都改善。公开数据 1,300 条是四项仿真任务的示范，不是完整真机轨迹。单独评估局部敏感度、RLT 的压缩损失与后融合的贡献。 对 wiki 的映射：[详情](../../wiki/entities/paper-sight-rlt.md#对比与消融)。
