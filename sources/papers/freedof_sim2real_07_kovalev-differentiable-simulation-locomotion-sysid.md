# Achieving precise and reliable locomotion with differentiable simulation-based system identification

- **核对范围：** [arXiv 2508.04696v1 PDF](https://arxiv.org/pdf/2508.04696v1)，共 6 页；核对正文 I–VI、表 I、相关图及参考文献。
- **通读：** 已完成

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [07/44]）

- **标题：** Achieving precise and reliable locomotion with differentiable simulation-based system identification
- **类型：** paper
- **出处：** IROS 2025
- **章节：** 系统辨识（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2508.04696>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 用可微仿真梯度替代纯采样优化，在高维参数空间做精确 locomotion SysID。
- **沉淀到 wiki：** [`wiki/entities/paper-kovalev-differentiable-simulation-locomotion-sysid.md`](../../wiki/entities/paper-kovalev-differentiable-simulation-locomotion-sysid.md)

## 核心摘录（归纳）

- 文内「可微仿真做辨识」代表，与伴随敏感度分析同数学脉络。
- 可微物理引擎 + 梯度优化拟合真机轨迹。

## 对 wiki 的映射

- [paper-kovalev-differentiable-simulation-locomotion-sysid](../../wiki/entities/paper-kovalev-differentiable-simulation-locomotion-sysid.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 复核补记 · 2026-12-12

- 表 I 实机同命令比较，平均位置漂移 1.13→0.16 m、航向偏差 109°→27°，指令方向位移 1.12→1.64 m。三个指标不可换算为成功率。
- 需对齐测量状态序列、模型参数和控制频率。状态轨迹上的预测改善与重训策略真机改善是两个验证阶段；其他硬件仍需要独立验证参数能否从同样观测中识别。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-kovalev-differentiable-simulation-locomotion-sysid.md)。
