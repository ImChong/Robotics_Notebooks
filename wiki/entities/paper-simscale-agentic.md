---
type: entity
project_id: simscale-agentic
arxiv: "2611.41502"
project: https://simscale-agentic.github.io/
status: complete
code: https://github.com/ARISE-Initiative/simscale
updated: 2026-12-03
tags: [paper, sim2real, synthetic-data, bimanual]
summary: "用类别级资产生成器和一条仿真人工示范生成多几何、多姿态的双臂训练数据。"
original:
  - ../../sources/papers/simscale_agentic_arxiv_2611_41502.md
sources:
  - ../../sources/papers/simscale_agentic_arxiv_2611_41502.md
  - ../../sources/repos/simscale-infrastructure.md
  - ../../sources/datasets/simscale-datasets.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-policy-learning.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-real2worlds2real.md
---

# SimScale：用智能体扩展仿真数据并迁移至真机 | SimScale: Agentic Simulation Data Scaling for Sim-to-Real Policy Learning

## 一句话定义

用类别级资产生成器和一条仿真人工示范生成多几何、多姿态的双臂训练数据。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RGB | Red Green Blue | 视觉策略输入 |
| VLM | Vision-Language Model | 资产和演示构造的多模态智能体 |
| IL | Imitation Learning | 用生成轨迹训练策略 |

## 为什么重要

AssetEngine 从类别图像提炼共享结构与几何变化，由覆盖批评器和几何验证器分别反馈；DemoEngine 从原示范提炼过程并编写可移植脚本，之后用 DexMimicGen 改变物体初始姿态并扩展轨迹。

## 核心机制与流程

```mermaid
flowchart LR
    A["类别与检索图像"]
    B["生成器和几何校验"]
    C["单条示范改写及扩增"]
    D["训练策略与真机测试"]
    A --> B --> C --> D
```

## 源码运行时序图

以下对齐 `ARISE-Initiative/simscale @ 5b9bdd7` 的公开标注（`scripts/mimic/annotate_demos.py`）、数据扩增（`scripts/mimic/generate_dataset.py`）与批量评估（`scripts/eval/evaluate.py`）调用链路：

```mermaid
sequenceDiagram
    participant H as YAM 遥操作或发布示范
    participant A as annotate_demos.py
    participant G as generate_dataset.py
    participant D as HDF5 与 LeRobot 分片
    participant E as 评测 worker
    participant P as 外部策略
    H->>A: 提供源示范 HDF5
    A->>G: 提供各臂子任务边界
    G->>G: 采样姿态并运行 DexMimicGen
    G->>D: 保存成功轨迹
    E->>P: 批量传入 RGB 与本体状态
    P-->>E: 返回下一段动作
    E->>E: 执行动作并按槽记录、重置
```

发布仓默认使用双臂 YAM。模型适配器维护每个并行环境的观测历史和动作段；回合结束只清理对应槽位。不把脚本策略的仿真评测当作论文的学习策略真机成绩。

## 实验与评测

论文汇总两种策略架构、三项双臂任务的 5,000 余次真机试验。图 7 的 DINOv3 + FMT 每种任务在最大规模用 160 套资产、16,000 条轨迹，放锅、挂杯、放充电器的平均任务分依次为 97.0%、96.5%、97.0%。每个配置每项任务按 5 组实物、每组 20 次计算；挂杯交接和充电器的中间步骤有部分分，不能把三项分数都称为完整成功率。没有用真实任务轨迹做策略训练，但附录 A.3 仍用真机响应做仿真关节控制器对齐。

**发布数据不是图 7 的训练子集计数。** 发布表合计 56,908 条仿真轨迹、401.07 小时、1,200 个对象条目，分人工源和 SimScale 源。抽查公开分片确认 30 Hz、14 维动作、14 维本体状态及三路 RGB。发布数据由 Isaac Lab 2 生成，仓库当前用 Isaac Lab 3，回放运动可能不同。

## 与其他工作对比

[对照：Real2Worlds2Real](paper-real2worlds2real.md)。Real2Worlds2Real 以少量实景观测重建数字孪生后扩展场景；SimScale 从类别级形状分布与已有单条演示出发，着重覆盖物体几何和可执行示范。

## 工程实践

复现时先用固定提交的放锅 `--dry-run` 核对资产编组和 worker 参数。本次 CPU 检查识别 000000、000003、000004 三对资产，未启动模拟器。后续真正回放前记录 Isaac Lab 版本，分别统计完整成功、部分分、资产迁移通过率；若比较规模，将几何数量与每种几何的轨迹数分开控制。

## 局限与风险

三项真实任务不等于任意类别和任务的泛化，也不能把总真机试验数理解为各配置分母。已核对可运行仿真基础设施和公开数据入口；未确认两个智能体引擎的端到端实现、论文策略训练入口或权重有完整公开发布。

## 结论

这项结果把资产几何多样性与演示覆盖联系起来。复现时应优先验证生成器输出能否稳定支持迁移后的接触，而非只数生成网格。

## 关联页面

- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/simscale_agentic_arxiv_2611_41502.md)
- [官方仿真基础设施归档](../../sources/repos/simscale-infrastructure.md) · [公开数据集归档](../../sources/datasets/simscale-datasets.md) · [共同第一作者 Tianyuan (Roger) Dai 的主页](https://rogerdai1217.github.io/)
- [arXiv 摘要](https://arxiv.org/abs/2611.41502v1) · [PDF](https://arxiv.org/pdf/2611.41502v1) · [原文 HTML](https://arxiv.org/html/2611.41502v1) · [项目主页](https://simscale-agentic.github.io/)

## 推荐继续阅读

- [Real2Worlds2Real](paper-real2worlds2real.md)
