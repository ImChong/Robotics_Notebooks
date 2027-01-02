---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2606.05254"
venue: "arXiv 2026"
summary: "Compresses WAM inference to a single step per modality, 348× speedup on RoboTwin 2.0."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_05254_flash-wam-modality-aware-distillation-fo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2606-05254-flash-wam-modality-aware-distillation-for-world_arxiv_2606_05254.md
  - ../../sources/repos/nu-world-model-embodied-ai-flash-wam.md
  - ../../sources/sites/sa-2606-05254-flash-wam-modality-aware-distillation-for-world-project.md
original:
  - ../../sources/papers/sa-2606-05254-flash-wam-modality-aware-distillation-for-world_arxiv_2606_05254.md
authors:
  - "Arman Akbari"
  - "Ci Zhang"
  - "Arash Akbari"
  - "Lin Zhao"
  - "Yixiao Chen"
  - "Weiwei Chen"
  - "Xuan Zhang"
  - "Geng Yuan"
  - "Yanzhi Wang"
institutions: [northeastern-us]
---

# Flash-WAM

**Flash-WAM: Modality-Aware Distillation for World Action Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 186/571** 篇，分组 **61 Cascaded WAM**。

> 署名核对（2027-01-02）：[arXiv:2606.05254v2 作者元数据](https://arxiv.org/abs/2606.05254v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2606.05254v2) 中明确匹配的已注册机构：Northeastern University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Compresses WAM inference to a single step per modality, 348× speedup on RoboTwin 2.0.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Compresses WAM inference to a single step per modality, 348× speedup on RoboTwin 2.0.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    C["上下文 C：历史观测、历史动作、语言指令"] --> T["冻结 Teacher WAM（带 CFG 的 Euler 步）"]
    T --> TG["教师 Euler 步得到更低噪声目标点"]
    TG --> EMA["EMA target 网络"]
    C --> S["Student（视频流与动作流共享骨干）"]
    S --> FV["视频流：标准 consistency 函数 f_v = c_skip·x + c_out·x̂0"]
    S --> FA["动作流：线性缩放 consistency 函数 f_a = x − σ·v_a"]
    EMA --> LOSS["consistency 损失：Student 输出与 EMA 目标一致"]
    FV --> LOSS
    FA --> LOSS
    LOSS --> D["部署：每个模态单步去噪（视频 + 动作）"]
```

图依据：论文 §2 Background、§3.2 问题形式化、§4 方法（4.1–4.2）/ Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 186/571 |
| 分组 | 61 Cascaded WAM |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.05254> |

## 核心机制（归纳）

Flash-WAM 分别蒸馏视频与动作分支，通过教师速度推进噪声状态，降低联合推理的步数。

## 评测与指标

RoboTwin 的 1v/1a 在 L40S 上为 347 ms 每块，成功率 81.41%，教师为 8.1 s、91.25%。G1 每任务每法测试 20 次，1v/2a 为 60.0%，仅蒸馏视频为 43.3%。两种口径的教师步数也不同。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

视频与动作支路的步数配置会改变延迟和任务成功率。

- 同步报告两路采样步数。
- 把每块延迟与实际任务闭环频率分开。
- 在真机同一组任务上对照联合蒸馏和仅蒸馏视频。

## 原文核对

通读正文第 1–6 节、表 1–9、附录 A–B 与真机评测配置。

[论文 PDF](https://arxiv.org/pdf/2606.05254v2) · [原文归档](../../sources/papers/sa-2606-05254-flash-wam-modality-aware-distillation-for-world_arxiv_2606_05254.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as distillation/run.sh
  participant T as Trainer
  participant M as 教师
  participant O as 在线学生
  participant G as 目标学生
  S->>T: torchrun 启动指定蒸馏模式
  T->>M: 计算条件教师速度并推进噪声状态
  T->>O: 在起始噪声生成预测
  T->>G: 在推进后的噪声状态生成目标
  T->>T: 用分支掩码比较输出并更新训练状态
```

公开蒸馏运行路径区分教师、在线学生与目标学生，视频、动作损失的配置分别生效。

> 核对依据（2026-12-09）：[`NU-World-Model-Embodied-AI/Flash-WAM@5b8df13e`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/tree/5b8df13e9db24fb15ce42ff5ccc60a4015195960) · [`README.md`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/blob/5b8df13e9db24fb15ce42ff5ccc60a4015195960/README.md)、[`distillation/run.sh`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/blob/5b8df13e9db24fb15ce42ff5ccc60a4015195960/distillation/run.sh)、[`distillation/train.py`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/blob/5b8df13e9db24fb15ce42ff5ccc60a4015195960/distillation/train.py)、[`distillation/step.py`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/blob/5b8df13e9db24fb15ce42ff5ccc60a4015195960/distillation/step.py)、[`distillation/trainer.py`](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM/blob/5b8df13e9db24fb15ce42ff5ccc60a4015195960/distillation/trainer.py)。

## 工程实践

记录每模态推理步数与块执行周期。比较真机模型优先用同一任务集和推理预算，不将仿真速度比当作硬件回路频率。

## 常见误区与局限

结果依赖教师轨迹质量、两支路的去噪步数以及硬件。跨 L40S 仿真与 G1 真机比较时需保留各自配置。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2606-05254-flash-wam-modality-aware-distillation-for-world_arxiv_2606_05254.md)
- [官方源码及版本](../../sources/repos/nu-world-model-embodied-ai-flash-wam.md)
- [官方项目页核对](../../sources/sites/sa-2606-05254-flash-wam-modality-aware-distillation-for-world-project.md)
- [`sources/papers/sun_awesome_wm_2606_05254_flash-wam-modality-aware-distillation-fo.md`](../../sources/papers/sun_awesome_wm_2606_05254_flash-wam-modality-aware-distillation-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.05254>
- [arXiv PDF](https://arxiv.org/pdf/2606.05254)：已通读方法部分（实验与附录以略读为准）：摘要、§2 Background（流匹配与 consistency distillation）、§3.2 问题形式化、§4 方法（4.1、4.2）；联合目标的具体组合式与实验章节略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.05254)
