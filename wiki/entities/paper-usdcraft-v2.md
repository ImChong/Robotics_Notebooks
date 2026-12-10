---
type: entity
tags: [paper, robotics]
status: complete
project_id: usdcraft-v2
arxiv: "2612.03411"
project: "https://nvlabs.github.io/USDCraft/v2/"
code: "https://github.com/NVlabs/USDCraft"
updated: 2026-12-05
original:
  - ../../sources/papers/usdcraft-v2_arxiv_2612_03411.md
sources:
  - ../../sources/papers/usdcraft-v2_arxiv_2612_03411.md
  - ../../sources/sites/usdcraft-v2-project.md
  - ../../sources/repos/usdcraft-v2.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/sim2real-transfer-workflow.md
summary: "用物理类型化的可执行部件程序生成软硬混合仿真资产，将开发集失败修复沉淀为可复用规则。"
---

# USDCraft v2：可自我改进的物理类型化仿真资产生成（USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation）

Chuanrui Zhang、Duomin Wang、Zaijia Yang 等（NVIDIA、NTU、PKU），[arXiv:2612.03411v1](https://arxiv.org/abs/2612.03411v1)，2026-12-02 提交。

## 一句话定义

用物理类型化的可执行部件程序生成软硬混合仿真资产，将开发集失败修复沉淀为可复用规则。

## 英文缩写速查

| 缩写 | 英文全称 | 文中含义 |
|---|---|---|
| USD | Universal Scene Description | 描述部件及物理属性的场景格式 |

## 为什么重要

资产不仅要能加载并长得像，受拉、压、折、悬挂时也应有正确响应。

## 核心机制

生成以文字或照片为输入；重建由网格量几何、用照片解释功能。部件分刚体、杆、壳、体积；液体不属于第五部件类型，而是刚性容器的粒子流体内容物。耦合只在刚体间提供自由关节，软部件用固定耦合。开发阶段在 Isaac Sim 按动作库测试，反馈失败视频以修规则；新资产可用静态验证，不必每次用仿真修复。

```mermaid
flowchart LR
  N0["输入和物理类型"]
  N1["编写部件程序"]
  N2["SDK 编译和静态检查"]
  N3["资产记录"]
  N4["可选 PhysX 动作验证"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## 工程实践

固定源码架构明确区分生成和重建，以及相同 Host 经 Codex 或 API provider 的运行路径。Host 只检查模型能执行和导出、引用可解析，没有质量打分，不能取代 usdcraft eval；动态检查要求 NVIDIA GPU 与项目指定的 Isaac Sim 和 Isaac Lab。数据集 [USDCraft-Daily-10K](https://huggingface.co/datasets/nvidia/USDCraft-Daily-10K) 有 2,500 类、每类 4 件；代码与数据条款分别查看。

## 源码运行时序图

[公开源码](https://github.com/NVlabs/USDCraft/tree/8522224eb333df7752bd7b8fe291720e3e54e467)的运行主链：

```mermaid
sequenceDiagram
  participant U as 使用者
  participant H as CLI 与 Host
  participant A as Author
  participant S as Isaac Sim
  U->>H: 发起生成或重建预检
  H->>A: 经 provider 传递任务和工具
  A->>H: 提交 model.py
  H->>H: 校验导出并保存资产记录
  opt 独立动态验收
    U->>H: 运行 usdcraft eval
    H->>S: 加载资产并执行动作测试
    S-->>H: 回传运行结果
  end
```

## 对比与评测

v1 以刚性部件为主，v2 增加混合软硬部件和动作验证。表 3 在 DailyAct 60 件测试资产（52 件可变形）上报告可变形组 98.1% 稳定率和 90.0% 动作成功率，前者按资产、后者按动作运行计。表 6 的静态检查只检出 170 个不稳定资产中的 123 个；表 7 用每项 100 条仿真示范训练策略，UR7e 与 PiPER 的真机测试每配置 20 次。

## 局限

指标绑定测试动作、材料和 PhysX 设置；不代表实物接触力一致，Newton 支持仍在计划中。未复跑生成、GPU 仿真及真机。

## 结论

资产不仅要能加载并长得像，受拉、压、折、悬挂时也应有正确响应。

## 关联

- [robot-simulation-scene-generation](../methods/robot-simulation-scene-generation.md)
- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [原文归档](../../sources/papers/usdcraft-v2_arxiv_2612_03411.md) · [HTML](https://arxiv.org/html/2612.03411v1) · [PDF](https://arxiv.org/pdf/2612.03411v1)
- [项目归档](../../sources/sites/usdcraft-v2-project.md) · [源码归档](../../sources/repos/usdcraft-v2.md)

## 推荐继续阅读

- 使用 [相关方法](../methods/robot-simulation-scene-generation.md) 区分论文假设与实际部署条件。
