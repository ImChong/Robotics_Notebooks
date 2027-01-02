---
type: entity
project_id: 3dcodeverse
arxiv: "2610.22341"
project: https://3dcodeverse.com/
code: https://github.com/gaoypeng/3dcodeverse
tags: [3d-generation, simulation, agent, usc, yale, google-deepmind]
status: complete
updated: 2027-01-02
summary: "3DCodeVerse 将可执行三维代码数据集与多智能体生成和几何验证闭环结合，用于生成可编辑场景和资产。"
related:
  - ./paper-spatial-coding-first-exam.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/coding-agent-verification-loops.md
  - ./3d-model-anything.md
  - ./gitingest.md
original:
  - ../../sources/papers/3dcodeverse.md
sources:
  - ../../sources/papers/3dcodeverse.md
  - ../../sources/sites/3dcodeverse.md
  - ../../sources/repos/3dcodeverse.md
authors:
  - "Yipeng Gao"
  - "Ziyao Zeng"
  - "Jinfa Huang"
  - "Yijiang Li"
  - "Haolin Xiong"
  - "Wang Qin"
  - "Xinlei Yu"
  - "Youheng Yao"
  - "Jie Zhang"
  - "Kun-Yu Lin"
  - "Rong Liu"
  - "Yinyuan Zhao"
  - "Yajie Zhao"
  - "Meiqi Guo"
  - "Jiebo Luo"
  - "Lei Shu"
  - "Yunhao Ge"
  - "Xinyu Hu"
  - "Laurent Itti"
---

# 3DCodeVerse：以代码构建三维世界

> 署名核对（2027-01-02）：[arXiv:2610.22341v1 作者元数据](https://arxiv.org/abs/2610.22341v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

3DCodeVerse 结合三维可执行代码数据集和多智能体生成框架，以代码生成、检查并迭代修改三维资产。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 规划任务并生成代码 |
| VLM | Vision-Language Model | 检查多视角渲染 |
| DAG | Directed Acyclic Graph | 编排生成与组装任务 |
| URDF | Unified Robot Description Format | 描述机器人或关节结构 |

## 为什么重要

几何代码的实际执行结果可用网格和渲染复核，不必只依赖语言模型评价程序文本。

## 核心机制

规划器将需求拆分为组件和约束，智能体生成代码并组装；执行日志、空间测量和多视角视觉评估共同驱动局部修复。几何测量可限制或否决与之冲突的视觉评分。成果是可执行、可编辑的程序，支持 Blender、Three.js、URDF 等环境。

项目页的 2M 指约 201 万代码与条件配对，来自约 26.96 万个程序，不等于 200 万个不同程序。数据来自公开资源、格式转换及智能体生成，验证覆盖因来源而异。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户
  participant C as 3dcode CLI
  participant O as 编排器
  participant A as 编程智能体
  participant S as 空间工具
  participant J as 视觉评估
  U->>C: 提供提示和生成类型
  C->>O: 启动 make
  O->>A: 规划并生成代码
  A->>S: 执行、测量和渲染
  S-->>O: 日志与几何检查
  O->>J: 提交多视角渲染
  J-->>O: 返回评估结果
  O->>A: 下发修复任务
  O-->>U: 保存最佳结果与记录
```

官方 `harness/README.md` 提供 `3dcode doctor` 和 `3dcode make` 入口；实际运行需按官方指南配置模型和环境。

## 评测结果

论文在 805 项固定任务上报告微调改善执行率；其 90% 人工偏好胜率仅针对论文所述的同一模型、特定对象任务和对照条件。

## 结论

这是一套以可验证代码为中心的资产生成研究框架，适合探索三维建模和仿真资产制作。

- 先确定目标环境及尺度、碰撞、关节等约束，再检查生成代码。
- 视觉好看不代表几何与物理属性正确，真实仿真用途仍需额外验证。
- 项目官方公开代码与数据；代码 Apache-2.0，数据许可独立，商业使用应逐项核对。
- 论文展示 MuJoCo 应用，并未证明生成资产自动具备准确物理参数或可直接训练机器人。

## 与其他工作对比

- **对 [3D Model Anything](./3d-model-anything.md)：** 二者都用编程智能体迭代生成可编辑三维内容；3D Model Anything 以 LiDAR 与照片等实景扫描为证据重建室内场景，3DCodeVerse 则以需求描述与可执行代码数据集驱动资产生成，并用几何测量约束视觉评分。前者偏「还原现有场景」，后者偏「按约束创建资产」。
- **对 [Agentic Real2Sim](./paper-agentic-real2sim.md)：** Agentic Real2Sim 把真机交互 episode 转为可回放的 MuJoCo 孪生；3DCodeVerse 虽展示 MuJoCo 应用，但未证明生成资产具备准确物理参数，选型时应区分「可回放孪生」与「可编辑资产」两种目标。

## 关联页面

- [Spatial Coding First Exam](./paper-spatial-coding-first-exam.md)：120真实目标、六数据集、度量尺度原生代码重建协议。

- [3D Model Anything](./3d-model-anything.md) — 用实景扫描证据重建可编辑室内场景。
- [Gitingest](./gitingest.md) — 代码上下文准备工具，可作为代码阅读的辅助。
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：3DCodeVerse 通过多智能体生成并迭代修复可执行三维场景与 URDF 资产代码，可直接服务于可编辑仿真场景构建。
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：3DCodeVerse 采用 DAG 规划拆解需求，并以代码执行日志、空间几何测量与多视角视觉评估组成闭环修复反馈循环。

## 工程实践

固定方言的运行版本、测试集及随机种子。表 2 的 212 题综合测试中，9B 从 0 到 84.9%，27B 从 51.9 到 92.9%；前者只 SFT，后者 SFT+DPO，不能直接把两者增幅解释成规模消融。

## 局限与风险

运行通过只表示产生结果（GLSL 为成功编译），对目标的 mesh F@0.05 与渲染相似度另外计分；失败项在两项保真度上记零。

## 参考来源

- [论文归档](../../sources/papers/3dcodeverse.md)
- [项目页归档](../../sources/sites/3dcodeverse.md)
- [官方仓库归档](../../sources/repos/3dcodeverse.md)

## 推荐继续阅读

- [论文](https://arxiv.org/abs/2610.22341)
- [Harness 使用说明](https://github.com/gaoypeng/3dcodeverse/tree/main/harness)
