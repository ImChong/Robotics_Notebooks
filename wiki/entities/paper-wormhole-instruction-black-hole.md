---
type: entity
project_id: wormhole-instruction-black-hole
arxiv: "2611.34280"
tags: [paper, robotics, whu, style3d]
status: complete
updated: 2026-11-30
summary: "当固定策略被当前物理状态锁在旧任务时，不仅换文字，还把末端转移到新任务可接管的状态。"
project: https://github.com/xtli12/WarmHole
code: https://github.com/xtli12/WarmHole
original:
  - ../../sources/papers/wormhole-instruction-black-hole_arxiv_2611_34280.md
sources:
  - ../../sources/papers/wormhole-instruction-black-hole_arxiv_2611_34280.md
  - ../../sources/repos/warmhole-libero.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ./paper-dtu-bench.md
  - ../../roadmap/depth-vla.md
---

# 用最优传输让 VLA 执行中换指令 / Escaping the Instruction Black Hole of Vision-Language-Action Policies via Optimal-Transport Wormholes

## 一句话定义

当固定策略被当前物理状态锁在旧任务时，不仅换文字，还把末端转移到新任务可接管的状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action Model | 视觉语言动作模型 |
| OT | Optimal Transport | 最优传输 |
| CIG | Contrastive Instruction Guidance | 对比指令引导 |

## 核心信息

- **作者／机构：** Xuetao Li 等；武汉大学、Style3D Research、长安汽车相关实验室
- **提交／版本：** 11 月 25 日；[arXiv:2611.34280v1](https://arxiv.org/abs/2611.34280v1)
- **公开实现：** 官方仓库含 LIBERO 客户端、openpi 策略服务器、入口构建和运行脚本；仅静态核对，未运行策略。

## 为什么重要

固定示范中承诺之后状态足以识别原任务，监督并不能迫使模型继续读新的指令。

## 核心原理

1. 先定义传输比和事件视界，区分早期指令有效与承诺后被忽略。
2. 以同任务旧延续采样和新任务接近阶段状态作匹配两端，熵正则最优传输选入口。
3. 限速完成抬升、转移、稳定，再交给未改权重策略；论文另研究用教师轨迹蒸馏的注意力方案。

## 流程总览

```mermaid
flowchart LR
  A["中途收到新指令"] --> B
  B["采样旧任务延续与新任务入口库"] --> C
  C["Sinkhorn 匹配入口"] --> D
  D["限速抬升与转移"] --> E
  E["冻结策略接手"]
```

## 源码运行时序图

以下按公开源码静态核对，未复跑模型。

```mermaid
sequenceDiagram
  actor E as LIBERO 环境
  participant C as bh_client.py
  participant P as bh_server.py / openpi
  participant M as wormhole.py
  E->>C: 当前观测与切换步
  C->>P: 请求旧任务多样本延续
  P-->>C: 候选延续动作
  C->>M: 旧延续与新任务入口库
  M-->>C: select_mouth 返回新入口
  C->>E: Tunnel 推进限速迁移
  C->>P: 新指令下推理
  C->>E: 恢复策略执行
```

## 实验与评测

指定 LIBERO-Spatial 任务对，承诺后默认 π₀ 0%、π₀.₅ 1.2%，Wormhole 两者均为 93.1%（每行 160 次，95% CI 88.1–96.1，无旧目标捕获）。AW 蒸馏是另一实验，其 92.1% 不应混入。该场景移除 OT 并未改变被选入口，未证明 OT 本身的增益。

## 结论

当固定策略被当前物理状态锁在旧任务时，不仅换文字，还把末端转移到新任务可接管的状态。

- 提前建立不重叠入口库和开发、测试划分。
- DTU-Bench 用运行时任务更新评估适应；Wormhole 对给定仿真任务对设计有明确可达入口的切换补丁。
- 需要同工作空间绝对位姿入口和上方无障碍通道；仿真晚切换隐式释放持物，真机要显式规划安放或释放。两种基座同属一个模型族，不代表开放任务泛化。

## 与其他工作对比

- [DTU-Bench](paper-dtu-bench.md)：DTU-Bench 用运行时任务更新评估适应；Wormhole 对给定仿真任务对设计有明确可达入口的切换补丁。

## 工程实践

提前建立不重叠入口库和开发、测试划分；测成功率之外还测动作跳变、穿越路径和在线成本。

## 局限与风险

需要同工作空间绝对位姿入口和上方无障碍通道；仿真晚切换隐式释放持物，真机要显式规划安放或释放。两种基座同属一个模型族，不代表开放任务泛化。

## 关联页面

- [方法背景](../methods/vla.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 4](../../roadmap/depth-vla.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/wormhole-instruction-black-hole_arxiv_2611_34280.md)
- [官方源码归档](../../sources/repos/warmhole-libero.md)

## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.34280v1) · [PDF](https://arxiv.org/pdf/2611.34280v1) · [HTML](https://arxiv.org/html/2611.34280v1)
- [作者提供的入口](https://github.com/xtli12/WarmHole)
- [公开实现](https://github.com/xtli12/WarmHole)
