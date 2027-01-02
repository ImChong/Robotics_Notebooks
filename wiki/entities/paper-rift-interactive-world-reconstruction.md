---
type: entity
project_id: rift-interactive-world-reconstruction
arxiv: "2611.41314"
code: https://github.com/JunhaoWu7/RIFT
project: https://rift-team.github.io/
status: complete
updated: 2027-01-02
tags: [paper, real2sim, benchmark, simulation]
summary: "用单张室内照片检验重建场景能否重建、渲染、按正确的关节运动，并支持接触操作。"
original:
  - ../../sources/papers/rift_interactive_world_reconstruction_arxiv_2611_41314.md
sources:
  - ../../sources/papers/rift_interactive_world_reconstruction_arxiv_2611_41314.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/ai-benchmark-evaluation.md
  - ../tasks/manipulation.md
  - ./paper-neoworld-pro.md
authors:
  - "Junhao Wu"
  - "Haoyun Yang"
  - "Yixiao Huo"
  - "Alex Zhou"
  - "Yongchao Chen"
---

# RIFT：单图重建可交互世界的保真度评测 | RIFT: How Faithfully Can Agents Reconstruct Interactive Worlds?

> 署名核对（2027-01-02）：[arXiv:2611.41314v2 作者元数据](https://arxiv.org/abs/2611.41314v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

用单张室内照片检验重建场景能否重建、渲染、按正确的关节运动，并支持接触操作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RIFT | Reconstruction and Interaction Fidelity Test | 单图交互重建基准 |
| IR | Intermediate Representation | 专用方法提交的中间表示 |
| MJCF | MuJoCo XML Format | MuJoCo 场景表达 |

## 为什么重要

RIFT100 从 88 个真实扫描房间抽出 100 项任务、覆盖 10 类室内场景；隐藏家具位置和部件标注。统一协议分别测外观、三维布局、交互和净环境重建，覆盖 MuJoCo、Isaac Sim、SAPIEN。

## 核心机制与流程

```mermaid
flowchart LR
    A["输入照片"]
    B["隔离环境重建"]
    C["干净环境重建与编译"]
    D["独立评分和接触测试"]
    A --> B --> C --> D
```

## 源码运行时序图

按 [固定提交的入口](https://github.com/JunhaoWu7/RIFT/blob/6d9aa1381813923fa8c159fd7c15fac3b2d83064/r2s/cli.py) 和公开运行文档核对；未运行整套评测。

```mermaid
sequenceDiagram
    participant U as 操作者
    participant C as r2s CLI
    participant E as 重建运行容器
    U->>C: 选择样例或评测配置
    C->>C: 按参数选择任务与运行环境
    C->>E: 传入当前运行配置
    E-->>C: 生成场景提交和运行产物
    C-->>U: 独立 evaluate 按冻结协议重建与评分
```

## 实验与评测

作者同时比较六个编码智能体和四个专用单图方法。另做双臂 Franka Research 3 验证，未微调基线、用原始重建训练、用校准重建训练的平均成功率分别为 0.0%、16.7%、30.0%；这不是 RIFT100 总体成功率。

## 与其他工作对比

[对照：NeoWorld-Pro](paper-neoworld-pro.md)。NeoWorld-Pro 主要是根据单图生成交互式场景的方法；RIFT 是可在多个仿真器中检验重建结果的统一协议。与仓库内 arXiv:2608.11521 的同名 Rift 不是同一论文。 两者一个评测重建，另一个研究动作模型中的视觉预见。

## 工程实践

先跑一个公开样例，保存任务 ID、容器与评分版本；对同一门体分别核查关节轴、碰撞体自锁、可达性和带物体的接触结果。

## 局限与风险

评测容器和 Apache-2.0 源码已公开；数据逐来源授权，66 个 ScanNet++ 任务需独立取得扫描并本地生成。单视角遮挡处无唯一解，仿真得分不能替代真实接触验证。

## 结论

重建结果应同时通过静态几何、关节运动与机器人接触验证；干净环境能重建是复用的前提，不等价于功能通过。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [基准评测](../methods/ai-benchmark-evaluation.md)
- [机器人操作](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [原文与核对归档](../../sources/papers/rift_interactive_world_reconstruction_arxiv_2611_41314.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.41314v1) · [PDF](https://arxiv.org/pdf/2611.41314v1) · [原文 HTML](https://arxiv.org/html/2611.41314v1) · [项目主页](https://rift-team.github.io/) · [作者源码](https://github.com/JunhaoWu7/RIFT) · [官方数据](https://huggingface.co/datasets/JunhaoWu7/RIFT)

## 推荐继续阅读

- [NeoWorld-Pro](paper-neoworld-pro.md)
