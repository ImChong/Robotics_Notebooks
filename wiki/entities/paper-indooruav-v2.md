---
type: entity
project_id: indooruav-v2
tags: [paper, benchmark, vln, simulation]
status: complete
updated: 2026-12-19
arxiv: "2612.20084"
project: https://valyentinee.github.io/IndoorUAV-v2/
code: https://github.com/valyentinee/IndoorUAV-v2
summary: "在 10,000 个带碰撞几何的室内仿真场景中分别评测短段动作和跨房间语言导航，并将到达目标、路径对齐与碰撞分开计分。"
original:
  - ../../sources/papers/indooruav-v2-arxiv-2612-20084.md
sources:
  - ../../sources/papers/indooruav-v2-arxiv-2612-20084.md
  - ../../sources/sites/indooruav-v2.md
  - ../../sources/repos/indooruav-v2.md
  - ../../sources/datasets/indooruav-v2-modelscope.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/embodied-agent-benchmarking.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./paper-worldvln-aerial-vln-wam.md
---

# IndoorUAV-v2：大规模室内无人机视觉语言导航基准 / IndoorUAV-v2: Benchmarking Indoor Vision-Language UAV Navigation at Larger Scale and Higher Fidelity

## 一句话定义

在 10,000 个带碰撞几何的室内仿真场景中分别评测短段动作和跨房间语言导航，并将到达目标、路径对齐与碰撞分开计分。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLN | Vision-Language Navigation | 跟随跨区域自然语言路线 |
| VLA | Vision-Language-Action | 本文指跟随较短移动指令 |
| RoomSR | Room Success Rate | 终点位于目标房间或空间区域 |
| CR / CSR | Collision Rate / Collision Step Ratio | 至少发生一次碰撞的回合占比 / 每回合碰撞步数占比的平均 |

## 为什么重要

在墙的另一侧离目标很近，也可能没有到正确的房间；反过来，在大房间里距特定终点略远也不一定走错。RoomSR 与终点距离互补，同时要单报碰撞。作者为 Yu Liu、Bosijin Zhang、Hubert Lim、Xu Liu、Xida Liu、Manni Cui、Zhouhui Lian，来自北京大学王选计算机研究所与华中科技大学电子信息与通信学院。

## 核心原理

Realsee3D 的 1,000 个实景扫描与 9,000 个合成场景，生成共享度量坐标的两类资产：深度监督的 2D Gaussian Splatting 负责外观，显式网格负责碰撞。UE5 与 ProjectAirSim 用于生成包含连续六自由度动力学的仿真飞行记录；从 691,120 条基准轨迹派生 2,697,915 条 VLN 任务、3,078,444 条 VLA 任务，含不同指令表述，不能把任务数等同独立轨迹数或真机试飞数。

论文的 NavMaster 用多模态路线规划器安排下一子任务，微调的 π0.5 给出动作提议，执行监督模块按观测审阅、修订或返回上层。局部完成并不结束整条路线；最终终止由路线层确认。

```mermaid
flowchart LR
  A["场景观测与度量坐标"] --> B["分离外观资产和碰撞网格"]
  B --> C["UE5 与 ProjectAirSim 生成仿真轨迹"]
  C --> D["质量筛选与分层语言标注"]
  D --> E["短段 VLA 与长程 VLN 分轨测试"]
  E --> F["分别报告路径、到达与碰撞"]
```

## 工程实践

官方仓已发布 UE5 侧的场景接入、物理采集与一个无需权重的在线观测示例。物理采集与在线示例不是同一模式：后者用非物理 SetPose 逐步更新，记录碰撞但不自动结束回合。没有发布论文训练权重或完整评分应用的证据。已在固定版本运行 13 项标准库示例测试，包含本机 HTTP 与模拟回调；未启动 UE5、未复现论文成绩或飞行实机。

## 源码运行时序图

按固定提交中 `ue5/evaluation/online.py` 的 `episode`、`observe`、`infer`、`query_collision`、`move` 及 `evaluation/policy.py` 静态核对。下图只对应仓库的无权重仿真示例，不是论文 NavMaster 的完整实现；物理轨迹采集是另一条 `trajectory/fly.py` → `trajectory/capture.py` 入口。

```mermaid
sequenceDiagram
  participant E as 在线示例控制循环
  participant U as UE5 仿真观察器
  participant P as 示例策略接口
  E->>U: 读取初态并取得 RGB
  loop 示例决策
    E->>P: 发送观测与指令
    P-->>E: 返回姿态增量或停止
    E->>U: 记录碰撞查询并请求非物理位姿更新
    U-->>E: 返回位姿读回和新图像
  end
```

## 评测

- **短段 VLA（表 2）：** 各模型共用约 22,000 个抽样测试回合。作者报告微调 π0.5 的全分组 SR 为 53.94%、CR 为 7.42%；成功同时要求终点三维距离与偏航误差满足阈值。
- **长程 VLN（表 3，附录 E.1）：** GPT-6 Astra 与 NavMaster 使用从 8,000 条测试轨迹抽出的同一批 3,000 条；微调 VLN 基线使用全部 8,000 条。NavMaster 对 Astra 的 1.5 米终点 SR 为 58.09% 对 52.93%，RoomSR 为 67.21% 对 62.57%，CR 为 63.81% 对 72.86%，但 nDTW 为 46.83% 对 51.76%。到达改善不代表更贴合参考路线，也不代表飞行无碰撞。

## 对比与消融

附录表 4 的直接 Sol 控制变体，1.5 米 SR 为 61.44%、CR 为 79.49%，相比 NavMaster 是更高到达率配上更高碰撞率。预先锁定子任务的静态计划变体的 CR 虽更低（58.22%），但 1.5 米 SR 降到 11.74%。应在固定轨迹、指令和预算下同时读到达与碰撞，不能单拿一列安全指标选方案。

## 局限与风险

论文结果来自仿真。1,000 个实景扫描只描述场景来源，不是真机验证。ModelScope 官方入口可打开，但可见文件树仅有 `.gitattributes` 和空的 README，不能确认场景、轨迹、标注和权重已下载可用。源码的有碰撞记录也不等于经过安全认证的无人机控制。

## 结论

相对 v1，v2 增加了明确的场景碰撞几何、连续动力学与区域到达评测。用它比较策略时，先核对飞行模式与测试子集，再同时报告终点、房间、路线和碰撞指标。

## 关联页面

- [视觉–语言导航](../tasks/vision-language-navigation.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照室内无人机 VLN/VLA 碰撞与区域到达指标在具身基准选型中的口径。
- [WorldVLN](paper-worldvln-aerial-vln-wam.md)：原方法页所述 IndoorUAV 是上一代任务协议，不能把对应结果直接当作 v2 分数。

## 参考来源

- [论文 PDF v1](https://arxiv.org/pdf/2612.20084v1) · [作者项目页](https://valyentinee.github.io/IndoorUAV-v2/)
- [固定 UE5 示例仓](https://github.com/valyentinee/IndoorUAV-v2/tree/ceab275f656d42092801ece4178705ab793370b1) · [ModelScope 入口](https://modelscope.cn/datasets/valyentine/IndoorUAV-v2)

## 继续阅读

参照[导航纵深 Stage 4](../../roadmap/depth-navigation.md)，比较地面 VLN、短段动作和跨区域飞行在观测、回合终止与碰撞评分上的区别。
