---
type: entity
tags: [paper, simulation, differentiable-simulation, quasi-dynamic, gpu, model-predictive-control, contact-rich]
status: complete
updated: 2026-12-10
project_id: cqdc-warp
arxiv: "2610.21349"
related:
  - ../concepts/differentiable-simulation.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/cqdc-warp_arxiv_2610_21349.md
  - ../../sources/raw/wechat_senlanke_manipulation_33_papers_2026-10-12_16.md
summary: "CQDC-Warp（arXiv:2610.21349）：GPU 加速的可微准动态仿真器，用于批量 MPC 与接触引导的轨迹优化；摘要报告在 Allegro 手内旋转基准的 17,408 次试验中成功率 79.8%，高于 CFree（73.7%）与 IMPACT（65.2%）。"
original: ../../sources/papers/cqdc-warp_arxiv_2610_21349.md
---

# CQDC-Warp：GPU 加速的可微准动态仿真

**CQDC-Warp 把准动态接触仿真放到 GPU 上并保持可微，使接触引导的轨迹优化可以批量运行。**

## 一句话定义

**CQDC-Warp：GPU 加速的可微准动态仿真**：CQDC-Warp（arXiv:2610.21349）：GPU 加速的可微准动态仿真器，用于批量 MPC 与接触引导的轨迹优化；摘要报告在 Allegro 手内旋转基准的 17,408 次试验中成功率 79.8%，高于 CFree（73.7%）与 IMPACT（65.2%）。

## 英文缩写速查

| 缩写 | English | 简要说明 |
|------|---------|----------|
| MPC | Model Predictive Control | 模型预测控制，滚动优化未来动作序列 |
| QDC | Quasi-Dynamic Contact | 准动态接触，在时间步之间近似接触与摩擦的仿真方式（推测：CQDC 的全称按此理解） |
| GPU | Graphics Processing Unit | 图形处理器，用于批量并行计算 |

## 为什么重要

摘要指出，基于梯度的规划有前景，但同时优化运动与接触决策很难；许多规划器运行在 CPU 上，吞吐量有限。

## 流程总览

```mermaid
flowchart TD
    A["观测状态 q_s<br/>+ 上一周期解 U*（Shift 后热启动）"] --> B["任务预先指定<br/>意图接触的机器人连杆"]
    B --> C["重置所有规划 world 到 q_s"]
    C --> D["H 步可微 rollout：<br/>q_k+1 = F(q_k, u_k)"]
    subgraph SIM["CQDC-Warp 单步（GPU 批量并行）"]
        S1["前向运动学"] --> S2["碰撞检测"]
        S2 --> S3["接触求解：柔顺接触凸问题<br/>批量 Newton 法"]
        S3 --> S4["积分"]
    end
    D --> SIM
    SIM --> E["轨迹代价：位姿跟踪 + 正则 + 接触距离/位置代价"]
    E --> F["反传：碰撞几何用采样 softmax 代理梯度，<br/>接触求解用隐式微分，其余用 Warp 自动微分"]
    F --> G["命令序列梯度 G；B(G) 对平移/旋转/关节块分别归一化"]
    G --> H["U ← U − α_j B(G)，每世界保留最优 (U, L)"]
    H -->|"未满 N 次迭代"| C
    H -->|"N 次迭代结束"| I["只执行最优序列的首个命令 u0<br/>下一次观测后重新规划"]
```

图依据：论文 §IV-A/B/D/E（仿真器）、§V-A Algorithm 1 与 §V-B（MPC 与代价）；单步内部顺序按 §IV-E 与 §VI-C 对前向过程的列举整理，箭头顺序为推断。

## 核心信息

| 项目 | 内容 |
|------|------|
| arXiv | [2610.21349](https://arxiv.org/abs/2610.21349) |
| 作者 | Yanchen Ding, Jiayi Chen, Jianfeng Xu, Wei Zhao, Li Yi, He Wang（arXiv 作者列表） |
| 机构 | 未核实（公众号标注"待核实"） |
| 开源状态 | **未核查代码**（摘要页未列代码链接） |

## 核心原理

- **批量可微仿真：** GPU 上并行运行多条候选轨迹。
- **接触引导：** 在规划前指定意图接触，并以软代价鼓励其出现；接触几何与摩擦响应由仿真动力学决定，不预设接触模式时间表。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- 基准为 17 个物体的 Allegro 手内旋转任务（摘要）。
- 源码运行时序图：**不适用**（未核查到官方代码）。

## 评测与结果

- **主基准：** 17 物体 Allegro 手内旋转，共 17,408 次试验（摘要）：

| 方法 | 成功率 | 平均轨迹生成时间 |
|------|--------|------------------|
| CQDC-Warp（本文） | 79.8% | 基准 |
| CFree | 73.7% | 为本文的 27.0 倍 |
| IMPACT | 65.2% | 为本文的 50.2 倍 |

- **吞吐量：** 单张 RTX 4090、2,048 个并行世界，前向 2.06×10⁵、反向 2.25×10⁵ world-steps/s。
- **扩展实验：** LEAP 与 Shadow 手操作、利用环境接触、双臂操作、全身控制，以及在 Sharpa 手上的真实轨迹回放（摘要只列出，未给数字）。

## 与其他工作对比

| 路线 | 接触决策方式 | 与 CQDC-Warp 的差异 |
|------|--------------|---------------------|
| CFree（论文基线） | 接触引导的规划 | 同基准下成功率低 6.1 个百分点，轨迹生成慢 27 倍 |
| IMPACT（论文基线） | 接触规划 | 同基准下成功率低 14.6 个百分点，轨迹生成慢 50 倍 |
| 预设接触模式时间表的 [轨迹优化](../methods/trajectory-optimization.md) | 先定接触序列再优化运动 | CQDC-Warp 只用软代价鼓励意图接触，几何与摩擦响应交给仿真决定 |
| [MuJoCo Warp](./mujoco-warp.md) 等 GPU 全动力学仿真 | 动力学仿真本身不负责接触规划 | 同样依赖 GPU 批量并行；CQDC-Warp 采用准动态近似并以可微 MPC 为主要用途 |

前两行来自摘要中同一 Allegro 基准；后两行为路线层面的定性对比。

## 结论

**一句话总判：把准动态接触仿真做成可微的批量 GPU 计算，可以让接触引导的 MPC 在同一基准上优于两种对照方法（据摘要）。**

1. **接触意图可以软约束** — 摘要不预设接触模式时间表。
2. **吞吐量是 MPC 的实际瓶颈之一** — 方法以 GPU 批量计算为出发点。
3. **对比结论限于单一基准** — 17,408 次试验集中在 Allegro 手内旋转。

## 局限与风险

- 准动态近似对高速动力学的适用范围，摘要未讨论。
- 结论局限于手内旋转任务，对其他接触任务的泛化未知。

## 关联页面

- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md) — 批量可微准动态仿真服务 MPC 候选求解，意图接触软代价与实际摩擦响应需分别理解。

- [可微仿真](../concepts/differentiable-simulation.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)

## 参考来源

- [论文归档](../../sources/papers/cqdc-warp_arxiv_2610_21349.md)
- [公众号综述摘录（33 篇 Manipulation）](../../sources/raw/wechat_senlanke_manipulation_33_papers_2026-10-12_16.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.21349)：已通读方法部分（实验与附录以略读为准）：§III 预备知识、§IV CQDC-Warp、§V MPC、§VI 实验设定

## 推荐继续阅读

- [arXiv:2610.21349](https://arxiv.org/abs/2610.21349)
