---
type: entity
tags: [humanoid, hardware, brain, computer, embedded, nvidia]
status: complete
updated: 2026-12-12
related:
  - ./humanoid-robot.md
  - ../queries/real-time-control-middleware-guide.md
  - ../../roadmap/motion-control.md
  - ../comparisons/robot-policy-deployment-dev-board-selection.md
sources:
  - ../../sources/sites/next200-health-20261212-019-host-compute.md
  - ../../sources/papers/humanoid_hardware.md
summary: "主流开源人形机器人“大脑”（主控电脑）选型：对比了 NVIDIA Jetson Orin、x86 主机/工控机及国产边缘算力平台的性能边界与适用场景。"
original: ../../sources/sites/next200-health-20261212-019-host-compute.md
---

# 开源人形机器人“大脑” (主控电脑) 选型

主控选型需区分底层闭环的周期确定性与感知、推理吞吐；回路频率随机器人、驱动器、推理模型和验收指标变化。

## 一句话定义

**开源人形机器人“大脑” (主控电脑) 选型**：主流开源人形机器人“大脑”（主控电脑）选型：对比了 NVIDIA Jetson Orin、x86 主机/工控机及国产边缘算力平台的性能边界与适用场景。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CPU | Central Processing Unit | 中央处理器 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| EtherCAT | Ethernet for Control Automation Technology | 高实时性工业以太网总线 |

## 主流选型对比

| 类别 | 代表方案 | 优势 | 劣势 | 推荐场景 |
|------|---------|------|------|---------|
| **x86 主机/工控机** | ASUS NUC 14 Pro 等 | 可作为 CPU 优化求解候选 | 整机功耗、散热、网口按具体 SKU 核实 | 纯运控、复杂动力学求解 |
| **NVIDIA Jetson** | Jetson Orin AGX / Nano | Jetson 软件生态支持 NVIDIA 推理栈 | 实时内核适配相对繁琐 (L4T) | 视觉感知、端到端学习部署 |
| **国产边缘算力平台** | 瑞芯微 RK3588 | SoC 含专用推理单元 | 需核实转换工具链、算子与量化兼容性 | 已验证模型兼容性的边缘推理 |

## 1. 为什么尾延迟比主频更重要

CPU 选型用实际 WBC/MPC 求解与 I/O 混合负载测控制周期 P99、最大值和超期数；看求解器、约束变化、实时内核和网卡驱动，而不是仅凭主频或默认推荐某一 CPU。ASUS NUC 14 Pro 部分整机规格只有一个 RJ45，双网隔离须核实整机形态，不能用 SoC 理论接口数代替。

## 2. 混合计算架构 (Hybrid Architecture)

下面是一个可选的计算分工示例，不是唯一成熟架构：

- **大脑 (Vision/Language)**：跑在 NVIDIA Orin AGX 上，负责处理深度相机数据和 VLA 策略推理。
- **小脑 (Control/WBC)**：跑在高性能 X86 IPC 上，通过 [LCM/共享内存](../comparisons/ros2-vs-lcm.md) 接收大脑下发的 Action Chunk。

```mermaid
flowchart LR
    Cam["感知相机与传感器"] -->|"千兆网口隔离"| Brain["大脑: NVIDIA Jetson Orin (TensorRT 推理)"]
    Brain -->|"LCM / 共享内存 Action Chunk"| Cerebellum["小脑: 高性能 X86 IPC + PREEMPT_RT (WBC / MPC)"]
    Cerebellum -->|"独立 EtherCAT 主站网口"| Act["关节电机与执行器"]
    Edge["边缘推理备选 (RK3588)"] -.->|"另行验证模型与控制接口"| Brain
```

## 3. 选型 Checklist

- [ ] **物理接口**：所选拓扑需要几个独立网口；核对载板与驱动实际支持。
- [ ] **供电电压**：核对具体整机输入范围和负载瞬态，不把单一电压范围当成通用指标。
- [ ] **实时补丁兼容性**：该主板是否能稳定运行带有 `PREEMPT_RT` 的 Linux 内核。
- [ ] **散热设计**：人形机器人机身封闭，主控是否带有强制主动散热方案。

## 为什么重要

- 为开源人形机器人“大脑” (主控电脑) 选型研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

主流开源人形机器人“大脑”（主控电脑）选型：对比了 NVIDIA Jetson Orin、x86 主机/工控机及国产边缘算力平台的性能边界与适用场景。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面
- [人形机器人 (Humanoid Robot)](./humanoid-robot.md)
- [实时运控中间件配置指南](../queries/real-time-control-middleware-guide.md)
- [运动控制主路线](../../roadmap/motion-control.md)
- [机器人运控开发板选型（按策略网络模型）](../comparisons/robot-policy-deployment-dev-board-selection.md) — 按模型类型给出具体型号、官方指标与机载实测
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：对照机器人控制系统架构，明确高实时底层 WBC/MPC 运控小脑与低频 VLA 感知大脑的计算分工与接口边界。
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：关联人形机器人移动任务，理解双足平衡与高频控制环对主控单核性能、总线延迟及双脑通信的具体约束。

## 参考来源

- [一手资料核对归档](../../sources/sites/next200-health-20261212-019-host-compute.md)
- [humanoid_hardware.md](../../sources/papers/humanoid_hardware.md)
- 板卡、芯片、整机和实时控制文档的核对范围见上方原文归档。

## 推荐继续阅读

- [humanoid-robot](./humanoid-robot.md)
- [real-time-control-middleware-guide](../queries/real-time-control-middleware-guide.md)
