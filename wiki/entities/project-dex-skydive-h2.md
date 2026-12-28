---
type: entity
project_id: dex-skydive-h2
tags: [dexterous-manipulation, bimanual-manipulation, robot-use-agent, unitree, mujoco, isaac-lab, mit]
status: complete
updated: 2026-12-28
code: https://github.com/wxx7777/dex-skydive
repository_owner: wxx7777
original: ../../sources/repos/dex-skydive-h2.md
sources:
  - ../../sources/repos/dex-skydive-h2.md
related:
  - ./paper-dexskydive.md
  - ./openai-skydive.md
  - ../tasks/bimanual-manipulation.md
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-agent-harness.md
  - ../concepts/collision-distance-optimization.md
summary: "wxx7777 的 H2 双 Sharpa Wave 双臂灵巧操作仿真控制台，基于固定腕抓取、14DoF QP-IK 和共享动作接口，支持 MuJoCo 与 Isaac Lab。"
---

# DexSkydive H2：双臂双灵巧手仿真驾驶舱

## 一句话定义

在仿真中让高层 Agent 或人控制 H2 双臂对位，腕部固定后将22自由度手指抓取交给局部控制模块；不是同名 WUJI 转笔研究。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 自由度 |
| QP-IK | Quadratic Programming Inverse Kinematics | 二次规划逆运动学 |
| RGB-D | Red Green Blue and Depth | 彩色与深度图 |
| RUA | Robot-Use Agent | 机器人使用智能体 |
| SDF | Signed Distance Function | 有符号距离场 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | wxx7777（独立开发），MIT |
| 机器人 | H2 2×7 臂 + 2×22 Sharpa Wave 手，58 主动关节；不含完整腿部全身运控 |
| 后端 | MuJoCo3.5 默认8765；Isaac Lab2.3 RTX 默认8766 |
| 接口 | v2-unified，左右臂、双臂、位姿增量、手型、抓取/释放及状态/图像/trace |

## 为什么重要

可为具身智能体提供统一控制 API，而无需高层模型逐关节生成手指命令；使碰撞约束、抓取动作及任务评估可分别测试。两后端共享控制语义，不等于动力学或成功结果完全一致。

## 核心机制与流程总览

```mermaid
flowchart TD
  A["Agent 或人工控制"] --> B["v2-unified 命令"]
  B --> C["14DoF QP-IK 对位"]
  B --> D["固定腕抓取"]
  E["三个 RGB-D 相机"] --> F["局部反投影与目标重建"]
  F --> G["GPU GraspQP"]
  D --> G
  D --> H["CPU 逐指触觉柔顺回退"]
  G --> I["仿真接触与持握判据"]
  H --> I
  C --> J["MuJoCo 或 Isaac Lab"]
  I --> J
  J --> K["状态、图像与评测 trace"]
  K --> A
```

QP-IK 使用双臂 Jacobian 跟踪位姿，冻结臂不参与更新，限位/步长及球-胶囊几何近距离约束，事后检查退步。GPU 分支将腕附近点云过滤、聚类、补全网格，以固定腕优化22关节预抓/接触/保持；再验证接触及局部表面。CPU 分支仅依据模拟接触逐指闭合止动与预载，并非 GPU 力封闭优化。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as agent_client
  participant H as FastAPI
  participant S as SimSession 或 LabBridge
  participant E as 仿真环境
  participant K as Controller 或 Cerebellum
  C->>H: action 或 cmd
  H->>S: 命令入队
  S->>E: apply_command 或 execute_command
  E->>K: QP-IK 或 smart_grasp
  K->>E: 关节目标和仿真接触
  E-->>S: 状态和 RGB-D
  S-->>H: 发布快照及 trace
  H-->>C: 返回控制结果
```

MuJoCo worker 保证仿真及渲染同一线程，Isaac 由主 loop 处理 LabBridge 队列。服务器可选保留 grader 细节，公开 trace 剔除 evaluator 真值。超时取消排队，不保证已经开始的动作回滚。

## 工程实践

- 本地 CPU 路径仍需下载 H2、Sharpa 资产，`scripts/setup_local_mujoco.sh` 固定上游提交并编译 MJCF；`dex-skydive serve --task pick_place` 启动，CPU 自动回退柔顺触觉抓取。GPU 模式要求 RTX ≥16GB/驱动≥550/CUDA12.x、25GB 磁盘及 NVIDIA EULA，未验证8GB显卡。
- MuJoCo 0.002s 物理步 ×10，名义控制50Hz；默认相机15fps。Isaac 1/120s 物理步，每步调用防滑逻辑但空队列暂停，不等于50Hz壁钟，亦非所有 VLM 推理50Hz。3个 RGB-D 相机为6个图像流，不是6个相机。
- 作者报告 RTX4090 视觉抓取1.3–1.6s、0–0.5mm 穿模，Isaac 标准收纳2/2、MuJoCo pick_place 3/3（脚本化仿真）。本地实际运行原测试：52通过、4跳过（缺完整资产）、1告警；stub/测试替身验证不等于端到端真实机器人。

## 局限与风险

- 只有仿真，README 中文“实机演示”实际为 Isaac RTX 录屏；模拟接触不表示硬件触觉测量。
- 早期个人项目无独立论文/硬件评测，CPU 与 GPU 抓取算法不同；不得转移同名转笔论文的性能数字。
- 局部几何防撞、接触判据和 API 鉴权缺失不支持直接连接真机；默认 localhost，若远程暴露需另有鉴权和安全层。
- 两次独立 RGB/depth HTTP 请求可能跨快照，需验证 frame_seq 与采样时间，不能只以像素对齐替代时序同步。
- RTX4090 作者资源数字不能外推到低显存 GPU；第三方资产许可另核。

## 关联页面

- [同名 DexSkydive 转笔论文（不同成果）](paper-dexskydive.md)
- [OpenAI Skydive](openai-skydive.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [抓取位姿估计](../methods/grasp-pose-estimation.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [碰撞距离优化](../concepts/collision-distance-optimization.md)

## 参考来源

- [原始仓库、发布和源码核查](../../sources/repos/dex-skydive-h2.md)

## 推荐继续阅读

- [代码与运行指南](https://github.com/wxx7777/dex-skydive)
- [v0.1.0 发布与演示](https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0)
