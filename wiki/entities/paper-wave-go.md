---
type: entity
tags:
  - paper
  - wheeled-leg
  - navigation
  - world-model
status: complete
updated: 2026-09-20
arxiv: "2609.18193"
code: https://github.com/vigorlee/wave-go
related:
  - ../overview/constraint-control-11-papers-technology-map.md
  - ../methods/generative-world-models.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
original: ../../sources/papers/wave-go_arxiv_2609_18193.md
sources:
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
  - ../../sources/papers/wave-go_arxiv_2609_18193.md
  - ../../sources/repos/wave_go.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md
summary: "WAVE-Go（arXiv:2609.18193）：按累计失败风险选 4/8/16 步最长可执行前缀；RGB-D/LiDAR 持续重验证并可中断；模式切换需空间/稳定/任务证据。"
---

# WAVE-Go：轮足机器人的世界模型导航与自适应执行

**WAVE-Go**（*WAVE-Go: World-Model Navigation with Adaptive Execution for Wheel-Legged Robots*，[arXiv:2609.18193](https://arxiv.org/abs/2609.18193)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md)（2026-09-14–18）。

## 一句话定义

**按累计失败风险选 4/8/16 步最长可执行前缀；RGB-D/LiDAR 持续重验证并可中断；模式切换需空间/稳定/任务证据。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 世界模型 |
| LiDAR | Light Detection and Ranging | 激光雷达 |
| RGB-D | RGB-Depth | 彩色深度传感 |

## 为什么重要

- 轮足导航需在 walk/drive 间切换；世界模型前缀执行降低盲目长 horizon 风险。

## 流程总览

```mermaid
flowchart TD
    A["多模态上下文<br/>观测历史 / 目标图像 / 可选语言 / 机器人状态与能力"] --> B["语义推理器 Qwen-3-VL<br/>输出结构化任务状态 c_t"]
    A --> C["视觉编码 + 运动 token μ_t"]
    B --> D["上下文融合 (cross-attention)<br/>目标 / 推理状态 / 运动 token"]
    C --> D
    D --> E["联合 world-action 预测<br/>未来潜状态 + 动作 chunk + 模式 + 辅助线索"]
    E --> F["条件风险前缀选择<br/>候选长度 K = 4/8/16, 风险预算 δ"]
    F --> G["可中断执行<br/>逐命令检查 clearance / 观测新鲜度 / 任务变化 / 预测残差"]
    G -->|通过| H["Go2-W 混合命令: 驱动 + 姿态 + 离散模式事件"]
    G -->|违规: 取消剩余命令| I["停止, 重新感知并重新预测"]
    H -->|前缀用尽 / 姿态或模式事件| E
    I --> A
    J["证据门控的模式转换 G_mode<br/>新鲜度 / 稳定 / clearance / 目标证据 / 控制器有效"] -.-> G
```

图依据：论文 §IV-B–G（式 4–11）/ Fig. 1

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.18193](https://arxiv.org/abs/2609.18193) |
| **开源** | **已开源**（步骤 2.5，2026-09-20） |
| **方法摘要** | World-model navigation + adaptive prefix execution + mode-switch evidence checks. |

## 源码运行时序图

下图对应官方仓库 README 的 OfficeWorld 运行入口，是后续工程快照，不是论文表 I 的逐项复现实验。公开仓库提供源码覆盖包；运行还需要本地 MATRiX/RoamerX 环境、场景、权重及 ROS 工作区。

```mermaid
sequenceDiagram
    actor User as 操作者
    participant Snap as install_snapshot.py
    participant Start as start_office_global_auto.sh
    participant Nav as Smac A* 与导航进程
    participant Env as OfficeWorld 仿真
    User->>Snap: 安装源码覆盖包
    User->>Start: 选择 SmacAStar 并配置记录
    Start->>Nav: 启动导航及现场监控进程
    loop 连续导航
        Env-->>Nav: 仿真里程计与实时点云
        Nav->>Env: 更新路径并下发运动指令
    end
    Env-->>User: 终点及记录结果
```

## 实验与评测

- 表 I：作者给出的协议为每方法每条件 99 个回合，条件包括分布内、未见场景和动态障碍变化。WAVE-Go 的成功率为 74.1%、64.8%、63.3%，对比同协议的 NavWAM-style 69.4%、59.7%、55.6%；碰撞由 4.4 降到 2.9 次/100 m。成功要求在时限内到达目标并满足终止模式约束，不以模型自报完成为准。
- 表 II：相较允许中断且固定 4 步的对照，自适应方案成功率 70.1%→74.1%，重规划 48.6→23.7 次/100 m，但反应 p95 从 0.18 s 升至 0.21 s。相较同风险模型的禁用中断方案，开启中断后 p95 为 0.21 s，对照为 0.54 s。这个反应时间指有效观测到停止/替换命令发布，不是本体停稳。
- 图 3 的真机证据是接近、对正和降姿；不是充电成功率。表 III 的 Go2-W 单回合动作选择约 0.4062 Hz（121 轮/297.891 s，NVIDIA L20s），不是底层控制频率。图 4 的 1.38–2.26 s 停稳来自另设的 LUNA 仿真试验。

## 局限与工程实践

风险阈值依赖对当前分布的校准，不构成硬安全保证。模式切换仍需空间余量、稳定与任务证据；不能把“切换建议被拦截”与“下发后切换失败”合并为一类。独立急停在论文禁用普通中断的消融中仍存在。仓库后续 OfficeWorld 记录明确使用仿真里程计，不能据此证明 LIO 精度或成功识别房间号。本次仅核对论文和运行入口，未运行仿真或真机。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **已开源** — 部署前以项目页/arXiv 为准 |

## 结论

**WAVE-Go 用自适应前缀执行把世界模型导航落到轮足异构运动切换。**

1. 开源：**已开源**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [locomotion](../tasks/locomotion.md)
- [sim2real](../concepts/sim2real.md)

## 参考来源

- [WAVE-Go: World-Model Navigation with Adaptive Execution for Wheel-Legged Robots（v1 全文）](https://arxiv.org/pdf/2609.18193v1)

- [wave-go_arxiv_2609_18193.md](../../sources/papers/wave-go_arxiv_2609_18193.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md)
- [arXiv:2609.18193](https://arxiv.org/abs/2609.18193)


## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.18193)
