---
type: entity
tags:
  - paper
  - quadruped
  - locomotion
status: complete
original: ../../sources/papers/locopilot-bilateral-teleop-loco-manipulation_arxiv_2610_27998.md
updated: 2026-12-12
arxiv: "2610.27998"
project_id: locopilot-bilateral-teleop-loco-manipulation
code: https://github.com/iit-DLSLab/LocoPilot
related:
  - ../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md
  - ../tasks/locomotion.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
sources:
  - ../../sources/papers/locopilot-bilateral-teleop-loco-manipulation_arxiv_2610_27998.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "LocoPilot：面向移动操作策略学习的单人双向遥操作（arXiv:2610.27998）：用主机械臂与两个手柄实现全系统同步控制，以无力传感器方式估计并反馈接触力；数据采集和策略部署共享同一个 11 维动作接口，避免额外动作重定向。"
---

# LocoPilot：面向移动操作策略学习的单人双向遥操作 / LocoPilot: Single-Operator Bilateral Teleoperation for Loco-Manipulation Policy Learning

**LocoPilot**（*LocoPilot: Single-Operator Bilateral Teleoperation for Loco-Manipulation Policy Learning*，[arXiv:2610.27998](https://arxiv.org/abs/2610.27998)）收录于 senlanke「具身运控lab」10-19–10-23 前沿论文动态（人形/四足）。本页以 [arXiv v2 全文](https://arxiv.org/pdf/2610.27998v2) 为准；周报仅为发现线索。

## 一句话定义

**LocoPilot：面向移动操作策略学习的单人双向遥操作——用主机械臂与两个手柄实现全系统同步控制，以无力传感器方式估计并反馈接触力；数据采集和策略部署共享同一个 11 维动作接口，避免额外动作重定向。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：单人难以同时控制四足底盘、身体姿态、机械臂和夹爪，而无实机示范又缺少平台特有观测和动作。

## 流程总览

```mermaid
flowchart TD
  OP["操作者：右手握 Leader 臂手柄 + 两个 JoyCon"] --> LDR["Leader：Piper L 臂<br/>重力补偿 + 轻阻尼 + 反射力 αΛr"]
  OP -->|"JoyCon 摇杆/按键"| CMD["手柄指令：底座速度 vx, vy、偏航率 ωz、机身俯仰 θ、夹爪开度 g<br/>（另有回合标记）"]
  LDR -->|"关节位置通道：Follower 做 PD + 重力补偿跟踪"| FOL["Follower：Go2 四足 + Piper L 臂<br/>夹爪相机 D435 + 头部相机 D405"]
  FOL -->|"动量残差观测器 + 5 Hz 低通估计外力矩 r"| PASS["被动层：能量罐 H 调制 α"]
  PASS --> LDR
  CMD --> ACT["统一 11 维 loco-manipulation 动作 a"]
  LDR --> ACT
  ACT --> LOCO["RL 运动策略（BinWalker 改）→ 12 个腿关节目标"]
  ACT --> ARM["机械臂关节参考 → 低层关节控制器"]
  ACT --> GRP["夹爪接口"]
  FOL --> REC["记录模块：双相机 RGB-D + 本体状态 + 动作 + 语言指令<br/>导出 LeRobot 格式"]
  ACT --> REC
  REC -.->|"训练 VLA"| POL["部署：策略推理节点替换 Leader/遥操作/记录模块<br/>输出同一 11 维动作"]
  POL -.-> ACT
```

图依据：论文 §II-A / §II-B / §III-A / §III-B 与 Fig. 2–3。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.27998](https://arxiv.org/abs/2610.27998) · [PDF](https://arxiv.org/pdf/2610.27998) |
| **作者（arXiv）** | Antonio Langella, Giovanni Minelli, Giovanni B. Dessy, Lorenzo Amatucci, Giulio Turrisi, Victor Barasuol, Claudio Semini |
| **机构（论文首页）** | 意大利技术研究院动态腿式系统实验室 |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页/评论给出 GitHub 链接（https://github.com/iit-DLSLab/LocoPilot；当前 ROS 2 组件已静态核对，未运行硬件） |
| **周报所述创新点** | 用主机械臂与两个手柄实现全系统同步控制，以无力传感器方式估计并反馈接触力；数据采集和策略部署共享同一个 11 维动作接口，避免额外动作重定向。 |

## 源码运行时序图

[官方 ROS 2 工程固定提交 `93c48fc`](https://github.com/iit-DLSLab/LocoPilot/tree/93c48fc3ff12de4ee5b96b7d64644454ea7b0d48)。静态追踪已公开的主从节点和离线导出，不把它等同论文无源性能量层或完整 MolmoAct2 训练。

```mermaid
sequenceDiagram
    participant A as 主臂与从臂控制器
    participant N as p2p_teleoperation
    participant B as ROS bag
    participant E as export_lerobot.py
    A->>N: 两臂描述、关节状态、可选外力矩消息
    N->>A: 校验同构关节、归位至共享起始配置
    loop 节点耦合周期
        alt 两臂状态新鲜
            N->>A: 各自接收对侧位置和速度参考；按配置反射外力矩
        else 状态过期
            N->>A: 保位与零力矩指令
        end
    end
    N-->>B: 记录从臂关节参考，连同底盘与抓手话题
    B->>E: 离线按操纵杆事件划分片段
    E-->>E: 接收时钟采样、输出 11 维动作
```

## 工程实践

采集与部署共享动作顺序：底盘平面速度三项、俯仰一项、机械臂六关节、抓手一项。官方导出器在 bag 接收时钟上按默认 10 Hz 持有最近消息，部署推理的 5 Hz 是另一口径；应先核对时间与各字段尺度再连接训练。

## 实验与评测

原文 v2 第 IV 节共采集 289 段真机示范，其中抓取 259 段、推动 30 段；258 段用于微调、31 段做验证。5.5B MolmoAct2 以 5 Hz 输出 10 步动作块。Fig. 5 为成功回放，部署结果是定性的，不支持量化成功率或对照效率结论。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页/评论给出 GitHub 链接（https://github.com/iit-DLSLab/LocoPilot；当前 ROS 2 组件已静态核对，未运行硬件） |

## 结论

**LocoPilot：面向移动操作策略学习的单人双向遥操作。**

1. 动作契约可复用；复现论文控制和真机结果前仍须逐模块确认子模块、训练资源和硬件配置。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

移动底座惯性作用及静摩擦可混入传感器自由的接触残差；手臂状态与相机可见性也限制所学动作。只测试一套硬件配置和两个任务族。当前公开 ROS 2 节点的静态路径不能替代论文的无源性验证或真机安全评估。

## 关联页面

- [senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)
- [locomotion](../tasks/locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [locopilot-bilateral-teleop-loco-manipulation_arxiv_2610_27998.md](../../sources/papers/locopilot-bilateral-teleop-loco-manipulation_arxiv_2610_27998.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
- [arXiv:2610.27998](https://arxiv.org/abs/2610.27998)
- [arXiv PDF](https://arxiv.org/pdf/2610.27998)：已通读方法部分（实验与附录以略读为准）：§II 系统概览、§III 遥操作与数据采集框架（双边遥操作、统一动作接口）、§IV 实验

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.27998)
