---
type: entity
project_id: humanoid-use-agent
project: https://qiuqiucave.github.io/Humanoid-Use-Agent/
code: https://github.com/QiuQiuCave/Humanoid-Use-Agent
repository_owner: QiuQiuCave
tags: [humanoid, hku, robot-use-agent, loco-manipulation, whole-body-control]
status: complete
updated: 2026-12-30
original: ../../sources/repos/humanoid-use-agent.md
sources:
  - ../../sources/repos/humanoid-use-agent.md
  - ../../sources/sites/anchor-1-community-projects.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-anchor-1.md
  - ./paper-supersonic.md
summary: "多模态模型直接输出移动、末端或五点全身目标，Harness 先验校验后调用冻结控制器，独立仿真物理回放验证任务结果。"
---

# Humanoid-Use Agent (HUA)：通用人形机器人使用智能体

## 一句话定义

HUA 把通用视觉语言模型接到人形本体的数值控制接口，无需针对所演示任务再训练动作模型即可尝试在仿真中移动操作；HUA-5P 可用 Anchor 1 或 SONIC 执行五点参考。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HUA | Humanoid-Use Agent | 人形机器人使用智能体 |
| VLM | Vision-Language Model | 读取相机与本体状态，输出结构化动作 |
| IK | Inverse Kinematics | HUA-Motion / SONIC 路径的运动学适配 |
| PD | Proportional-Derivative | 内层关节跟踪 |
| JSONL | JSON Lines | Anchor 1 离线 CPU 子进程的消息传输 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港大学（HKU） |
| 版本 | v0.4.0，固定提交 8116eba |
| 场景 | MuJoCo 仿真，G1 厨房为公开可复跑入口；项目页另展示 R2 与其它场景 |

把“决定抓哪里”与“稳定走过去抓到”分开，便于更换 tracker、核验同一高层命令是否真的完成任务。不同控制后端即使都能接受同一命令，也不一定有同一物理结果。

## 核心机制与流程

- HUA-Motion：模型对步行、转向、身体模式、腕位与夹爪分别发动作，底层组合 locomotion 策略与手臂 IK。
- HUA-5P：一次 JSON 指令指定骨盆、左腕、右腕、左踝、右踝各六维（m、XYZ 欧拉角度），再指定 duration、support、grip 和 state_version。坐标原点为上一参考骨盆投影至地面，x前 y左 z上。高层只看三路 RGB、标定、测得/指令 link pose、夹爪宽度与最多5条近期动作；仿真给理想机器人定位，物体真值和接触力不提供给模型。
- `Decisions.submit` 校验版本、字段、参考路径；拒绝不推进物理时间或观测版本。接受后按50 Hz生成目标；窗口含5个时间样本，每个样本5个链接。Anchor 离线 CPU 子进程返回29关节目标及64维 token，MuJoCo 以1 kHz PD（每策略步20物理步）执行，动作到位和稳定后更新夹爪。本体仿真额外有4个夹爪关节，不能把29维 tracker 输出解释为全部执行器。
- `verify_five_point` 核对动作回执、版本、图像与物理流哈希，独立重放力矩和检查持续夹持、搬运、释放、支撑及撤手。模型自报 finish 本身不是严格成功。

```mermaid
flowchart TD
    O["RGB 标定 本体状态 历史"] --> V["System 2 多模态模型"]
    V --> A["JSON 五点目标与时序"]
    A --> G{"Harness 前置检查"}
    G -->|拒绝| V
    G -->|通过| P["50 Hz 五点插值"]
    P --> C["Anchor 1 或 SONIC"]
    C --> D["1 kHz 仿真 PD 与夹爪"]
    D --> O
    D --> L["物理日志"]
    L --> R["独立 replay 与任务验证"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as hua.g1 demo
    participant E as anchor.episode
    participant B as AnchorBody
    participant P as Decisions.plan
    participant T as DirectAnchor
    participant CPU as anchor_offline_policy
    participant M as StandingPlant
    CLI->>E: demo 或 simulate
    E->>B: request 与 apply
    B->>P: submit JSON 并校验版本和路径
    alt 拒绝
        P-->>B: rejected，不推进仿真
    else 接受
        P-->>B: poses
        B->>T: execute
        loop 每 20 ms 的参考时钟
            T->>CPU: JSONL 五帧参考与本体状态
            CPU-->>T: 29 关节目标
            T->>M: transition 20 个 1 ms 子步
        end
    end
    E->>E: 保存日志与任务 audit
```

## 工程实践

从 README 的离线 `demo --controller hua-5p` 开始，再对照 `verify`；Anchor 安装源码与权重在包外、固定 revision 与校验，SONIC 使用不同权重和 IK 适配。实时请求可接兼容多模态 provider，可能收费。离线回放默认使用保存的回复，**没有新模型调用**；而且模型思考期间仿真暂停，仿真秒数不等于真实墙钟任务时间。

本次 CPU 解析9个相关 Python 文件；原仓两项协议测试通过；13条归档五点动作和1条 finish 的纯参考插值/验证通过。未运行物理仿真、控制网络或真机。

## 实验结果与边界

| 作者报告 | 条件 |
|---|---|
| HUA-Motion 25 次决策、82,500 物理步；Anchor 1 HUA-5P 14 次决策（含 finish）、55,800 步 | 同一厨房 seed 1401，单例均 strict pass；提示、接口和模型回复不同，非表示单变量对照 |
| SONIC 使用同14条已录制决策 | Linux 参考运行抓取举起后搬运1.42 m掉落，上层架任务失败；协议兼容不保证成功 |
| FetchMan All 341/450（75.8%） | 151类物体、174个场景；All 单轮，Bowls 三轮均值94.7%；官方 BC+RL 基线 All 42%，并非同预算复跑。精选24段成功视频不是随机评测 |

## 局限与风险

HUA-5P 公开路径主要限 G1 厨房、单次五点目标与左平行夹爪；R2 与其它场景是作者项目页演示，HUA-Bench 待发布。没有据此确认真机部署或端到端实时性。JSON 几何预检并非形式化防摔/碰撞安全保证。项目软件 Apache-2.0，Unitree 描述 BSD-3-Clause，Anchor 权重及模型特定元数据 CC BY-NC 4.0，SONIC 权重另按上游条款。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [Anchor 1](./paper-anchor-1.md)
- [SuperSONIC](./paper-supersonic.md)：注意 HUA 的可换后端是 SONIC，不等同于整个 SuperSONIC 系统。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [HUA 官方项目、源码与测试归档](../../sources/repos/humanoid-use-agent.md)
- [Anchor 1 社区项目清单](../../sources/sites/anchor-1-community-projects.md)

## 推荐继续阅读

- [HUA-5P 官方接口](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/8116eba872e18b7aa2ff940318a597fc42226f45/docs/anchor.md)
- [SONIC 后端对照](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/8116eba872e18b7aa2ff940318a597fc42226f45/docs/sonic.md)
