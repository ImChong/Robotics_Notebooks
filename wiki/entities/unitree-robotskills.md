---
type: entity
project_id: unitree-robotskills
code: https://github.com/unitreerobotics/unitree_robotskills
tags: [unitree, agentic, robot-skills, manipulation, navigation]
status: complete
updated: 2026-12-17
summary: "宇树公开的机器人技能库，用 SKILL.md、任务脚本与观测核验把高层智能体接到既有控制器；12 月 15 日的固定快照列 13 个技能、10 类任务。"
original:
  - ../../sources/repos/unitree-robotskills.md
sources:
  - ../../sources/repos/unitree-robotskills.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/agent-skill-packaging.md
  - ./unitree.md
---

# Unitree RobotSkills：宇树机器人技能库 | Unitree RobotSkills: An Open Robot Skill Library

## 一句话定义

让上层智能体按技能说明书调用任务工具，使用机器人反馈逐步核验；感知、逆运动学和低层控制仍由各自模块负责。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IK | Inverse Kinematics | 从末端目标求关节姿态 |
| RGB | Red, Green, Blue | 分拣示例用腕部彩色图像读笔帽和检查格位 |
| SDK | Software Development Kit | 将用户的控制程序接到实际机体的开发接口 |

## 为什么重要

判断该把笔放进哪个格位，和让机械臂安全到达该格位，不是同一件事。RobotSkills 把前者交给读图、选步骤的智能体，把后者交给可检查的脚本和机器人控制程序。新增场景可以编写技能，不必为该流程额外训练模型，但工具、控制接入和现场标定仍需要工程工作。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 宇树科技（Unitree Robotics） |
| 初次核对快照（下方分拣源码使用） | [ee11abbb](https://github.com/unitreerobotics/unitree_robotskills/tree/ee11abbb6970f969efb1207e960459f137c91d41) |
| 平台 | R1-D、R1-7a、G1-D；以各技能的机型表为准 |
| 更新快照与范围 | [f0f3f2e](https://github.com/unitreerobotics/unitree_robotskills/tree/f0f3f2eaa9eca4c6fd1eb5389512f521babda6fe)：13 个技能、10 类任务；分机型的画图、象棋和叠衣分别计目录，又各归为同一类 |
| 开源状态 | 技能说明与任务代码已公开；仓库 Apache-2.0，第三方组件各自授权 |

## 流程总览

```mermaid
flowchart LR
  Goal["任务与现场观测"] --> Agent["智能体读取技能规程并选步骤"]
  Agent --> Tool["调用带边界检查的任务工具"]
  Tool --> Robot["现场控制器执行"]
  Robot --> Obs["刷新图像与状态，保存运行记录"]
  Obs --> Check{"观测确认动作结果"}
  Check -->|继续| Agent
  Check -->|完成或异常| Report["记录结果或报告异常"]
```

## 源码运行时序图

以官方 [R1-7a 分拣入口](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/src/sorting/sort.py) 的 `look` 与后续核验为例。它不是所有技能共享的执行引擎。

```mermaid
sequenceDiagram
  autonumber
  participant Agent as 上层智能体
  participant CLI as sorting.sort
  participant RT as robot.rt 与 grab
  participant Ctrl as 接入的现场控制器
  participant Run as RUN 证据目录
  Agent->>CLI: 独立调用 look
  CLI->>Run: 读取 box.json 并打开 events.jsonl
  CLI->>RT: 检查控制状态及到观测位姿的路径
  RT->>Ctrl: 读取状态并在检查通过后下发运动
  RT-->>CLI: snap 返回腕部图像与实测关节角
  CLI->>CLI: pens.find_pens 从图像定位散落的笔
  CLI->>Run: 写入 ov.jpg 与 ov_pens.json
  Run-->>Agent: 查看观测后决定后续步骤
  Agent->>CLI: 插放结束后独立调用 verify
  CLI->>Run: 保存俯视裁图 verify.jpg
  Run-->>Agent: 核对格位与笔帽高度，不只看退出码
```

## 工程实践

- 分拣示例的控制端需要自行提供，仓内是参考 HTTP 客户端；逆运动学使用 R1-7a 模型，腕部相机、手眼关系及桌面需要重新核查。源码检查与急停是两道不同的边界。
- 依次区分脚本执行成功、物体处于目标位置和任务完成。分拣以俯视图片复核格位及是否齐平，未确认的笔不计入完成。运行日志便于分辨识别、抓取、插放还是验收失败。
- 新增 G1-D／R1-D 共用导航的中英文智能体规程；它补的是技能发现和「观察、执行、复核」说明，不代表同时新增底层导航算法。R1-D 还列出卧室整理、烤面包和叠衣；README 明确，合并后的卧室流程仍待真机端到端验证。
- 仓库 README 说明技能会继续增加。保留提交号而非只记录首页数字，以免后续增加技能导致版本口径混淆。

## 局限与风险

官方展示的是具体机型与场景的真机演示；视频加速且剪减等待，没有据此推出跨机型成功率、实时性或通用性。R1-D 五子棋出现在视频区，但更新后技能表仍只把五子棋列为 G1-D。停止脚本不等于已下发轨迹取消。本次仅静态核对，未运行模型或真机。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [智能体技能封装](../methods/agent-skill-packaging.md)
- [宇树科技](./unitree.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方技能库、使用规范与分拣源码核对](../../sources/repos/unitree-robotskills.md)

## 推荐继续阅读

- [宇树技能编写规范](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/docs/skill-conventions.md)：对照技能说明、动作工具、配置与日志的职责。
