---
type: entity
project_id: groundedrua
arxiv: "2612.41331"
project: https://ingram78910.github.io/GroundedRUA/
code: https://github.com/Ingram78910/GroundedRUA
repository_owner: Ingram78910
dataset: https://huggingface.co/datasets/liyuanshuai/GroundedRUA-BEHAVIOR-300
tags: [paper, westlake, robot-use-agent, mobile-manipulation, inverse-kinematics]
status: complete
updated: 2026-12-28
summary: "GroundedRUA 用冻结 VLM 处理目标与恢复，局部 RGB-D 与双向 IK 预览/诊断动作，执行守卫保持已完成物理效果；BEHAVIOR-1K 300仿真回合70.7%。"
original: ../../sources/papers/groundedrua-arxiv-2612-41331.md
sources:
  - ../../sources/papers/groundedrua-arxiv-2612-41331.md
  - ../../sources/repos/groundedrua.md
  - ../../sources/sites/groundedrua.md
  - ../../sources/datasets/groundedrua-behavior-300.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/loco-manipulation.md
  - ./behavior-1k.md
  - ./paper-mobilerua.md
---

# GroundedRUA：长时程机器人使用的局部物理约束

## 一句话定义

冻结视觉语言模型决定下一步做什么，底层用当前局部几何、运动学和执行守卫说明做不做得到、做成了什么，避免每次局部失误破坏此前任务进度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| IK / FK | Inverse / Forward Kinematics | 逆/正运动学 |
| URDF | Unified Robot Description Format | 机器人结构描述 |
| RGB-D | Red Green Blue and Depth | 彩色与深度图 |
| SR | Success Rate | 整体任务成功率 |

## 核心信息

| 项目 | 条件 |
|---|---|
| 机构 | 西湖大学（Westlake University） |
| 平台 | 仿真 Galaxea R1 Pro；真机 R1 Lite、Unitree G1-D（轮式双臂） |
| 模型 | 仿真冻结 GPT-6.2-Sol Medium/Max；真机 GPT-6.3-Astra，非同一模型 |
| 公开 | 论文、项目页、300首轮仿真轨迹数据；代码仓仅 README，coming soon |

## 为什么重要

机械臂到位并不代表抓到了物体，机械臂未到位也可能已抓取或实现效应。长时程任务要保持多个目标谓词同时成立，而不是仅重试每个未到位动作。把高层推理与低层可行性、状态连续性分开，有助于减少无效重试。

## 核心原理与流程总览

```mermaid
flowchart TD
  A["冻结 VLM 与任务历史"] --> B{"需要局部几何预览?"}
  B -->|是| C["RGB-D不可变快照、固定躯干及耦合 IK"]
  C --> A
  B -->|否| D["保存动作前状态，发局部命令"]
  D --> E["未动臂/持握/底盘/撤退守卫"]
  E --> F["控制回执与新 RGB、关节"]
  F --> G["事后 IK 及疑似滑脱提示"]
  G --> A
```

- **动作前：** capture_scene 固化对齐 RGB-D 和相机标定；locate/measure 用深度、跨视角三角化或 SAM 3分割。固定躯干有界阻尼 IK 失败时，再联合躯干+机械臂求解，返回残差、边界及候选躯干角。零物理步不等于零计算时间。坐标以采样时的基座为准，底盘变化后旧坐标应重查；预览不含环境碰撞地图。
- **动作后：** 从动作前保存状态重新做 IK；目标不可达、关节/同伴停、自由空间可达但疑似接触分别提示不同恢复候选。夹爪一直命令闭合（开度≤0.03），实测由>0.05降至≤0.03时提示腕图复核，不自动判定抓取失败。
- **控制中：** 单臂运行保另一臂末端；底盘/躯干移动保持臂关节及夹爪命令，持续卡阻/超倾角制动，释放后只在条件允许时撤退。恢复方案始终由模型选择。

## 评测与结果

| 作者报告 | 设置 |
|---|---|
| 63.0% / Q .731 | 实例301、Medium，MobileRUA 42.0% / .549（同模型同推理努力） |
| 212/300 = 70.7%，Q .809 | Max，100任务×3实例，seed0；86/100任务至少一实例成功 |
| 234/300 =78.0%，Q .872 | Pass@2，失败后独立重试；91/100任务，不是单次成功率 |
| 15/20 vs6/20 | S20 同 Sol Max full vs RGB/status无连续性，9胜0负，McNemar p=.0039；token2.14B vs2.18B |
| 231/2128 / 359/591 | 单臂lift到位却未抬10.9%、未到位却抬起60.7% |
| 42.2% vs1.5% | 到位未抬/到位已抬后的8动作内重新抓取比例 |

## 与其他工作对比

MobileRUA 的对照采用同一模型和 Medium 推理设置。S20 在 20 个选定用例中比较完整系统与仅提供 RGB 和状态回执的设置，涉及多项连续性机制。评估整体表现时分别报告 Max 的单次成功率和允许独立重试的 Pass@2。

## 工程实践

控制接口细节：默认位置/姿态容差30mm/0.10rad，precision 5mm/0.05rad；FK启动一致要求≤5mm/0.02rad；底盘正常0.25m/s，持续卡阻守卫及8°或初始倾角+5°制动；默认撤退80mm（条件检查）。作者真机 R1 Lite 连续运行63分38秒、289工具调用，只完成六目标中的五项；插花成功来自另一次运行。G1-D 搬水壶为定性示例。不能把局部执行和模型推理频率混为一谈。

实际下载公开 episode parquet 并使用 pyarrow 复算：300行、212成功、Q=.8088048664，61,790物理动作、78,185预览；仅验证公开汇总内部一致，不代表重跑仿真。

### 源码运行时序图

**不适用：** 官方代码仓库仅 README，未发布可核实的训练/推理/部署入口。上方为论文算法1的概念流程，不代表真实代码调用链。数据卡和公开轨迹不等于控制源码。

## 局限与风险

- 9/100任务在允许第二次独立重试后仍无成功实例；软物体、遮挡与同时维持多个目标困难。
- 仅用传感器与 URDF 推断可达性和疑似受阻，不是完整碰撞证明或安全保证；物体保持/成功需独立复核。
- 离线审核用仿真器目标位姿，不是在线输入。指标和其他不同split的榜单不可直接公平比较；S20基于机制覆盖选取。
- 真机没有重复成功率，长时程推理延迟明显；不能替代高频动态、接触密集控制。公开数据不含重试及真实机器人记录。

## 结论

任务可靠性来自让局部物理执行帮助模型定位未完成效果、保护已完成效果，而非要求每条运动指令都完美抵达。

- 审核控制回执时同时测实际物体效果、恢复重试和先前状态保持。
- 将运动学预览/状态检查与任务级模型推理解耦；碰撞、硬件安全独立验收。
- 报告首轮成功、重试、独立任务覆盖、progress 和推理/物理预算；不得混合。
- 实际部署先核对 URDF、基座坐标、相机标定及守卫触发，人机安全另行测试。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [移动操作](../tasks/loco-manipulation.md)
- [BEHAVIOR-1K](behavior-1k.md)
- [MobileRUA](paper-mobilerua.md)（在线TSDF与先验 vs 当前局部无持久地图）

## 参考来源

- [原论文及完整核读](../../sources/papers/groundedrua-arxiv-2612-41331.md)
- [项目主页核对](../../sources/sites/groundedrua.md)、[官方代码入口](../../sources/repos/groundedrua.md)
- [300首轮仿真数据](../../sources/datasets/groundedrua-behavior-300.md)

## 推荐继续阅读

- [论文 v1](https://arxiv.org/abs/2612.41331v1)
- [MobileRUA](https://arxiv.org/abs/2612.14377)
