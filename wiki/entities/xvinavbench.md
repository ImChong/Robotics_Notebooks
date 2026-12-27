---
type: entity
project_id: xvinavbench
project: https://xvinavbench.xvirobotics.com/
code: https://github.com/xvirobotics/xvinavbench
dataset: https://huggingface.co/datasets/xvirobotics/xvinavbench_home10
tags: [benchmark, humanoid, navigation, real2sim, isaac-sim, gaussian-splatting, xvi-robotics]
status: complete
updated: 2026-12-26
original:
  - ../../sources/sites/xvinavbench.md
sources:
  - ../../sources/sites/xvinavbench.md
  - ../../sources/repos/xvinavbench.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-navigation-workflow.md
  - ../tasks/vision-language-navigation.md
  - ./lightnav-0-5.md
summary: "XVI Robotics的真实扫描场景到仿真人形语言导航基准。120场景1640官方任务、400 Home10开发任务不重叠但非场景holdout；G1+物理50Hz，RGB10Hz，策略按动作结束决策。统一高层primitive/path，评分需有效STOP；自定义非标准Apache许可。"
---

# XVINavBench：从真实扫描到人形机器人导航评测

[项目主页](https://xvinavbench.xvirobotics.com/) · [官方榜单](https://xvinavbench.xvirobotics.com/leaderboard/) · [文档](https://xvinavbench.xvirobotics.com/docs/) · [代码](https://github.com/xvirobotics/xvinavbench) · [Home10](https://huggingface.co/datasets/xvirobotics/xvinavbench_home10)

| 项目 | 信息 |
|---|---|
| 团队 | XVI Robotics |
| 版本 | SDK 0.1.1，Prime-1640 / Home10 |
| 平台 | Unitree G1+、Isaac Sim 5.1、Isaac Lab 2.3.2、3DGS |
| 许可 | LicenseRef-Apache-2.0-No-Claude-1.0，代码和Home10均非标准Apache-2.0；外部资产另有许可 |
| 原文 | 官方项目、开发文档、代码及数据卡；未见独立论文 |

## 一句话定义

将真实扫描空间的视觉渲染与人形机器人物理执行结合，给导航策略提供统一的RGB观测、运动动作接口和可重复的多阶段区域评分。

## 英文缩写速查

| 缩写 | 英文全称 | 中文 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 三维高斯泼溅 |
| SR | Success Rate | 完成任务比例 |
| OCC | Occupancy | 占据图 |
| SDK | Software Development Kit | 开发工具包 |

## 为什么重要

VLN导航模型能预测路径并不代表机器人在物理环境能稳定执行。扫描场景可提供现实外观及碰撞约束，统一底层步态后更适合比较上层语义定位、路线、记忆和终止行为，但仍不是现实真机部署成功率。

## 核心原理

120个扫描场景包括78家居、12公园、7餐饮、6办公、6商场以及其他类型，共11种。1640任务按7类：单物体360、多物体320、指令跟随280、回溯160、需求驱动160、全区域160、精确导航200。参考路线中位18m（2.8–349m）。Home10 400任务在10家居场景，发布元数据 official_overlap=0 但 scene_holdout=false，且无precision类别，故不是未见场景泛化测试。

G1+ 50Hz物理控制、10Hz仿真时间RGB（不是策略10Hz）。策略每次动作结束得到决策帧；RGB 640×480 JPEG鱼眼、头俯仰−36°至+25°、29关节 position_rad及names，另有step_id、timestamp、observation_id、done；无公开真值位置/深度输入。内部局部路径跟踪、全身控制由基准执行器处理，不输出关节动作。命令坐标为观测时 base yaw（x前、y左、yaw rad），向前/后、原地转向、头俯仰、路径、分组与STOP。每路径最多跟踪1m源路径段，朝向差>45°默认先转再观测，也可继续原路径；最多9项分组，多点路径需单独执行。

```mermaid
flowchart LR
    A["真实扫描与USD碰撞资产"] --> B["Isaac Sim G1+ 50Hz"]
    B --> C["RGB 10Hz，决策帧和状态"]
    C --> D["外部导航 Policy"]
    D --> E["primitive 或 path"]
    E --> B
    B --> F["真实仿真位姿及区域轨迹"]
    F --> G["有序或全区域访问 + 有效STOP"]
    G --> H["SR 和部分进度分"]
```

## 评分与评测结果

按文档，SR=solved/completed，Overall Score=100×获得units/3115；多目标等有序阶段提前访问不计分，All-Region按物理对象任意顺序，最后一分必须完成所有访问且有效STOP。室内按保存1m cells，无额外距离容差；参考路线不是额外评分点。失败但曾访问最后目标仍只能得最多总units−1。官方文档0.3m stall范围10决策起、每新覆盖30° yaw增加1、上限22；仅头动作10；组动作计1决策；应急250000控制步及每次推理300s timeout，超时该attempt作not_run后重试。公开server还包含不同发布版的预算配置，不能把旧默认3万/9万步当作当前Prime固定预算。

2026-12-26访问榜单的公开JSON；同 active manifest（db86dd09…）且 ranking_eligible=true：

| 模型标签简写 | Solved/1640 | Overall SR | Score / 100 |
|---|---:|---:|---:|
| Doubao Seed 2.1 Pro mixed | 359 | 21.89% | 32.91 |
| DeepSeek V4.1 Flash high | 258 | 15.73% | 27.74 |
| SimpleVLN Qwen3.5-9B RL | 256 | 15.61% | 23.08 |
| Kimi K3.1 Pro mixed | 236 | 14.39% | 23.69 |
| LightNav-0.5 | 154 | 9.39% | 14.25 |
| GLM-5.4 high | 122 | 7.44% | 17.91 |
| NaVid 7B Grid-2 | 38 | 2.32% | 5.87 |

11条发布run中8条rank eligible（LightNav-0为另一manifest），另2条reference。Qwen4-Max 281/1640等标记不具排名资格，不与上表混排。榜单分母和score均官方报告，不代表现实机器人成功率或多seed统计；模型标签表明混合图像细节、不同帧采样和推理设置，不能把差异全部归于模型。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant P as BasePolicy
    participant C as Client or Local Driver
    participant R as Runtime
    participant S as G1+ Simulator
    participant E as Evaluator
    C->>P: reset task and first decision frame
    loop until STOP or termination
        P->>C: act observation
        C->>R: primitive/path with source observation ID
        R->>S: bounded motion and tracking
        S-->>R: pose and RGB frames
        R-->>C: next decision observation
        C-->>P: new frame and proprioception
    end
    R->>E: measured pose trace and STOP outcome
    E-->>C: region units and task success
```

## 工程实践

本地使用Home10和SDK、Isaac环境；官方托管需要申请凭证、单episode验证后授权跑满，默认8并行可调1–12。随机策略九决策14动作后STOP，只测接口，不是导航基线模型。两个wheel已静态校验实际Git blob hash及ZIP内部完整性；server包含地方执行器源码，public_command拒绝内部poses/planner以及continuous控制，旧内部protocol描述含poses并不等于公开权限；physical_handoff仅诊断不阻塞，有限状态和关节/跌倒保护仍在。没有启动仿真、注册/申请或提交远端任务。

## 局限

Home10 README列独立runtime资产tar，但release.json runtime_assets_bundled=false，资产分包状态须以实际文件和doctor核验；本次仅验证发布manifest和文件元数据，未下载2.50GiB资产或运行。场景外观和物理来自不同表示，不能作为实机传感器真实性或足端接触保证。代码与数据自定义Apache-2.0衍生许可，包含针对Anthropic及其利益下使用的限制，不是标准Apache；使用前应阅读原许可，外部资产许可独立。官网已有榜单，不是论文或独立复现。

## 结论

适合在固定低层运控下比较上层视觉语言导航，并利用有序访问、真实相机帧和STOP指标做诊断。开发集不能替代正式评测；应记录版本、动作时钟和每阶段进度，真机另测安全、在途恢复与延迟。

## 参考来源

- [官方主页、文档、榜单和数据元数据](../../sources/sites/xvinavbench.md)
- [SDK 实际源码与包](../../sources/repos/xvinavbench.md)

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- 将仿真导航成功率和停止判据放在执行评测层解读。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [机器人导航工程流程](../methods/robot-navigation-workflow.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [LightNav-0.5](./lightnav-0-5.md)
- [具身测评路线](../../roadmap/depth-embodied-eval.md)

## 推荐继续阅读

- [官方接口与评分](https://xvinavbench.xvirobotics.com/docs/)
- [Home10 Data Card](https://huggingface.co/datasets/xvirobotics/xvinavbench_home10)
