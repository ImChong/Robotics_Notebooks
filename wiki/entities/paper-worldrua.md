---
type: entity
project_id: worldrua
arxiv: "2612.38306"
project: https://wuro-ai.github.io/WorldRUA/
code: https://github.com/WURO-AI/WorldRUA
repository_owner: WURO-AI
tags: [paper, robot-use-agent, world-model, manipulation, benchmark, sjtu, nus, nudt, shanghai-innovation-institute]
status: complete
updated: 2026-12-25
original:
  - ../../sources/papers/worldrua_arxiv_2612_38306.md
sources:
  - ../../sources/papers/worldrua_arxiv_2612_38306.md
  - ../../sources/sites/worldrua-project.md
  - ../../sources/repos/worldrua.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./ora-open-robot-use-agents.md
  - ./heron-worldrua.md
  - ./robotwin.md
  - ./libero-benchmark.md
summary: "WorldRUA 让通用语言代理使用几何模型预演操作程序，按不确定性选择主动观察并维护场景记忆，以减少真实环境试错。"
---

# WorldRUA：带内置世界模型的零样本机器人使用智能体 | Zero-Shot Robot-Use Agents with a Built-in World Model

## 一句话定义

把语言智能体的操作意图编成程序，先在符号与几何结合的场景模型中校核，再执行可行步骤，并用新观测修订模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| RGB-D | Red Green Blue and Depth | 彩色与深度图像 |
| ICP | Iterative Closest Point | 点云迭代配准 |
| IK | Inverse Kinematics | 逆运动学 |
| WAM | World Action Model | 世界动作模型 |

## 为什么重要

机器人不能像软件一样撤销已发生的接触。先在局部可更新模型内试错，才把通过检查的动作传给机器人，减少硬件动作开销；不是另训练一个通用运动策略。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Guangyang Wu 等，前三位共同一作 |
| 机构 | 上海交通大学、新加坡国立大学、国防科技大学、上海创智学院 |
| 论文 | arXiv v1（2026-12-23），18 页 |
| 输入 | 指令、RGB-D、相机标定、本体状态 |
| 输出 | 经校核的运动程序与末端目标、夹爪操作，规划器产生实际轨迹 |
| 开放情况 | 公开 Harness 及 RoboTwin/LIBERO 后端；真实 ARX X5 适配器未在公开平台注册表发现 |

## 核心机制

- 几何模型以实体点、位姿、机器人状态和误差界表示场景。粗头视图先建模，任务相关的狭窄间隙再靠腕相机补足；未知区域不是已测量的自由空间。
- 对非预期接触对象计算间隙 h 与裕度 ρ=k(σ_j+σ_r+σ_held)，k=2。论文把安全裕度不足但尚未碰撞视为不确定，反馈该实体需达到的观测精度。源码分别对机械臂与携带物校核，持物不确定度只用于负载。
- 预演后恢复快照；收到执行请求后只在允许范围内再次运行程序。look 之后的动作在预演中只是预测，实际看完需重新判断。接触只提供预期结果，夹爪闭合/打开都会增加不确定度，ICP 重新观测缩小误差界。
- 持久记忆保留实测关节范围、几何实体和自然语言笔记，新任务先以头部相机核查已有实体。不是训练权重更新。

## 流程总览

```mermaid
flowchart TD
  A["语言目标与 RGB-D、本体状态"] --> B["通用语言智能体编写程序"]
  A --> C["场景几何模型及实体误差界"]
  B --> D["运动与抓放几何查询"]
  C --> D
  D --> E["预演：间隙和不确定性检查"]
  E -->|可行| F["执行允许的步骤"]
  E -->|不确定| G["主动观察并刷新实体"]
  E -->|不可行| B
  F --> H["接触及真实结果更新"]
  H --> C
  G --> C
  C --> I["跨任务场景记忆"]
  I --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as Episode runner
  participant A as Agent CLI
  participant H as Daemon harness
  participant P as run_program
  participant J as judge_motion
  participant T as Platform backend
  R->>H: 启动任务与平台
  A->>H: look，融合观测
  A->>H: run program，可选择 commit
  H->>P: 提交程序
  P->>P: snapshot，Ctx twin
  P->>J: 核对规划轨迹间隙
  J-->>P: verdict 与 query
  P->>P: restore snapshot
  alt 只预演或未获可执行判定
    P-->>A: 返回预演 trace
  else commit 且允许执行
    P->>P: Ctx real 重新执行
    P->>T: 执行经检查的运动和观察
    T-->>P: 实际观测与执行反馈
    P->>J: look 之后重新核对
    P-->>A: 实际 trace 或停止原因
  end
```

依据固定提交的 runtime/program.py、motion/judge.py 与 ARCHITECTURE 文档；不是独立验证的真机运行日志。

## 仿真与实机评测的基线对比

| 对照 | 条件 | 成功率 / 耗时 |
|---|---|---|
| RoboTwin 2.0 | 同 Opus 5.5，ORA → WorldRUA | 85.0% → 90.6%；12.7 → 8.0 分钟 |
| RoboTwin 2.0 | 同 DeepSeek v4.1-Flash | 73.4% → 77.0%；16.7 → 9.5 分钟 |
| LIBERO-PRO | 同 Opus 5.5，position swap | 80.6% → 82.0% |
| LIBERO-PRO | 同 DeepSeek | 66.4% → 71.4%；2533 → 1061 环境步 |
| ARX X5 真机 | 各 3 任务×4 次 | WorldRUA 8/12；ORA 5/12；OpenRUA 3/12 |

- 两个仿真基准均为 500 episodes，超时计失败；RoboTwin clean/random 各250。项目 README 的同 Opus 5.5 OpenRUA 74.0%（RoboTwin）和63.6%（LIBERO-PRO）来自附录 D，并非正文 ORA 数字。
- 真机实验三任务每次四阶段，失败后可复位继续评估后续阶段，因此 43/48 阶段成功不是 43/48 完整任务成功。基线实机模型版本不同。
- Fig.7 连续20任务同工作区，后10项无记忆 8.3min、保留实测限位 6.5min、完整场景记忆 4.8min；另场景仍需验证。
- 附录 C：26,000 预演步骤中1.2% 不确定，4672 次观察中844 次由腕部移动获取。附录 E 去掉模型，DeepSeek 成功率71.4%→65.2%，控制步1061→2495；去主动感知则 SR69.4%，环境步915。
- 时钟排除仿真器额外开销；LIBERO-PRO 每环境步40ms是仿真控制推进，含等待与稳定，不是机器人电机周期。

## 结论

**WorldRUA 的价值是以几何校核和主动感知减少试错，不是通用物理预测或安全认证。**

1. 同基座 ORA 对照更适合衡量 Harness 本身收益，不能混用不同基座的对照。
2. 不确定区的观察应只围绕当前决策所需几何精度，不必全场重建。
3. 接触后预测位姿不代表实际达成，后续依赖步骤需再观察。
4. 持久记忆收益来自同一工作区复用，不自动代表跨工作区泛化。
5. 真机完整成功要和阶段复位指标分开记录；延迟需按实际下发链路另测。

## 工程实践

- 源码默认参数不是论文配置：policy.py 默认 k=1.0、手臂误差 1.5mm、PEN=1.5mm、距离百分位10、query_sigma=combined；论文 k=2、手臂误差0.1mm。SETTINGS.md 提供比较选项，启动后 result.json 记录实际参数，不能把公开默认值当成论文原样复现。
- [官方源码](https://github.com/WURO-AI/WorldRUA) 已包含可识别的 runner、CLI、几何模型、规划及预演执行路径；Python 3.10/3.11、PyTorch 2.9.1 CUDA 12.8、cuRobo **v0.7.8**、独立基准资产。模型使用需配置 Claude Code 或 Codex CLI，费用和许可另计。
- 用替身 agent 的 smoke 先核对返回结构与模拟器，而非直接控制机器人。预演/执行日志、实体误差、模型版本、拒绝原因与实测任务结果分别保存。
- 本项目可作为 [机器人智能体执行框架](../methods/robot-agent-harness.md) 的前置校验案例；任务成功应交给 [具身评测](../methods/embodied-agent-benchmarking.md) 的独立判据。

## 局限与风险

间隙裕度取决于传感器/配准误差经验设定；源码存在接触声明、支撑及引导接触例外和消融开关，不能以几何 verdict 代替真实安全监护。公开平台注册表为 RoboTwin 与 LIBERO，未见完整 ARX X5 真实部署适配器。原创 Apache-2.0 不覆盖必要 cuRobo v0.7.8 非商业许可及其派生 Panda 配置。未独立运行模型、仿真或硬件。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：将预演指标、仿真任务成功率和真机完整任务完成率逐层对齐。
- [ORA](./ora-open-robot-use-agents.md)：论文主要对照。
- [HERON-WorldRUA](./heron-worldrua.md)：Noetix 的 RoboDojo 名称，非同一项目。
- [RoboTwin](./robotwin.md) · [LIBERO](./libero-benchmark.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [论文附录 A–F](https://arxiv.org/html/2612.38306v1#A1)
- [固定源码架构](https://github.com/WURO-AI/WorldRUA/blob/d22db312b518f69ca1be5a09ffdde1f2ad89faa3/docs/ARCHITECTURE.md)

## 参考来源

- [论文全文归档](../../sources/papers/worldrua_arxiv_2612_38306.md)
- [官方项目页](../../sources/sites/worldrua-project.md)
- [源码归档](../../sources/repos/worldrua.md)
