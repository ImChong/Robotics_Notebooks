---
type: entity
project_id: agencode
arxiv: "2612.20951"
project: https://agencodeweb.github.io/
code: https://github.com/Panda-Shawn/AGenCode
tags: [paper, agentic-robotics, dexterous-manipulation, humanoid, nus, roboscience]
status: complete
updated: 2026-12-24
summary: "编程智能体在训练仿真中反复修订非神经闭环策略，冻结代码和参数后，在隔离的留出实例上评估。"
original: ../../sources/papers/agencode-arxiv-2612-20951.md
sources:
  - ../../sources/papers/agencode-arxiv-2612-20951.md
  - ../../sources/repos/agencode.md
  - ../../sources/sites/agencode.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ./paper-supermimic.md
  - ./paper-pyrua-dex.md
---

# AGenCode：由智能体合成低层闭环策略 | AGenCode: Agents Synthesize Generalizable Low-Level Code Policies for Dexterous Manipulation and Humanoid Control

## 一句话定义

语言模型在开发阶段写控制程序、看仿真结果、再修代码；评估时冻结程序，程序直接读观测并给出动作，不在控制环里询问语言模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLM | Vision-Language Model | 开发阶段的编程智能体 |
| PPO | Proximal Policy Optimization | 抓取与举升的神经闭环对照 |
| MPC | Model Predictive Control | 人形策略在仿真中滚动预测 |
| MPKPE | Mean Per-Keybody Position Error | 平均关键身体点位置误差 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Zixuan Liu、Mingkai Jia、Ziyue Zhu、Lizhi Bi、Rui Wang、Jinlin Wang、Qixin Zeng、Lin Shao |
| 机构 | 新加坡国立大学（NUS）、机科未来（RoboScience） |
| 原文 | [arXiv:2612.20951v1](https://arxiv.org/abs/2612.20951v1)；[官网 PDF](https://agencodeweb.github.io/assets/AGenCode.pdf?v=20261216a)（两份均 9 页，文本仅差 arXiv 页眉） |
| 开放资料 | [官网](https://agencodeweb.github.io/) · [代码](https://github.com/Panda-Shawn/AGenCode)（MIT，固定提交 65adc09，第三方数据及依赖另有许可证） |

## 为什么重要

它把编程智能体的预算与机器人执行的成本拆开，也让人可以检查最终控制逻辑。公平比较仍取决于观测、动作和信息权限是否一致。

## 核心机制

任务包先固定资产、训练实例、观测动作契约、频率和指标。智能体在训练集内生成并迭代候选；指标停滞或预算用完后冻结代码与参数，独立运行留出评测。抓取案例依据场景几何和手状态规划，再用闭环阶段推进；人形案例则使用完整仿真状态做在线 MPC，信息条件不同。

```mermaid
flowchart LR
    T["只读任务包与训练实例"] --> A["编程智能体生成代码"]
    A --> S["仿真运行与失效分析"]
    S --> A
    S --> F["冻结代码和参数"]
    F --> H["独立留出评测"]
```

### 开发协议的实际边界

Claude Code + Claude Opus 5.5 负责策略合成；`develop/launch.py` 复制过滤留出资产的任务包、训练数据只读挂载，跨 session 保存产物并计算已报告 API 成本。停机依据预先固定开发集上累积相对改善 1% 的规则或预算，不用独立留出集。未报告成本的 session 可能低估累计金额，默认 USD 100 不是论文逐任务实测花费。冻结策略是代码与参数不再变，但内部状态和在线数值重规划仍允许。

### 冻结策略的输入/输出与控制频率

| 任务 | 输入（真实提供条件） | 动作与频率 |
|---|---|---|
| XHand 仿真 | q/qdot、当前物体/环境点云、上次目标、step/dt/gravity 状态 | 18 绝对目标 [0:6] wrist、[6:18] fingers；20 Hz；200 决策 |
| 双 xArm7-XHand 仿真 | 主动臂/手关节位置和速度、物体点云、上次目标、step | 38 绝对目标 [0:19] 右臂手、[19:38] 左臂手；官网 code 20 Hz 轨迹展示 |
| Allegro 手内旋转 | q/qd/目标、物体/链接位姿、接触力、step；初始化还有物体几何、目标轴、质量/摩擦与 P/D gains | 16 维 [-1,1] 增量，每步 action/24 rad；20 Hz、399 步 |
| G1 跟踪/搬箱 | 完整仿真 qpos/qvel、求解器 warm-start、当前控制、随机模型参数、编码器偏置、未来参考帧；搬箱另含箱状态和参考 | 29 绝对关节目标；仿真 50 Hz、物理 200 Hz；计算约 0.2 s/step（README），不能当作真机实时推理 |
| xArm7+XHand 真机策略对应的仿真包 | 7 臂 + 12 手指状态、场景点云 | 19 绝对目标与 phase，20 Hz，仿真 200 步；物理集成未发布 |

G1 `SamplingMPC` 用同一 YAML 运行两项任务：128 候选、12 CEM 轮（首次 8）、30 步 horizon（0.6 s 仿真时间）、每两控制步重规划，当前状态复制入内部 MuJoCo-Warp 预测模型。不是由 LLM 在 50 Hz 直接出关节指令。

## 评测与证据

| 口径 | 作者报告 |
|---|---|
| XHand 仿真抓取，18,200 留出实例/910 物体资产 | 18,009/18,200（98.95%），闭环 PPO 96.92%；最终 1 s 抬高≥3 cm、水平移位≤5 cm、无禁止碰撞；开放环 TROGrasp++ 协议不同 |
| 双臂仿真举升，10,140 留出实例/507 物体资产 | 9,855/10,140（97.19%），PPO 79.42%；最长边 30 cm；还要求双手同时接触≥最后保持时间 80% |
| Allegro 手内旋转，4,096 留出实例 / 四类各 1,024 | 94.36% vs HORA 68.41%；球/箱/圆柱/倒棱锥 97.8/93.6/92.7/93.5%；平均 RotR 151.4 vs 308.8，Torque L1 1.36 vs 0.88；更稳并不等于更快、更低力矩 |
| G1 仿真 | 200 留出 LAFAN1 窗口 100% vs 96%，MPKPE 4.79 vs 61.90 cm；100 留出搬箱实例 71% vs 69%，训练 69.50% vs 86.75%；作者明确不作为 H2 匹配接口证据 |
| xArm7–XHand 真机 | 50 个物体中 48 个在最多三次内抓取成功，论文要求抬高≥5 cm、保持 7 s；官网记账另有短录像例外（下文）；双臂和 LEAP 手内旋转为定性演示，LEAP 使用重新训练的 30 帧 q/目标历史 |

### 官网真机数据的核对边界

[realworld.js](https://agencodeweb.github.io/realworld.js?v=20261212b) 给出累计有效尝试 1/2/3 次覆盖 45/47/48 物体，64 有效尝试、19 排除 episode，展示各物体的最后返回片段。其协议允许更短的成功录像：48 个标成功记录均是 shorter_successful_recording=true 且 final_hold_seconds<7（最短约 0.963 s）。因此不凭网站剪辑独立断言全部已保持 7 秒，也不能反推实际一定失败；论文是作者报告，原始长录像及 JS 指向的 evidence JSON 未取得。详见[站点证据归档](../../sources/sites/agencode.md)。

## 与其他工作对比

在同观测与同训练实例的闭环协议下，AGenCode 冻结的非神经代码策略在 XHand 灵巧抓取（18,200 留出实例）达到 98.95% 成功率，高于闭环 PPO（96.92%；开环 TROGrasp++ 为 84.74%，协议不同不直接排序）；在双臂举升（10,140 留出实例）达到 97.19%，高于闭环 PPO（79.42%）；在 Allegro 手内旋转（4,096 留出实例）达到 94.4% 成功率，高于 HORA Stage-1 冻结策略（68.4%），但平均旋转角度更低且平均力矩更高。相比端到端神经策略，AGenCode 将试错开销转移到开发阶段的编程智能体，换取评估期可读、可审计的确定性控制代码，但仍依赖任务包契约与感知前端（如真机抓取使用 SAM 2 分割）。

## 结论

冻结的可读代码可以成为低层策略，但可运行性由实际观测和计算预算决定。

- 神经网络不在冻结策略里，不表示整个感知链无神经网络；真机抓取用 SAM 2 分割。
- 留出实例不得参与迭代、停止条件或策略选取。
- 部署前剔除仿真特权输入并重新比较时延和闭环指标，不把 G1 仿真结果外推到真机。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as 抓取 evaluate.py
    participant S as Isaac 仿真评估
    participant W as policy_worker.py
    participant P as 冻结控制器
    E->>S: evaluate_native 选择 split 和场景索引
    loop 评估步
        S->>W: 传入当前观测
        W->>P: controller.act
        P-->>S: 经 worker 返回关节目标及阶段
    end
```

另在 Allegro 中，`tools.eval_prim` 分片调用 HORA HingeNative，经 `ZPrimGr` 解析参数并闭环输出动作，汇总需齐全批次。G1 则是 `run_eval.py` / `run_box_eval.py` 调用 `SamplingMPC.act`，完整状态复制给预测模型后选目标，IntegrityGuard 检查被评分环境未写入。

## 工程实践

先选一个抓取场景验证固定策略输入、输出和评测口径；运行前需备妥场景数据与对应仿真环境。此轮冻结 XHand 代码由实际 policy_worker.load_policy 导入 Policy 类成功；67 个仓库 Python 与 5 个官网 Python AST 检查通过，开发 launcher --help 和 PANEL/DEV/HELD 512/4096/4096 场景映射验证通过；未执行 GPU rollout 或真机实验。

- GitHub 未含独立双臂 task，但官网 [bimanual.py](https://agencodeweb.github.io/assets/code/bimanual.py) 可下载并与 JS SHA256 一致，估计挤压力来源是臂追踪误差与 Jacobian/模型重力，不是新增力传感器。缺仿真包、任务几何和数据，单个文件无法重跑双臂表格。
- 真实相机标定、SAM 2 分割流水线、机器人驱动，以及 xArm7 对应 10,000 对象的场景库制备未包含在此仓。LAFAN1、OmniRetarget 原始参考需另取；普通 XHand 精确 8,489 训练场景名单未公布。

## 局限与风险

公开实现不含原始完整开发日志与全部数据；只有双臂官网下载脚本而非独立任务包。人形 MPC 依赖仿真完整状态与在线预测，不能直接部署到实机。官网 inhand 代码为 ZPrimAx 系列而 GitHub 最终入口为 ZPrimGr，网页重建章节不等于历史实际调用轨迹。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)。
- [编程智能体验证闭环](../methods/coding-agent-verification-loops.md)。
- [SuperMimic](paper-supermimic.md)：G1 的神经策略对照；虽使用同一测试实例，但信息接口并不匹配。
- [PyRUA-Dex](paper-pyrua-dex.md)：同样通过仿真反馈完善冻结程序，针对不同双臂技能。
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)。

## 参考来源

- [论文全文核对](../../sources/papers/agencode-arxiv-2612-20951.md) · [源码归档](../../sources/repos/agencode.md) · [站点证据归档](../../sources/sites/agencode.md)。

## 推荐继续阅读

- [项目页](https://agencodeweb.github.io/) · [官方实现](https://github.com/Panda-Shawn/AGenCode)。
