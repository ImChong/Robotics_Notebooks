---
type: entity
project_id: robouniverse-10k
arxiv: "2611.31002"
project: https://lab.einsia.ai/robo-universe/
code: https://github.com/Einsia/RoboUniverse-10K
tags:
  - real2sim
  - benchmark
  - embodied-ai
  - manipulation
  - simulation
  - tsinghua
  - pku
  - uiuc
  - hku
  - ucl
  - unc-chapel-hill
status: complete
updated: 2026-12-02
related:
  - ./paper-robowild.md
  - ./paper-agentic-real2sim.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/hub-embodied-eval-benchmark.md
sources:
  - ../../sources/papers/robouniverse_10k_arxiv_2611_31002.md
  - ../../sources/sites/robouniverse-10k.md
  - ../../sources/repos/robouniverse-10k.md
original:
  - ../../sources/papers/robouniverse_10k_arxiv_2611_31002.md
summary: "RoboUniverse-10K：从真实示教视频构建 10,807 个可复位、可验证的 Isaac Sim 环境，500 项独立零样本评测；具身 coding agent 的 SFT 将成功率从 0.8% 提升至 21.2%。"
---

# RoboUniverse-10K（通过真实到仿真环境迈向智能体机器人的规模化时代）

**RoboUniverse-10K: Toward the Scaling Era of Agentic Robotics via Real-to-Sim Environments**（arXiv:2611.31002v1，2026）。[PDF](https://arxiv.org/pdf/2611.31002v1) · [HTML](https://arxiv.org/html/2611.31002v1) · [项目页](https://lab.einsia.ai/robo-universe/) · [评测代码](https://github.com/Einsia/RoboUniverse-10K) · [环境数据](https://huggingface.co/datasets/Einsia/RoboUniverse-10K) · [模型权重](https://huggingface.co/Einsia/RoboUniverse-35B-A3B)。

## 一句话定义

用真实机器人操作视频生成独立可执行的物理任务及验证器，使编程智能体能通过观察、写代码、执行和修正开展大规模后训练与留出任务评测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| QA | Quality Assurance | 独立质量验收 |
| SFT | Supervised Fine-Tuning | 多轮工具轨迹监督微调 |
| RL | Reinforcement Learning | 可验证奖励的后续训练方向 |
| IK | Inverse Kinematics | 末端目标到关节目标的求解 |
| RGB | Red Green Blue | 彩色相机观察 |

## 为什么重要

- 扩展对象是可执行、可复位的环境，而非只增加静态动作轨迹。
- 通过训练与未见任务分离检测泛化，并用物理证据验证结果，不以代理自报完成为准。
- Agent 写控制程序而非直接输出端到端动作；感知、运动学与接触闭环仍是瓶颈。

## 核心信息

| 项目 | 论文口径 |
|---|---|
| 机构 | 清华大学、Einsia.AI、北京大学、伊利诺伊大学厄巴纳-香槟分校、香港大学、伦敦大学学院、北卡罗来纳大学教堂山分校 |
| 环境 | 10,807 个 Isaac Sim 环境；10,307 训练，500 留出 |
| 本体 | 单臂 Franka 4,132；双臂 AgileX 6,675 |
| 单臂任务 | 抓放 1,375；装配与关节操作 1,801；柔性与材料 877；复合 79 |
| 双臂任务 | 协同搬运交接 3,460；装配稳定 1,409；柔性转移 500；分阶段协作 1,306 |
| 代表数据源 | DROID、BridgeData V2、RoboDesk、RoboCOIN、GM100 等 |
| 留出集 | RoboUniverse-Verified：200 单臂、300 双臂；10 位专家人工核查 |

## 核心原理

真实视频筛选、去重并转写任务规格；构建 agent 用 SAM 3.1、DA3 深度、资产库和物理建模技能重建场景，编写参考控制程序与 verifier。QA 独立检查语义与场景保真、reset/replay、一致的成功与失败判据，并返工修复。合格任务封装成 Harbor 环境。

公开接口仅允许读取图像和机器人状态并发送关节目标，仿真在模型思考时暂停。评测每个 episode 只有一次尝试；finish 或预算耗尽后独立 verifier 检查日志及终态，输出 0/1。参考 Franka 控制 20 Hz、AgileX 15 Hz，物理均 240 Hz（附录 §7.1）；无内置 IK 服务，代理自行实现运动学。验证器检查实际交互、目标终态、释放后静止及物理有效性，防止瞬时成功或穿透造成误判。

## 项目流程图

```mermaid
flowchart TD
    A["真实操作视频"] --> B["筛选去重与任务规格"]
    B --> C["构建代理：分割、深度、资产、物理建模"]
    C --> D["Isaac Sim 场景、参考控制器与验证器"]
    D --> E{"独立 QA：保真、复位回放、判据"}
    E -->|失败| C
    E -->|通过| F["隔离 Harbor 任务"]
    F --> G["训练集 10307"]
    F --> H["专家验证留出集 500"]
    G --> I["多轮轨迹蒸馏与 SFT"]
    I --> J["观察、编程、执行、修正"]
    H --> J
    J --> K["独立终局验证器：二值奖励"]
```

## 源码运行时序图

基于官方 README 与 evaluate.py 的静态阅读；仿真与 agent 内部接口按论文 §2.1，未执行 GPU 复现。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant E as evaluate.py 或 inference.py
    participant M as SGLang 模型服务
    participant D as catalog.csv / ZIP
    participant H as Harbor / Docker Compose
    participant A as Coding Agent / roboenv_client
    participant S as Isaac Sim sidecar
    participant V as 独立 verifier
    U->>E: run --data --case 或 --split
    opt 使用发布模型
        E->>M: 确认服务暴露了指定模型
    end
    E->>D: 读取任务与校验 SHA256
    E->>E: materialize 解包并配置容器
    E->>H: subprocess.run harbor run
    H->>S: 启动场景并复位
    H->>A: 指令与公开接口
    loop 预算内闭环
        opt 使用发布模型
            A->>M: 带观测的对话请求
            M-->>A: 命令与工具调用
        end
        A->>S: observe 或 step_chunk
        S-->>A: RGB 与关节状态
    end
    A->>H: finish 或预算结束
    H->>V: 独立核查物理日志和终态
    V-->>H: 终局奖励
    H-->>E: job results
    E->>E: summarize.outcome 判别结果
```

## 评测与结果

| 指标 | 论文结果 |
|---|---|
| 最佳被测闭源模型 | 85.8%（GPT-6.2 Astra） |
| Claude Opus 5.5 | 76.8% |
| 表 2 四个开放权重基线范围 | 2.6%–10.0%（不含 §4 的 SFT 前基座） |
| SFT 数据 | 约 17K 多轮轨迹、0.79B tokens；GPT-6 Astra Medium |
| 总体成功率 | Qwen3.6-35B-A3B 0.8% → RoboUniverse-35B-A3B 21.2% |
| 单臂 / 双臂 | 2.0%→40.5% / 0→8.3% |

Table 2 与 3 的口径为 500 个留出任务。§4.1 的全参数 SFT 指语言主干；视觉编码器和对齐层冻结。弱模型在需要抓取时尤其困难；前沿模型约八成失败发生于接触之后，柔性布料仍难解决。盖子任务中 6 mm 偏心、5.6° 倾角超过 2 mm/4° 阈值，说明视觉近似完成不等于物理达标。SFT 学到建模、修正、验证程序，双臂仍受空间感知与协调限制。

## 结论

该工作的主要贡献是规模化构建可验证交互环境并展示编程智能体的监督后训练收益。

- 将环境构建和独立验收分工，避免构建器同时自评。
- 明确训练和留出任务边界，固定数据 revision 与预算。
- 抓取、接触力与终态精度需要单独诊断，不能只看高层任务理解。
- 以单臂与双臂分项观察 SFT 收益，避免总体指标掩盖双臂瓶颈。
- 外部 LIBERO-MAX、RoboCasa、RoboTwin 2.0 及真实 Franka 绘图为迁移案例，不是普遍部署成功率证明。

## 对比

| 路线 | 侧重点 | 边界 |
|---|---|---|
| RoboUniverse-10K | 从视频批量生成可验证环境，训练和独立留出评测 | 主要为短原子技能；不能替代真机长期部署验收 |
| [Agentic Real2Sim](./paper-agentic-real2sim.md) | 用真实观测构建物理仿真场景 | 对照环境构造与物性建模问题 |
| [RoboWild](./paper-robowild.md) | 复杂真实场景中的机器人使用评测 | 不直接以不同基准成功率排名 |
| [VLA](../methods/vla.md) | 视觉、语言条件到动作的策略映射 | 编程代理则通过程序调用公开控制接口；不能将两种执行方式视作同一模型架构 |

## 工程实践

- **先验数据再跑仿真。** 固定数据 revision `0775b4832b70997eb9b138072566cff5d13b254a`，校验官方 README 的两个 CSV 哈希。用 `python evaluate.py list --data "$DATA" --split heldout500` 实测得到 500 条唯一任务（Franka 200、AgileX 300）。完整目录实数为 10,807；数据浏览器的 CSV 只是索引，单任务 ZIP 才包含场景和执行文件。
- **模型评测走专用入口。** 评测仓提交 `532745c834b3f1d3e798d7a9646f9742a24ce95e` 的 `inference.py run` 在任务准备后调用 Harbor 0.25.0 的 Claude Code 适配器，固定客户端 2.1.283 并关闭 thinking。仿真侧需要支持 RTX 的 GPU；SGLang 模型服务可以放另一台主机。这里仅运行 CLI 与清单检查，没有拉取模型权重或启动仿真。
- **两个分母分别报告。** 正式留出集报告成功数 / 500，同时列出成功、失败、缺失、异常；脚本的 `success_rate_among_scored` 只以成功和失败为分母。参考控制器是环境自检，不计为智能体成绩。

附录 C.1–C.3（PDF pp. 26–29）补充了实现约束：执行代理应先读取动作规格，分块控制须检查反馈，重复请求需去重，结束不会额外推进物理；构建代理必须依赖真实接触与关节驱动；独立 QA 必须检查判定分支，构造失败与有效替代解的回归案例，并在修复后重跑参考轨迹及复位回放。

## 局限与风险

- 论文 §6 明确复杂关节物体的闩锁、摩擦及接触动力学难从视频恢复，场景仍简化。
- 当前主要为短原子操作，长程任务覆盖有限。RL-ready 不等于已经证明在线 RL 收益。
- 评测源码及模型卡声明 Apache-2.0；数据卡未列统一数据许可证，第三方资产依原条款。公开的是评测代码、任务包与 SFT 权重，不能推定原始示教视频、完整 Builder 或训练流水线也已发布。
- 已补读 PDF 附录 C 的全部已公开提示词摘录（第 26–29 页）；论文仅披露摘录，完整内部构建配置与 GPU 复现仍未验证。

## 关联页面

- [Agentic Real2Sim](./paper-agentic-real2sim.md) — 物理环境构造方法对照
- [RoboWild](./paper-robowild.md) — 复杂场景机器人代理评测对照
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)
- [机器人操作任务](../tasks/manipulation.md) — 抓放、装配、柔性操作及双臂协调的任务能力
- [VLA 方法](../methods/vla.md) — 对比端到端动作策略与基于程序的控制代理
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [论文原文归档](../../sources/papers/robouniverse_10k_arxiv_2611_31002.md)
- [项目页核查](../../sources/sites/robouniverse-10k.md)
- [评测源码归档](../../sources/repos/robouniverse-10k.md)

## 推荐继续阅读

- [原文 HTML](https://arxiv.org/html/2611.31002v1)
- [官方评测实现](https://github.com/Einsia/RoboUniverse-10K)
- [环境数据与目录](https://huggingface.co/datasets/Einsia/RoboUniverse-10K/tree/0775b4832b70997eb9b138072566cff5d13b254a)
- [RoboUniverse-35B-A3B 固定模型版本](https://huggingface.co/Einsia/RoboUniverse-35B-A3B/tree/c62098b3c2b7dc53648ecb1072f5af85083348ef)
