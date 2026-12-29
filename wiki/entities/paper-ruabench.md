---
type: entity
project_id: ruabench
arxiv: "2612.25287"
project: https://ruabench.github.io/
venue: "RUABench Team Technical Report"
code: https://github.com/RLinf/RUABench
repository_owner: RLinf
tags: [paper, benchmark, manipulation, real-time]
status: complete
updated: 2026-12-29
summary: "在 Isaac Sim 中让动态场景随推理的墙钟时间推进，用同一任务的离线与分档在线评测区分决策能力和响应速度。"
original:
  - ../../sources/papers/ruabench.md
sources:
  - ../../sources/papers/ruabench.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/agentic-manipulation-policies.md
  - ../overview/hub-embodied-eval-benchmark.md
---

# RUABench：面向机器人使用智能体的实时动态操作基准 | A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents

## 一句话定义

在动态操作任务中，比较同一个系统在“推理时世界暂停”和“推理时世界继续走”两种条件下能完成多少。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过机器人接口观察、决策和行动的智能体 |
| SR | Success Rate | 完整满足任务成功条件的比例 |
| AT-Score | Anytime Score | 在线时域内对已取得进展积分的归一化指标 |

## 为什么重要

离线能选中正确动作，不代表来得及接住移动目标。固定初始布局与仿真任务时限，只改墙钟节奏，能直接观察闭环响应变慢后丢掉了哪些进展。

## 核心机制

论文统计 57 种独立工作流、73 个任务与机体配置：42 个单臂夹爪、18 个双臂夹爪、8 个单臂灵巧手、5 个双臂灵巧手。此前代码快照及 README 的 65 个注册任务 ID 已过时：截至 2026-12-29，固定提交的 `python -m ruabench list --json` 实际返回 73 个唯一配置 ID，均通过任务 YAML 与语言指令逐项核对；独立工作流仍为 57 个。仿真物理 200 Hz，控制与相机 20 Hz；控制步等于 50 ms 仿真时间，不等于所有模型每 50 ms 必须完成一次推理。离线等待推理时暂停仿真；三档在线分别以 0.125×、0.25×、1×推进，即每秒仿真给 8、4、1 秒墙钟时间。任务检查读仿真状态而非采信客户端的完成声明。

```mermaid
flowchart LR
    L["冻结布局及任务条件"] --> S["仿真与选定时钟模式"]
    S --> O["观测"]
    O --> P["策略或智能体"]
    P --> A["动作与时间约束"]
    A --> S
    S --> V["检查物理终态与里程碑"]
    V --> M["分别报告成功率、进度和在线进度曲线"]
```

## 实验与评测

arXiv v2（2026-12-20）表 2 补入 GPT-6.3 Astra，将七种 RUA 在 73 配置及四档时钟下进行比较（Score 为子任务进展 0–100，SR 为完整成功率）。下表为论文数据而非独立测量：

| 模型 | Offline SR / Score | Online-Slow | Online-Medium | Online-Real-Time | 四档均值 |
| --- | --- | --- | --- | --- | --- |
| GPT-6.3 Astra | 28.86% / 46.59 | 17.44% / 30.88 | 14.61% / 27.04 | 1.64% / 8.64 | 15.64% / 28.29 |
| GPT-6.2 Astra | 9.77% / 23.45 | 5.30% / 16.23 | 5.39% / 15.56 | 1.46% / 8.03 | 5.48% / 15.82 |
| Claude Opus 5.5 | 10.96% / 22.32 | 2.74% / 13.85 | 4.11% / 14.70 | 2.74% / 8.49 | 5.14% / 14.84 |

GPT-6.3 Astra 的 Score 在严格实时下降约 81.5%，离线与 Claude 的分差 24.27 缩至 0.15；Claude 受 API 限制每配置仅测一个代表布局，常规协议每配置 15 个（73×15=1,095 个布局、每标准代理四档共 4,380 个回合），不宜将严格实时成功率的排名反转当成同等样本的稳定领先。所有七个默认低推理预算 RUA 即使 Offline 也未完整完成长时程规划任务。论文按任务与机体配置等权汇总，评测是仿真而非真机。图 9 显示在线单臂夹爪 RUA 推理消耗 53.5%–87.1% 墙钟时间；观察/状态查询在调用次数的占比与耗时占比不同，不能把调用数减少等同实际延迟降低。

严格实时下，单臂夹爪 π0.5（5.87% / 16.33）超过 GPT-6.3 Astra（2.86% / 12.66）；双臂夹爪 π0.5（5.19% / 19.35）也优于 Astra（0% / 3.62）。论文附录 D.1 对两种单臂灵巧手端到端策略的基础设施无效试验特殊记零：π0.5 为 26/480、GR00T N1.7 为 27/480，SR/Score/AT 记零但耗时及延迟仅计 454、453 次有效试验。不能与官方本地汇总排除无效回合的口径混用。

### 论文附录与实现核对

- **先验收时序再看策略成绩。** 附录 B 的峰值画面年龄和时钟滞后均须小于 500 ms，持续滞后须小于 250 ms（在 250 ms 窗口判定）。RTX 4090 单环境协议里，GPT-6.2 Astra 的 630 个单臂夹爪回合首轮均通过时序检查；这不是任务成功率。235 个回合用了已验证的配置覆盖，另外 395 个保持全精度，不应将吞吐外推到任意负载。
- **增加推理预算的收益受任务时钟约束。** 同一 Astra 从低档调到 xhigh，离线完整成功率 9.77%→22.10%，严格实时仅 1.46%→1.74%，实时进度 8.03→8.37。附录 E 的 10 个未见单臂组合及 5 个未见双臂任务中，三种微调端到端策略四档都没有完整成功，但仍可能有部分进展。
- **Anytime Score 不等于最终分。** 固定源码的步进积分初值为零，较早获得里程碑会累积更大面积；未成功的评估器曲线最高 99。超出时域的事件不产生额外面积。运行结果应同存时间戳、最终状态和时序有效性。

### 实时榜单与参赛协议（2026-12-29 核对）

- [RUABench 官方实时榜单](https://ruabench.github.io/leaderboard/) 支持时钟、机体、Harness、策略类别筛选；默认严格实时 All（73 配置），按 SR 排序并显示 Score。所有任务覆盖不足的策略不能按完整 73 配置的成绩排名。页面源码包含按论文精确汇总的分数，避免将已四舍五入的分项再加权造成 0.01 偏差。
- 页面单独设 TEST 板：Skydive 属于 CUA（Computer-Use Agent），当前仅 Hang Mug 与 Pull Yellow Book 两项，按每档 6–7 个回合的局部试验展示，与全量 RUA / VLA / WAM 评测不同，不应直接比较榜单名次。
- [官方提交规则](https://ruabench.github.io/docs/submission.html)：本地公开 reference layouts 用于自测，**只有官方非公开布局评测计入正式榜单**。一个机体赛道四档须固定完整策略系统（权重、harness、提示词生成规则、记忆模块、工具及技能库）；单臂夹爪赛道只允许用 32 个 atomic 任务训练或积累可复用记忆和技能，10 个组合任务不允许用作训练或预写任务专用程序。提交需复现命令、检查点标识、逐回合原生结果/时间指标及录像；可使用约定的私有部署或模型接口，并非必须公开权重。
- [评测文档](https://ruabench.github.io/docs/evaluation-protocol.html) 当前本地规则排除 `infra_invalid`，方法超时与拒绝动作计失败；固定布局不自动重试。论文附录 B.1 将峰值 clock lag 与 frame age 的上界共同写为 0.25(1/ρ+1) s。当前代码 `runtime.yaml` + `core/clock.py` + `runner/rollout.py` 的默认值有所区别：clock lag 各在线档软阈值始终 0.25 s、硬阈值 0.50 s；图像年龄软阈值分别 2.0、1.0、0.25 s，硬阈值加 0.25 s 宽限；持续超限 0.25 s 也会触发异常。不要把论文公式当成当前 CLI 全部默认项，应锁定源码/配置，并保留时序无效原因及重试计数。

## 与其他工作对比

[具身智能体评测](../methods/embodied-agent-benchmarking.md)还需控制观测权限、布局与验收规则。这里的新增维度是将推理时间计入会继续演化的物理环境，不应拿离线排行榜替代线上排名。端到端基线按机体使用示范微调，文本智能体使用统一 RPent harness，比较的是整套系统，而非同训练数据的模型消融。

## 工程实践

先固定模型、布局、资产版本和时钟模式，再对照 `offline` 和 `realtime` 的动作时延及进度。代码将非法动作等方法错误记为失败，将仿真时钟或相机 SLA 问题记为无效基础设施试验；报告应同时保留无效与重试计数。基准是评测端，策略服务需单独部署。官方现新增独立 [RUABench-Policy](https://github.com/RLinf/RUABench-Policy) 训练与回放仓库，并公开 [8 组检查点](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt)：Panda 与双臂 ARX5 各三种 π0.5 / GR00T N1.7 / FastWAM，FR3 + Wave01 灵巧手两种 π0.5 / GR00T N1.7。单条预测回放并非闭环评测。有关策略接入参见[智能体操作策略](../methods/agentic-manipulation-policies.md)。

| 机体 | 关节/夹爪绝对目标维度 | π0.5 动作块 | GR00T N1.7 | FastWAM |
| --- | --- | --- | --- | --- |
| Panda | 8 | 50×8 | 16×8 | 32×8 |
| 双 ARX5 | 14 | 50×14 | 16×14 | 32×14 |
| FR3 + Wave01 | 29 | 25×29 | 25×29 | — |

20 Hz 下夹爪策略按原预测整段执行 2.5 / 0.8 / 1.6 s，灵巧手截断为前 8 步（0.4 s），再请求下一预测。模型回放原文声明一个 24 GB GPU 可跑单条参考预测，不能外推至 8 GB 显卡或整个仿真+策略链路。

当前公开 [CUA 仿真控制台](https://github.com/RLinf/RUABench/tree/136e2f3a9f2f96f3555da96b5bf4e19ed114d116/scripts/skydive) 提供本地或另机连接、双相机预览、动作回执与原生结果导出，操作者可通过浏览器或屏幕智能体交互；控制台不自行开启 Agent 会话，不向外部服务发送提示词。用于该 TEST 轨道，不代表已完成全套任务测试。

### 源码运行时序图

以下是单回合 VLA 路径，依据 `runner/evaluation/launcher.py` 与 `runner/cli.py`，不代表 RPent 路径。

```mermaid
sequenceDiagram
    participant U as 评测命令
    participant L as Launcher
    participant W as Episode worker
    participant S as SimulationSession
    U->>L: eval vla 及任务与模式参数
    L->>L: 解析 PolicySpec 并生成 worker 命令
    alt dry run
        L-->>U: 输出命令，不启动仿真
    else 执行
        L->>W: subprocess.run
        W->>W: 解析并合并回合配置
        W->>S: run_environment 使用策略工厂
        S-->>W: 返回回合结果
        W-->>L: 输出结果与退出码
    end
```

## 局限与风险

作者结果绑定指定仿真、控制接口、布局与算力；不证明真实机械臂有同样的接触结果或节拍。此次重新核对 Hugging Face 为公开、不门控，数据卡列 CC BY-NC 4.0；原生评测代码 Apache-2.0，第三方资产与底座模型许可需另查。未下载全部数据、模型和仿真环境。已通读 arXiv v2 正文及附录、核对公开文档和当前固定源码。在 CPU/Python 3.12 环境（官方要求 Python 3.11，非完整安装）运行官方 Anytime Score、策略时序字段、安装器模拟测试 12/12 通过；原始 CLI dry-run、73/73 任务目录 YAML/指令核对、三档 timing guard 合成断言及 CUA 120 回合排程通过。未运行 Isaac Sim、API 模型推理、GPU 训练或真机；排程、dry-run 与合成时序检查均不是任务成功结果。

## 结论

离线潜力和严格实时能力必须分别验收；优秀离线分数不是低延迟控制的保证。

- 先验证 clock lag 与 frame age，再报告 SR / Score / AT-Score，并保留无效与重试数。
- 同一固定系统在四档时钟使用同布局、检查点和技能库，组合泛化须隔离训练任务。
- 通过动作块执行和推理耗时区分持续控制频率与高层规划频率；高推理预算仅在物理窗口容许时有效。
- 将完整榜单、单机体榜单、少样本 CUA TEST 与局部回放分别解读，不把局部试验误称全量或真机结果。

## 关联页面

- [RUA-Arena](./paper-rua-arena.md) — 用练习后冻结的 harness 验证六轴迁移和墙钟效率，区别于动态时钟推进。

- [具身评测基准纵深](../overview/hub-embodied-eval-benchmark.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [官方报告、固定代码及数据归档](../../sources/papers/ruabench.md)

## 推荐继续阅读

先读报告 §4–6 与附录 B，再看在线文档的 Timing & Metrics；复现时从单回合开始，不把 dry-run 当成功轨迹。
