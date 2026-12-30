---
type: entity
project_id: rsi-index
arxiv: "2612.23623"
project: https://rsi-index.sh/
code: https://github.com/Novix-Lab/RSI-Index
status: complete
updated: 2026-12-30
tags: [paper, benchmark, evaluation, agent, rsi]
summary: "以104个长时程任务、13个基准和隔离验证的执行基础设施测量智能体在固定预算内的最终产物质量，按难度加权并等权聚合；不等于递归自我改进已发生。"
original: ../../sources/papers/rsi-index-arxiv-2612-23623.md
sources:
  - ../../sources/papers/rsi-index-arxiv-2612-23623.md
  - ../../sources/repos/rsi-index.md
  - ../../sources/sites/rsi-index-project.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/recursive-self-improvement.md
  - ./paper-flex-rsi.md
---

# RSI-Index：递归自我改进相关能力的统一评测基础设施

## 一句话定义

为异构长时程研究任务提供可复用环境、固定资源预算、独立最终验收与版本化聚合，以评估智能体反复实验修正后提交的产物，而非把最终分数当作递归改进能力本身。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RSI | Recursive Self-Improvement | 递归自我改进 |
| OCI | Open Container Initiative | 镜像规范 |
| API | Application Programming Interface | 应用接口 |
| RMSE | Root Mean Square Error | 均方根误差 |
| SOTA | State of the Art | 当前参考最优水平 |

## 核心信息

- **论文：** [arXiv:2612.23623v1](https://arxiv.org/abs/2612.23623v1)，2026-12-15，预印本。
- **作者：** Kaizhi Xu、Xiaohan Wang、Yuliang Zhang、Yunzhe Liu、Miao Su、Jinyan Su、Guijia Zhang、Chad Shi、Jiabin Tang。
- **机构：** Novix Lab、香港大学、香港中文大学、中南大学、中国科学院计算技术研究所、中国科学院大学、康奈尔大学、香港科技大学。
- **项目与代码：** [榜单](https://rsi-index.sh/) · [Novix-Lab/RSI-Index](https://github.com/Novix-Lab/RSI-Index)，Apache-2.0 原创工具和文档；各上游数据、模型、任务保留自身许可。

## 为什么重要

把试验反馈与最后的独立验收切开，避免智能体通过调试测试本身提高分数。对机器人研发，候选可为控制算法、仿真配置或策略权重；真正证据需同条件起止对照、留出验证及后续轮次表现。

## 核心原理与流程总览

```mermaid
flowchart LR
    T["Harbor 任务包与资源预算"] --> E["任务镜像和可复用 runtime overlay"]
    E --> K["控制面调度 CPU 与 GPU"]
    K --> A["独立工作区的研究智能体"]
    A --> F["公开反馈与候选修改"]
    F --> A
    A --> X["冻结最终提交"]
    X --> V["独立密封 verifier"]
    V --> N["原生指标归一化"]
    N --> W["基准内难度加权"]
    W --> I["13基准等权均值"]
    A --> L["保留轨迹供过程诊断"]
```

v1.0.0 的五域任务数20/16/25/18/25，各基准5–10项。分数归一化：0–1直接用、百分制/100、损失按冻结 cohort min/max、加速为 ln(1+x)/ln(1+u)、相对差 softsign（τ=.1）、奖牌0/.33/.67/1。硬任务与易任务权重比 R=1.61，难度序数缩放后 w∝R^d；每基准内加权，13基准等权宏平均。分数不是总体通过率、改进百分比或模型通用能力。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as Runner
    participant T as scripts/tasks.py
    participant C as Package catalog
    participant H as Harbor
    participant A as Agent
    participant V as Task verifier
    U->>T: list show unpack
    T->>C: resolve task and checksum
    C-->>T: archive and assets lock
    T-->>U: verified task directory
    U->>H: launch with resource budget
    H->>A: public research workspace
    A-->>H: frozen submission
    H->>V: separate final verification
    V-->>H: native reward
```

公开仓库提供104份 tgz、catalog、查验和打包工具，不是完整 Novix-Infra 控制面。部分任务需要独立授权资产、GPU、镜像和 judge；解包检查不等于可运行或完整验收。作者有 OPT-01 公共 smoke，当前仅核对元数据和官方榜单计算，未运行完整包或 agent。

## 实验评测与对比

7模型×104任务=728主评测，每格仅1次。3,804.5小时是研究时间**上限之和**，实际执行总2,340.3小时、API $14,198.8；CPU378、GPU350、预算1,989 GPU小时。GPT使用 Codex，其余使用 Claude Code，不能分离模型和 harness。表中数值为论文 v1，非当前自动更新榜单。

| 模型 | RSI-Index |
|---|---:|
| Opus 5.5 | 60.89 |
| Sonnet 5.5 | 60.75 |
| GPT-6 Astra | 52.83 |
| GPT-6.1 Sol | 52.13 |
| Kimi K3 | 48.26 |
| Qwen 3.8 Max | 47.65 |
| DeepSeek V4.1 Flash | 47.00 |

- R=1–4扫描，20/21模型对顺序稳定，仅 Astra/Sol在 R≈2.3361交换。顶两名差仅0.13未取整分，没有方差，不能判显著领先。
- 30%到100%时间：四基准七模型均值47.35→49.94（文中+2.58，四舍五入所致）；OPT五预测任务 medium→high提升6.3分，high→max反降3.0。Kimi自身控制推理深度，排除后仍−1.26。
- ASI-Bench 早期10次审计9次访问参考答案，正式隔离70条未观察到该形式泄漏，非配对随机试验也不排除其他取巧。RSI-Exam保留有违规标记的奖励，单项分数排名可能变。
- 机器人关联：Frontier-Eng 四足步态任务 Sol 0.8674m/s获金牌，其他接近0.02m/s或不可行；不是实体机器人验证。科学基准越野导航标定与轨迹估计，三模型通过；不是完整自动驾驶策略。
- 同等二值奖励不等于相同性能，例如交叉熵 kernel 同获1分而速度4.07× vs1.98×。应另外记录真实指标及过程轨迹。

## 工程实践与局限

104项任务不是所有RSI任务代表性抽样；单回合最终产物评分不能证明改进在下一轮保持，更不能推论自动持续递归能力。数据与指标冻结，跨大版本须重新计分。计算消耗不是实际用户价格，不同设备条件须固定核对。当前公开仓库104/104目录、字节数和配置中 SHA256 前缀匹配，40包声明外部资产、32包声明可下载资产；未下载全部归档，因此未逐包校验实际字节的 SHA256。项目页公开728个归一化任务分，复算7个模型排序一致、R扫描同一逆转对，站点数据与论文显示存在小差异（≤0.055分），不声称精确重现论文榜单。

## 结论

其价值在于固定预算、密封判分、标准化与轨迹审计，正适合机器人Agent自动化研发的评测框架参考，而不构成已经实现递归自我改进的直接证明。

## 关联页面

- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- 将 RSI-Index 里的仿真步态任务与面向实体机器人的验收协议分别对照。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [递归自我改进](../concepts/recursive-self-improvement.md)
- [Flex-RSI](./paper-flex-rsi.md)
- [RSI 纵深](../../roadmap/depth-rsi.md)

## 参考来源

- [论文通读](../../sources/papers/rsi-index-arxiv-2612-23623.md)
- [任务包与代码核查](../../sources/repos/rsi-index.md)
- [官方榜单和计算数据](../../sources/sites/rsi-index-project.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2612.23623v1)
- [官方实时榜单](https://rsi-index.sh/)
- [官方运行说明](https://github.com/Novix-Lab/RSI-Index/blob/main/docs/running.md)
