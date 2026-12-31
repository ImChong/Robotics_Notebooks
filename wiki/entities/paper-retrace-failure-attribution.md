---
type: entity
project_id: retrace-cross-stage-failure-attribution
arxiv: "2610.15814"
tags: [paper, manipulation, agentic, robotics, fudan, singapore-management-university]
topic: [manipulation, ai-agents]
status: complete
updated: 2026-12-31
summary: "ReTrace 面向跨阶段依赖操作任务，以双智能体回溯归因和幅度渐进修正机制在无示范、无参数更新下将真机失败转化为可复用操作技能；FR3 插头插入与倒球在 Astra-low 上从 0% 提升至 80% 和 100%。"
original:
  - ../../sources/papers/retrace_arxiv_2610_15814.md
sources:
  - ../../sources/papers/retrace_arxiv_2610_15814.md
  - ../../sources/blogs/wechat_robotshub_5_computer_robot_projects_2026-12-31.md
related:
  - ./paper-harness-vla.md
  - ./paper-solve-sparse-keyposes.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
---

# ReTrace：面向自改进机器人操作的跨阶段失败归因 | ReTrace: Cross-Stage Failure Attribution for Self-Improving Robotic Manipulation

## 一句话定义

ReTrace 是一个无需人类示范和参数更新的双智能体操作自改进框架：回合后把下游失败回溯归因到上游早期决策，用容量受限的待测修正缓冲逐轮评估与调整修正幅度，再把有效经验固化为可跨模型复用的文本技能。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FR3 | Franka Research 3 | 本文真机评测使用的 7 自由度协作机械臂 |
| OOD | Out-of-Distribution | 改变物体位姿并加入干扰物的分布外泛化评测设定 |
| VLA | Vision-Language-Action | 端到端视觉语言动作策略（如 π₀、OpenVLA），文中作为相关工作对照 |
| DoF | Degrees of Freedom | 本文控制接口为 6D 末端 delta 位姿加 1D 夹爪开合 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 复旦大学（Fudan University）、新加坡管理大学（Singapore Management University） |
| 资料 | [arXiv:2610.15814v3](https://arxiv.org/abs/2610.15814v3)（2026-12-07；v1 2026-10-11），[HTML 全文](https://arxiv.org/html/2610.15814v3) |
| 平台 | 单臂 Franka Research 3（3 路常规相机 + 插头插入任务额外 1 路插座近景相机） |
| 开源状态 | **未列出官方代码/项目页**（截至 2026-12-31，arXiv 与公开检索均无 ReTrace 官方仓库） |

## 为什么重要

复杂操作任务普遍存在**跨阶段依赖（cross-stage dependencies）**：上游动作（如抓勺子或抓插头）已经成功完成了「抓起来」这一局部目标，却因抓取点力矩不稳或旋转后腕部相机位置过低，在下游阶段（倒球、插拔）引发失败。

普通即时重规划和通用回合总结存在两个盲区：
1. **归因错位**：只盯着失败发生那一刻调整轨迹，漏掉真正肇事的上游决策；
2. **反馈延迟导致过早放弃**：正确的修正方向在首次试探时可能只是幅度不够（例如夹爪倾斜角度不足），若只按「整任务成功与否」裁决，就会把本来有效的方向扔掉。

## 核心原理

ReTrace 由同一个多模态基础模型 $G$ 实例化的两个角色（**Executor** 与 **Attributor**）及 **Experience Memory**（技能 $\mathcal{S}$、容量受限的待测修正缓冲 $\mathcal{B}$、上一回合轨迹 $\tau_{r-1}$）组成：

1. **回合内执行环（Within-attempt loop）：** Executor 按任务指令、观测 $o_t=(V_t,s_t)$ 与经验记忆生成动作块，执行后依据新观测与反馈继续闭环。
2. **跨回合归因与结构化修正（Cross-attempt loop）：** Attributor 对比 $\tau_r$ 与 $\tau_{r-1}$，判断卡点源于局部执行还是上游阶段，并将单因素待测修正表示为：
   $$\delta_i^{(r+1)} = (p_i, c_i, \rho_i^{(r+1)})$$
   其中 $p_i$ 是目标问题、$c_i$ 是调整方式、$\rho_i^{(r+1)}$ 是下一轮规划幅度。缓冲容量 $|\mathcal{B}| \le K$ 用于限制单次改动变量数，便于归因验证。
3. **基于阶段进展而非终局成败的评估与沉淀：** 对照前后轨迹在对应阶段的变化，将修正标记为 `effective`、`ineffective` 或 `uncertain`。`effective` 但未彻底解决的任务修正会固定 $(p_i,c_i)$ 并调节 $\rho_i$ 继续细化；经证实的做法与失败教训沉淀进可复用技能 $\mathcal{S}$。

### 流程总览

```mermaid
flowchart TD
  I["任务指令与初始观测"] --> EX["Executor（回合内闭环）"]
  MEM["Experience Memory（技能 S / 待测缓冲 B / 上轮轨迹）"] --> EX
  EX --> ACT["FR3 执行 10 Hz 末端 delta 位姿动作块"]
  ACT --> ENV["物理环境与新观测"]
  ENV --> EX
  ENV --> TR["本回合完整轨迹 τ_r"]
  TR --> AT["Attributor（回溯归因与对比评估）"]
  MEM --> AT
  AT --> CLS{"判定修正效果"}
  CLS -->|effective| SK["沉淀至技能 S（仍可留在 B 调幅度 ρ）"]
  CLS -->|uncertain 或待细化| BUF["保留于待测缓冲 B（|B| ≤ K）"]
  CLS -->|ineffective| DROP["移除缓冲并将教训写入技能 S"]
  SK --> MEM
  BUF --> MEM
  DROP --> MEM
```

### 源码运行时序图

**不适用**：已核对 arXiv:2610.15814v3 HTML 全文与公开检索，截至 2026-12-31 论文及作者页面均未提供可独立运行与核验的官方项目页或源码仓库。

## 工程实践与评测

### 硬件与控制设定（Appendix A）

- **机器人与动作空间：** Franka Research 3（FR3），7 维动作（基座系 6D 末端 delta 位姿 + 1D 夹爪开合），标称 10 Hz 执行，单步平移/旋转缩放固定为 `0.05 m` 与 `0.2 rad`。
- **动作块与决策预算：** 技能学习期固定 10 步/决策（约 1 s）；推理评测期允许模型自选 10/20/30 步/决策。预算为 25 次决策（插头插入 35 次）。
- **相机布局：** 共用侧视、前视、腕部 3 路相机；插头插入任务额外增加 1 路插座近景相机。

### 主结果与跨模型迁移（Table 1，每配置 10 次试跑）

所有任务技能均由 **GPT-6 Astra-high** 在标准场景下自主探索学得，随后直接以文本上下文提供给不同模型与推理强度：

| 模型配置 | 香蕉抓取 | 堆方块 | 常规均值 | 倒球 | 插头插入 | 跨阶段均值 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Astra-high（基线，无技能） | 100% | 90% | 95% | 20% | 10% | 15% |
| GPT-6 Astra-low（无技能 → +ReTrace） | 100% → 100% | 80% → 100% | 90% → 100% | 0% → **100%** | 0% → **80%** | 0% → **90%** |
| GPT-6.1 Sol-high（无技能 → +ReTrace） | 90% → 100% | 70% → 100% | 80% → 100% | 10% → **70%** | 0% → **90%** | 5% → **80%** |
| GPT-6.1 Sol-low（无技能 → +ReTrace） | 100% → 100% | 60% → 100% | 80% → 100% | 30% → **80%** | 0% → **60%** | 15% → **70%** |

### 学习效率与消融（Table 2 & Table 3，Astra-high，10 次独立探索）

| 方法 / 消融 | 倒球 @3 / @5 | 插头 @3 / @5 | 均值 @3 / @5 |
|---|---:|---:|---:|
| Harness VLA 基线 | 50% / 60% | 30% / 50% | 40% / 55% |
| `+ two agent`（去归因与渐进改进） | 40% / 50% | 40% / 60% | 40% / 55% |
| `+ two agent + Failure Attribution` | 60% / 60% | 60% / 70% | 60% / 65% |
| **完整 ReTrace**（+ Progressive Improvement） | **90% / 90%** | **50% / 90%** | **70% / 90%** |

- **OOD 泛化（Table 4，换位姿+干扰物，10 次试跑）：** 标准场景学得的技能在 Astra-low 上把倒球从 20% 提升至 80%、插头从 0% 提升至 60%（均值 10%→70%）；Sol-high 均值 10%→55%；Sol-low 均值 0%→50%。
- **决策调用数（§4.5）：** 12 组评测配置中有 11 组平均决策次数下降（例如香蕉抓取 Sol-low 从 18.4 降至 14.8）。
- **典型轨迹（§4.4，Fig. 6）：** 倒球首轮抓勺柄导致力矩失衡滚落，第二轮改抓勺头侧即成功；插头插入首轮抓姿导致旋转后腕部相机低于插头插脚引发碰撞风险，第二轮按提议倾斜 0.5 rad 改善但仍不足，第三轮保留该修正并调至 0.9 rad 后完成插入。

## 与其他工作对比

| 维度 | ReTrace | [Harness VLA](./paper-harness-vla.md) | [SOLVE](./paper-solve-sparse-keyposes.md) |
|---|---|---|---|
| 核心痛点 | 跨阶段依赖的失败归因与幅度细化 | 冻结 VLA 接触原语编排与扰动恢复 | 稀疏有序关键位姿降低逐步推理开销 |
| 修正机制 | 限量待测缓冲 $\mathcal{B}$ + 单因素幅度迭代（`effective`/`ineffective`/`uncertain`） | Task/Global Memory 蒸馏与重绑定 | 基于不同布局试跑反思后冻结文本规则 |
| 动作接口 | 10 Hz 末端 delta 位姿动作块 | 解析原语 + 冻结 `vla_act` 接触原语 | 分段规划绝对末端关键位姿 + 点查询 |
| 开源状态 | 暂无官方源码 | 已开源（`RLinf/RPent`） | 截至 2026-12-04 占位待发布 |

## 结论

**在存在跨阶段依赖的操作任务中，决定自主试错效率的不是换用更强推理模型，而是「限制单次改动变量 + 保留有效方向并渐进调节幅度」的验证机制。**

1. **终局成败是过粗的学习信号** — 即使最终插入仍失败，只要 `0.5 rad` 倾斜改善了碰撞间隙，就应保留方向并加大至 `0.9 rad`，避免退回盲目换招。
2. **用有界待测缓冲控制归因混杂** — 一次只放行少数兼容的 $(p_i, c_i, \rho_i)$ 改动，使前后轨迹对比 $\tau_r$ vs $\tau_{r-1}$ 具备可判别性。
3. **高推理模型产技能、低成本配置可复用** — Astra-high 探索沉淀的文本技能可零参数迁移给 Astra-low 与 Sol-low，并同步降低 11/12 配置的决策调用次数。
4. **阅读二手报道需核回原文细节** — 部分中文报道将插头失败简写为「夹爪堵住插口」，论文 §4.4 实际记录为「旋转后腕部相机低于插脚产生碰撞风险」，工程排查时应关注传感安装包络与相对位姿。

## 局限与风险

- **无公开复现包：** 论文未释放源码、提示词模板、缓冲上限 $K$ 具体值及轨迹日志，复现需自行搭设 FR3 控制接口与评估流程。
- **评测规模与复位假设：** 仅覆盖 1 台 FR3、4 个桌面任务（各 10 次试跑），且探索期每回合从固定初态开始，未涵盖长程多物体链或真机自动复位难度。
- **缺少端到端成本口径：** 报告了平均决策次数，未公开每回合墙钟耗时、API token 费用与失败等待开销。
- **传感与模型依赖：** 插头插入额外依赖插座近景相机；零样本与归因均依赖闭源前沿多模态模型（GPT-6 Astra / 6.1 Sol）。

## 关联页面

- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md) — Stage 3「独立验证与因果故障归因」
- [Harness VLA](./paper-harness-vla.md) — Table 2 直接对比基线
- [SOLVE：稀疏有序关键位姿](./paper-solve-sparse-keyposes.md) — 同类前沿模型闭环操作对照
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [机器人操作任务](../tasks/manipulation.md)

## 参考来源

- [ReTrace 论文全文归档（arXiv:2610.15814v3）](../../sources/papers/retrace_arxiv_2610_15814.md)
- [RobotsHub 公众号二手线索归档（2026-12-31，仅作发现入口）](../../sources/blogs/wechat_robotshub_5_computer_robot_projects_2026-12-31.md)

## 推荐继续阅读

- [ReTrace HTML 全文（arXiv:2610.15814v3，§3–4 与 Appendix A–C）](https://arxiv.org/html/2610.15814v3)
- [Harness VLA 论文与实验（arXiv:2607.08448v3）](https://arxiv.org/abs/2607.08448v3)
