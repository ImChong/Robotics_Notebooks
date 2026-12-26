---
type: entity
project_id: litchi-world-multiscale-agentic-simulator
arxiv: "2612.38163"
project: https://www.litchibot.com/world
code: https://github.com/Litchi-AI/LitchiCore
original_url: https://www.litchibot.com/blogs/litchiworld.pdf
institutions: [litchi-ai]
tags: [paper, litchi-ai, simulation, physical-ai, real2sim, sim2real, agent-harness, dexterous-manipulation]
status: complete
updated: 2026-12-25
summary: "Litchi World 以 Warp/Newton 兼容的共享 LitchiCore 支撑 Pangea、Agora、Forge 三尺度仿真，编程智能体扩写可复用物理求解器，领域专家反馈与真实测量校准，并用冻结策略的留出硬件试验做更严格检验。75项任务三批新求解器需求68%→32%→24%，初期真机30/30、19/20、8/10；核心源码尚未发布。"
original:
  - ../../sources/papers/litchi_world_arxiv_2612_38163.md
sources:
  - ../../sources/papers/litchi_world_arxiv_2612_38163.md
  - ../../sources/sites/litchi-world.md
  - ../../sources/repos/litchi-ai-litchicore.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-agent-harness.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-simulation-scene-generation.md
  - ./newton-physics.md
  - ./nvidia-warp.md
  - ./paper-robobuilder-agentic-co-design.md
  - ./paper-real2worlds2real.md
---

# Litchi World：多尺度智能体物理仿真（Litchi: A Multiscale Agentic Simulator for Physical AI）

[官方白皮书](https://www.litchibot.com/blogs/litchiworld.pdf) · [arXiv:2612.38163v1](https://arxiv.org/abs/2612.38163v1) · [项目页](https://www.litchibot.com/world) · [GitHub（占位）](https://github.com/Litchi-AI/LitchiCore)

## 一句话定义

Litchi World 是厘清智能提出的面向 Physical AI 的多尺度仿真体系：按任务所需的空间分辨率与控制节拍分配物理计算，并让编程 Agent 辅助人类专家为现有引擎添加、校准和复用可显式检验的物理机制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RL | Reinforcement Learning | LitchiMimic 中训练策略的一类方法 |
| RLHF | Reinforcement Learning from Human Feedback | 文中类比借人反馈校正物理模型，并不是直接训练奖励模型 |
| S2/S1/S0 | System 2 / System 1 / System 0 | 慢推理、技能控制、快速接触控制的松散对应 |
| DR | Domain Randomization | 对校准后仍不确定的物性和噪声做扰动 |
| Real2Sim2Real | Real-to-Simulation-to-Real | 测量校准、仿真训练、冻结硬件验收反馈闭环 |

## 为什么重要

缺失破裂、局部滑动、材料随剪切速率变化等机制时，增加仿真训练回合并不能消除模型族的根本误差。作者把 Agent 的编辑范围从任务、奖励、资产或已有参数扩展到**物理模型代码**，把复杂场景划成需要不同保真度的层。显式求解器既可跨任务复用，又有机会定位错误来源。

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 机构 | 厘清智能（Litchi AI Team） |
| 作者 | Wanqi Zhong 等 25 人，末位 Yiming Li |
| 版本 | 2026-12 白皮书 Version 1；2026-12-23 arXiv v1，均为14页 |
| 基础 | Warp、Newton 兼容；Pangea 第一版用 Blender 组织场景 |
| 开源状态 | LitchiCore 仓库公开但三核心目录为空占位；无可下载求解器、训练、策略权重 |
| 研究证据 | 作者报告的75项机制复用任务，以及3项独立任务的冻结策略留出真机试验 |

## 核心原理

### 1. 计算预算按空间、时间和控制频率分配

| 仿真层 | 场景 / 物理 | 时间尺度与决策节拍（概念量级） | 主要任务 |
| --- | --- | --- | --- |
| Pangea，近似 S2 | 米至千米，运动学、碰撞、门、电梯等 | 分钟至小时，几 Hz 决策 | 目标搜索、导航、空间记忆、问答 |
| Agora，近似 S1 | 厘米至数十米，远景外观、可达物体碰撞/物性、密集交互物体精调几何/质量/摩擦 | 毫秒级步进，秒至分钟任务，约百 Hz 运动技能 | 商场、机场、医院等移动操作 |
| Forge，近似 S0 | 亚毫米至工作台，接触、柔顺、撕裂、流体等 | 亚毫秒步进，秒级任务，kHz 级接触控制 | 灵巧手及工具、削切、柔性材料 |

白皮书 §4、表1 的 7–10 Hz、120–200 Hz、1 kHz 来自具身系统的引用与类比；物理步进通常比策略更新快 5–10 倍是作者经验规则。它们不是本项目实测部署 cadence，也不是用户硬件 PD、通信环频率。每一层仍可运行完整控制栈，层间技能/行为上移是架构设计，不是已证实的跨尺度实时执行。

### 2. LitchiCore 共享三组件与任务契约

- **LitchiSim**：按照 Eulerian 场与 Lagrangian 物质的交互组织求解器；可增添各向异性裂纹、滑移摩擦、随速率变化的刚度等机制。
- **LitchiMimic**：以机器人观测和命令契约构造向量化训练环境，支持基于模型/无模型强化学习。
- **LitchiHarness**：保存任务定义、场景、测量校准、训练、验收、导出的版本与操作证据。

论文式 (1) 定义共享接口（非固定张量长度）：

$$
h_t=\Phi(o_{0:t},u_{0:t-1}),\quad a_t\sim\pi(\cdot\mid h_t),\quad u_t=G(a_t,u_{t-1}).
$$

观测历史和先前设备命令进入历史表示，策略给出动作，再由命令转换层产生设备控制。初态、传感通道、动作、奖励和终止条件进入任务契约；不同本体的具体通道、单位和维数仍须核对。

式 (2) 给出在候选物理模型族内的参数辨识：

$$
\hat{\theta}\in\arg\min_{\theta\in\Theta}\frac12\Vert\hat y(\theta)-y\Vert_W^2.
$$

重放已记录的命令，比较预测读数与实测读数；可微路径用梯度，不可微路径可受限搜索。误差说明哪里对不上，但不能自动证明遗漏了哪条物理规律；专家的评级量表、批评和示范提出机制候选。无法辨识的参数保留记录的先验。

### 3. 三个相互嵌套的优化环

```mermaid
flowchart TD
    A["真实任务示范、视觉/触力/测量"] --> B["定义任务契约、选择尺度与模型族"]
    B --> C["Agent 组装场景或新增求解机制"]
    C --> D["录制命令重放、拟合传感器残差"]
    D --> E{"专家核对物理行为"}
    E -->|不符合| C
    E -->|通过| F["版本化求解器入共享库"]
    F --> G["固定仿真中的策略优化"]
    G -->|训练反馈| G
    G --> H["冻结策略，独立真机留出试验"]
    H --> I["留出结果记录，不改写验收标准"]
    I --> J["未来轮次建立新校准证据"]
    J --> B
    K["外环：更新奖励、算法、流程"] --> B
    F --> L["Pangea / Agora / Forge 复用"]
```

图为白皮书图3、4的概念归纳。中环仿真器、内环策略、外环训练开发配方可以调整；人反馈记录、测量数据与留出测试须固定，后续轮次新校准不能回头把此前测试当未见样本。**Decision-level** 人工判断行为类型/策略选择是否符合物理直觉，**control-level** 独立真机试验检验时间、力和滑移阈值等量值；前者不能代替后者。

## 工程实践

- **从机制而不是任务复制开始。** 先定义影响成功的物理相互作用、传感方式、可辨识参数；例如包装薄膜撕开和纸张提起都可以复用薄膜空气阻力模型，而具体厚度、断裂参数仍需新校准。
- **观测/动作契约先验收。** 固定关节顺序、帧、坐标系、量纲、历史长短、命令到反馈延迟；分别记录仿真步长、策略周期和硬件采样。上层导航与灵巧操作切换时，不应从概念频率推断代码接口。
- **实机与仿真分离。** 在设备允许的受控任务上建立独立留出组，冻结策略和评测规则；记录每一轮参数、未通过原因，保留可恢复版本。以上为本库工程建议，不是已运行 Litchi 的记录。

### 源码运行时序图

**不适用（核心尚未开源）。** 官方仓库固定提交 [134e96e](https://github.com/Litchi-AI/LitchiCore/tree/134e96ef778493974f64988050ba9e062bcb57ac) 中 LitchiSim、LitchiMimic、LitchiHarness 都是空占位，README 标为 Coming soon。唯一公开站点逻辑按 URL hash 切换展示视频，非求解、训练或部署；网站简化布料交互预览也非完整物理后端。

## 三批任务的求解器复用对比（§6，图10a）

| 接入顺序 | 新 solver 任务 | 直接复用任务 |
| --- | ---: | ---: |
| 1–25 | 17/25（68%） | 8/25 |
| 26–50 | 8/25（32%） | 17/25 |
| 51–75 | 6/25（24%） | 19/25 |
| 合计 | 31/75 | 44/75 |

这里计数的是每项任务是否至少增加一个求解器，不是31个独立求解器或76%的任务成功率；最后一组复用19/25=76%。Cohesive damage 被8任务复用，Hagen–Poiseuille flow 6项、fiber-network forces 5项；7个相关任务的开发耗时对照仅快5.2%，不能外推所有任务开发速度。任务顺序由研究者及 Agent 提出，并非随机受控实验。

## 留出真机实验与评测（§6，图10、§8）

| 条件 | 作者报告成功 |
| --- | --- |
| 手内持续旋转柠檬30秒 | 30/30 |
| 黄瓜削皮 | 19/20 |
| 药盒条码扫描 | 8/10 |

匹配条件下用仿真训练、冻结策略，留出试验未用于参数校准及策略选择。白皮书将视觉、触觉、本体感知与不确定参数域随机化列为经验；未逐项给具体策略 I/O、网络、训练预算、完整真机时序及失败标准/记录。因此无法从 30/30 推断系统对未见材料或本体普遍鲁棒，也不宜混合不同任务得出平台总体成功率。

### 场景演示

Forge 24样例分六类接触；Agora 15项 storyboard、5类场景，Pangea 8城（5大洲），纽约169.5m 路线及迪拜4种本体为仿真画面。图10列 Wuji、Sharpa、Tianji、AgiBot、RoboParty 等形态，但不等于所有硬件都通过三项留出试验。The Litchi Run 的城市至指尖连续任务仍是未来目标。

## 结论

Litchi 的价值是把**物理机制及其验证证据变成可积累的基础设施**，而不只是增加可渲染场景。

- 任务跨度越大越应按交互所需保真度分配物理计算，不必全场景求解细接触。
- 参数校准与扩展模型族是两种不同工作；残差小不等于机制正确。
- 把可复用求解器纳入有版本的库，并通过冻结验收防止代理优化错误标准。
- 75任务显示复用潜力、但7项任务对照仅5.2%开发时间改善，真机仅三项早期验证。
- 开源路线依次为 Core、Forge、Agora、Pangea；还不能直接下载并复现论文实验。

## 局限与风险

- 公开代码、策略与数据不足以独立复现；没有完整运行 I/O 张量维度、真实控制频率、逐次日志或实验配置。
- 人类 decision-level 主观验证不代表真实物理量已准确；硬件独立验证覆盖当前很小的任务集合。
- 跨尺度共享任务契约尚无完整长时程真机成功率或多本体对照结果。概念性 S2/S1/S0 对应不是特定机器人硬件实测。
- 新机制需求指标按开发顺序统计，任务选择和难度可能影响复用率；不应解读为因果规模定律。
- 文中引用的另一个 LitchiCore 技术报告 [93] 仍 under review，未找到可公开完整内容；详细实现需后续逐项核验。

## 关联页面

- [机器人仿真环境集成](../methods/robot-simulation-integration.md) — 共享接口与仿真/硬件验收。
- [Robot Agent Harness](../methods/robot-agent-harness.md) — 编程 Agent 的操作、证据及安全边界。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md) — 冻结策略验证。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md) — 场景资产与物理机制的区别。
- [Newton](newton-physics.md) · [NVIDIA Warp](nvidia-warp.md) — 基础引擎和 GPU 求解器工具。
- [RoboBuilder](paper-robobuilder-agentic-co-design.md) — 真机失败视频引导仿真/设计修改。
- [Real2Worlds2Real](paper-real2worlds2real.md) — 验证过的建景技能复用，与物理机制库复用对照。
- [Real2Sim 纵深 Stage 4](../../roadmap/depth-real2sim.md) · [RSI 纵深 Stage 4](../../roadmap/depth-rsi.md) — 任务闭环与 harness 进化案例，并非模型权重级自进化。

## 参考来源

- [官方白皮书和 arXiv 全文核对](../../sources/papers/litchi_world_arxiv_2612_38163.md)
- [官方项目发布与演示](../../sources/sites/litchi-world.md)
- [固定仓库源码状态](../../sources/repos/litchi-ai-litchicore.md)

## 推荐继续阅读

- [Newton 官方仓库](https://github.com/newton-physics/newton)
- [LitchiCore 官方仓库及开放计划](https://github.com/Litchi-AI/LitchiCore)
