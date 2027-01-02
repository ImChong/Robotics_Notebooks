---
type: entity
tags:
- curated-index
- physical-ai
- awesome-physical-ai
- paper
- agentic-robotics
- multimodal-memory
- alibaba
- amap-cvlab
status: complete
updated: 2027-01-02
arxiv: '2607.10350'
venue: arXiv 2026
summary: 'ABot-AgentOS（arXiv:2607.10350，高德地图 AMAP CV Lab）提出面向物理机器人的通用智能体操作系统：以 Agent Harness 分离场景规划、技能执行与多阶段核验，以类型化可溯源多模态图记忆与跨分割门控自进化资产（evo-assets）支撑长期持续学习，配套推出 EmbodiedWorldBench 长程具身基准与沙盒小模型 SFT/RL+Meta-Judge 蒸馏管线；当前核心系统及项目页未开源。'
related:
- ./alibaba.md
- ./paper-abot-n1.md
- ./paper-abot-m05-mobile-manipulation-wam.md
- ./awesome-physical-ai-natnew.md
- ./awesome-physical-ai-aichr.md
- ../overview/awesome-physical-ai-technology-map.md
- ../comparisons/awesome-physical-ai-curated-lists.md
- ../methods/robot-agent-harness.md
- ../methods/agent-planning-feedback.md
- ../methods/vla.md
- ../concepts/sim2real.md
sources:
- ../../sources/papers/pai_awesome_2607_10350_abot-agentos.md
- ../../sources/repos/awesome-physical-ai-union-catalog.md
- ../../sources/repos/awesome-physical-ai-natnew.md
- ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/papers/pai_awesome_2607_10350_abot-agentos.md
institutions:
- alibaba
project_id: abot-agentos
authors:
  - "Jiayi Tian"
  - "Shiao Liu"
  - "Yuting Xu"
  - "Jia Lu"
  - "Zihao Guan"
  - "Honglin Han"
  - "Di Yang"
  - "Minqi Gu"
  - "Yifei Qian"
  - "Tianlin Zhang"
  - "Yanqing Zhu"
  - "Zeqian Ye"
  - "Menglin Yang"
  - "Fei Wang"
  - "Xu Hu"
  - "Xiuxian Li"
  - "Wei Zhang"
  - "Shihui Su"
  - "Yiyan Ji"
  - "Jingbo Wang"
  - "Ziteng Feng"
  - "Jiaheng Liu"
  - "Zhaoxiang Zhang"
  - "Xiaolong Wu"
  - "Zixiao Tang"
  - "Zhining Gu"
  - "Yang Cai"
  - "Linbo Zheng"
  - "Jingjing Ma"
  - "Mingyang Yin"
  - "Zedong Chu"
  - "Wenbin Tang"
  - "Mu Xu"
---

# ABot-AgentOS: A General Robotic Agent OS with Lifelong Multi-modal Memory

**ABot-AgentOS** 是阿里巴巴高德地图视觉实验室（AMAP CV Lab）提出的面向通用机器人的**审议式智能体操作系统（Robotic Agent OS）**架构与多模态终身记忆系统（arXiv:2607.10350），在基础 VLM/VLA 策略层之上补齐长时程规划编排、执行核验与可溯源记忆自进化能力。

> 署名核对（2027-01-02）：[arXiv:2607.10350v3 作者元数据](https://arxiv.org/abs/2607.10350v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

通过解耦规划—上下文—技能调用—验证的模块化 **Agent Harness**、可溯源有向图结构的 **Lifelong Multi-modal Memory** 与后验失败诊断门槛验证的 **Self-Evolution** 演化资产，把冻结或微调后的基础 VLM/VLA 模型连接成能在长程动态物理世界中记忆、纠错、边云协同与持续改进的具身智能体运行系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| Agent Harness | Modular Agent Execution Harness | 隔离推理、上下文管理、技能调用、核验与边云路由的控制外壳 |
| Evo-Assets | Evolved Pipeline Assets | 由历史分割失败轨迹诊断、编译并经门控晋升到后续分割的记忆规则/偏好资产 |
| EM-EQA | Episodic Memory Embodied QA | OpenEQA 中基于情景历史帧与场景图记忆的具身问答协议 |
| NPC | Non-Player Character | EmbodiedWorldBench 户外/混合场景中的动态交互行人或社会智能体 |
| Meta-Judge | Two-level Judge Validation | 用于抑制小模型沙盒 RL 训练中 LLM-as-a-Judge 奖励作弊的二阶评审 |

## 为什么重要

1. **填补大模型策略（VLA）到长程实体落地的“智能体系统层”缺失：** 绝大多数 VLA 仅解决数秒级的动作块生成；ABot-AgentOS 示范如何围绕底层的导航/操作执行器（如高德自有 [ABot-N1](./paper-abot-n1.md) / [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md)）构建带执行回执与多阶段校验的系统外壳。
2. **提出防泄露、可复用的记忆自进化评估协议：** 在 LoCoMo、OpenEQA、Mem-Gallery、NExT-QA、EgoLife 五大长记忆/视频/具身问答基准上严守时间顺序切分 `D_1, ..., D_T`——只有前面分割彻底评测完毕后才会经 `Diagnose → Propose → Compile → Gate` 抽取写作规则、证据选择偏好、帧选择或时序归一化资产 `A_{≤t}`，彻底杜绝当期标签泄露。
3. **打通强云端前沿智能体向端侧小模型迁移的沙盒蒸馏路线：** 先用语义文本沙盒收集教师轨迹 SFT，再借在线交互探索 RL + LLM-as-a-Judge + Meta-Judge 验证优化，兼顾真机边端算力约束与长程工具使用能力。

## 核心原理与机制

### 1. 模块化 Agent Harness 与边云路由（§2.2）

- **场景条件任务规划（Scene-Conditioned Task Planning）：** 读取用户目标、当前感知与记忆检索证据，动态维护层级子目标队列并规划下一次工具或技能调用。
- **Skill Runner 与多阶段校验：** 统一封装移动、导航、抓取、查询等具身技能为带结构化反馈回执的工具，引入动作前置条件检查、过程中监测与**完成态多阶段 Verification**（避免模型误报任务完成）。
- **边云协同路由与内存管理：** 根据任务难度、隐私限制与延迟预算在端侧小模型与云端强 VLM 之间动态调度计算与记忆同步。

### 2. 类型化图记忆与无泄露终身自进化（§2.3）

- **有向溯源图（Source-Grounded Graph）：** Memory Writer 将多轮对话、图片、视频帧、时间戳、位置、实体身份线与空间交互关系写入带严格来源出处节点的图存储中。
- **混合检索（Hybrid Graph Retriever）：** 先结合向量语义相似度、词法匹配与元数据/节点类型筛选种子节点，再沿事件、帧、地点、参与者、时空关系等边扩展紧邻证据子图并压缩序列交由 Answerer 作答。
- **失败驱动自进化（Eq. 12–14）：** 评测结束后对错误追踪运行 `Gate(Compile(Propose(Diagnose(T_t))))` 生成并检验结构化演化规则（如时间归一化规范、冲突消解规则），经交叉校验无退化后方写入下一阶段可用的 `evo-assets`。

### 3. EmbodiedWorldBench 与小模型沙盒对齐（§3–§4）

- **EmbodiedWorldBench：** 整合真实地理建筑语义信息与高保真环境，构建涵盖室内、室外与混合穿行、动态突发事件及 NPC 社会交互的可执行长程基准，使用确定性进度与状态判分规则评估规划与记忆闭环。
- **沙盒蒸馏与 Meta-Judge：** 构建语义文本状态沙盒合成长程交互环境与任务，先从教师轨蒸馏 SFT，再用组群在线探索 RL + 过程/结果 LLM 裁判加速；为防裁判被模型刷分，设计 Meta-Judge 对奖赏判定做二次审计。

## 项目流程图

```mermaid
flowchart TB
  Sens["多模态实时输入 (RGB / 视频帧 / 对话 / 时间戳)"] --> MemW["Memory Writer 写入可溯源类型化多模态图谱 G_t"]
  Goal["高层任务指令 + EmbodiedWorld 环境反馈"] --> Harness["Agent Harness: 场景规划 + 边云协同路由"]
  MemW --> Retr["Hybrid Graph Retriever (语义 + 词法 + 图扩展)"]
  Retr --> Harness
  Harness --> Skill["Skill Runner 调用具身/导航/操作执行器"]
  Skill --> Verify["多阶段执行与终态 Verification (回流反馈)"]
  Verify -->|"任务结束后按分割诊断"| Evo["Lifelong Self-Evolution: Diagnose → Propose → Compile → Gate"]
  Evo -->|"仅面向后续任务发布 evo-assets"| MemW
```

## 源码运行时序图

**不适用。** 经 2026-12-11 实地核查，论文 `arXiv:2607.10350` 页首所给项目地址 `https://amap-cvlab.github.io/ABot-AgentOS` 返回 HTTP 404，`amap-cvlab` GitHub 组织下亦无公开仓库。论文 §1 与 §6 明确说明系统涉及企业真实业务部署部分当前保持私有，而 `EmbodiedWorldBench` 计划作为后续工作另行开源，因此当前无法提供基于可运行源码入口的实测时序图。

## 评测与实验证据

### 1. 五项长程记忆与多模态具身问答基准（Table 2–6，Static 基线 vs Self-evo）

| 基准 | 核心考察能力 | 底层模型配对 | Static 表现 | 对照基线 / Self-evo 增益 |
|---|---|---|---|---|
| **LoCoMo** | 超长跨会话对话记忆 | Qwen3.6-Plus | **87.5** Overall | 超 Mem0（85.6）1.9 分，逼近人类 87.9；+Self-evo **再升 +1.2** |
| **OpenEQA（EM-EQA）** | 室内三维情景具身问答 | GPT-5.4 | **59.2**（8 帧）/ **59.9**（24 帧）；ScanNet 62.8 | 优于 GraphPad 55.3 / 3D-Mem 57.2 / GaussExplorer 57.8；+Self-evo **+1.2** |
| **Mem-Gallery** | 视听—文本依赖与冲突消解 | Qwen3.6-Plus | **88.6** Overall（CD 97.5 / AR 100.0） | 高于 MemGPT 87.6、UniversalRAG 84.7；+Self-evo **+0.4** |
| **NExT-QA** | 视频时序、因果与描述推理 | Qwen3.6-Plus | **76.5** Acc@All（Acc@C 77.9） | 超 GraphVideoAgent（73.3）3.2 分；+Self-evo **+4.1**（最大增益） |
| **EgoLifeQA** | 第一视角日常长视频 QA | Qwen3.5-Flash | **65.4%** Avg（1FPS 仅检索 **1** 帧） | 超 EGAgent-Gemini2.5 Pro（57.5%，用 50 帧）；+Self-evo 达 **66.2%** |

### 2. EmbodiedWorldBench 与小模型蒸馏验证（§5.1）

- 在 EmbodiedWorldBench 子集上的先导消融表明：启用完整层级规划调度、任务记忆模块、技能结构化反馈与任务结束独立核验（finish-time verification），相较缺少上述模块的消融版本显著提高长时程组合任务完成度，但论文指出**完整全量基准评测仍待后续报告与开放**。

## 与其他工作的对比

- **对比专用长程记忆与检索基线**：在相同底层模型配对下，ABot-AgentOS（Static）在 LoCoMo（**87.5** vs Mem0 85.6）、OpenEQA（**59.9** vs GaussExplorer 57.8 / 3D-Mem 57.2 / GraphPad 55.3）、Mem-Gallery（**88.6** vs MemGPT 87.6 / UniversalRAG 84.7）、NExT-QA（**76.5** vs GraphVideoAgent 73.3）与 EgoLifeQA（1FPS 仅检索 1 帧达 **65.4%** vs EGAgent-Gemini2.5 Pro 用 50 帧达 57.5%）上均优于对照基线，叠加 Self-evo 后继续提升 **+0.4 至 +4.1**。
- **对比无完整编排的消融版本**：在 EmbodiedWorldBench 子集上，启用层级规划、任务记忆、技能结构化反馈与结束核验显著提升长时程组合任务完成度（全量基准仍待后续报告）。

## 工程实践与开源状态

- **开放边界（当前未开源）：** 代码、图记忆中间件、Agent Harness 编排实现、沙盒 RL 训练脚本文档与 `EmbodiedWorldBench` 数据环境目前均未公开。
- **架构可借鉴范式：** 在工程自研具身 Agent 栈时，可借鉴其两项经跨基准实证有效的设计——① 图记忆节点显式保存观测时间戳、来源帧指针与冲突边而非纯文本摘录；② 用离线阶段后反馈提取静态配置规则/检索偏好（`evo-assets`）取代在线频繁改动基座策略权重。

## 局限与风险

1. **缺乏可复现开源实现：** 目前仅有技术报告（arXiv:2607.10350），所报告项目页 404，尚无法独立验证边云协同协议开销与 EmbodiedWorldBench 运行细节。
2. **真机物理大规模闭环尚缺系统性实测（§6 原文自述）：** 5.2 节的高分重点集中在多模态对话与视频/EM-EQA 基准；作者坦承在真实物理世界中伴随感知噪声、作动器误差、网络抖动及安全边界下的真机大规模验证仍待开展，小模型训练亦需从纯文本沙盒跨向多模态视觉环境。
3. **记忆依赖强 LLM 写入与结构化追踪：** 静态图记忆Writer高度依赖强闭源或大参数 MLLM（如 Qwen3.6-Plus / GPT-5.4）生成准确实体与关系三元组，小端侧模型写入质量与延迟仍有瓶颈。

## 结论

ABot-AgentOS 是高德 CV Lab 把具身基础模型（导航/操作策略）提升到“可长期运行、有记忆、会审计的智能体操作系统”的蓝图报告，在五大权威记忆基准上凭借有向可溯源图谱与严格的防泄露后验演化规则取得全面领先。

- **定位认知：** 把 ABot-AgentOS 视为高德 [ABot-N1](./paper-abot-n1.md) 等底层执行器之上的**系统编排与记忆规划架构设计指南**，而非现成可直接部署的机器人控制策略。
- **自进化协议落地参考：** 自建长记忆评测或在线反馈闭环时，严守论文“当前分割禁写/禁学自身标签、经门控验证后仅赋能后续回合”的四步准则。
- **持续跟踪事项：** 当前仓库与基准尚未公开，后续若需要复现长程系统可关注 [RynnUnify](./paper-rynnunify.md) 的公开 BCPO + VisualPlan 栈，或等待高德发布 `EmbodiedWorldBench`。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发全景
- [ABot-N1](./paper-abot-n1.md) — 高德同团队通用具身导航策略执行层参考
- [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md) — 高德同团队移动操作世界动作模型参考
- [Awesome Physical AI（natnew）](./awesome-physical-ai-natnew.md) · [（aichr）](./awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) · [清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md) · [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [VLA](../methods/vla.md) · [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [ABot-AgentOS 论文归档](../../sources/papers/pai_awesome_2607_10350_abot-agentos.md) — `arXiv:2607.10350` 全文阅读及项目页 404 / 未开源核验
- [Awesome Physical AI 并集目录](../../sources/repos/awesome-physical-ai-union-catalog.md) · [natnew](../../sources/repos/awesome-physical-ai-natnew.md) · [aichr](../../sources/repos/awesome-physical-ai-aichr.md)
- 官方论文入口：[arXiv:2607.10350](https://arxiv.org/abs/2607.10350) · [arXiv HTML](https://arxiv.org/html/2607.10350v1)

## 推荐继续阅读

- [arXiv:2607.10350 原文 §2–§5](https://arxiv.org/pdf/2607.10350) — 深入查看多模态图记忆节点 Edge schema、EmbodiedWorldBench 评分规则及 Meta-Judge 抗刷分设计
- [机器人智能体执行框架](../methods/robot-agent-harness.md) — 横向对比行业内主流 Embodied Agent Harness 模块划分
