# [2026-10-08] ingest | sources/blogs/boston_dynamics_robot_hands_modern_ai_real_work.md — 收录 Atlas 灵巧手设计

- 意图：整理 Boston Dynamics 官方博客中 Atlas 13-DoF 手的机构、仿真和 sim-to-real 设计。
- 开源核查：该文未列手部 CAD、仿真资产、训练代码或数据集；仅记录本文未提供复现材料。
- 关键页：[Boston Dynamics Atlas 13-DoF 灵巧手](../wiki/entities/boston-dynamics-atlas-13dof-hand.md)；[Boston Dynamics](../wiki/entities/boston-dynamics.md)。

# [2026-10-08] ingest | LegoFlow — agent-native SWE 数据工程流水线

- 意图：将 LegoFlow 项目博客、Apache-2.0 代码仓库与公开 LegoFlow-SWE 任务/轨迹数据归档到一个项目实体节点。
- 开源核查：代码已开源；HF 数据可访问，dataset card 独立许可证未明确核实。
- 关键页：[LegoFlow](../wiki/entities/legoflow.md)；[AI Agent 评测](../wiki/concepts/ai-agent-evaluation.md)。

# ingest McByte++

**意图：** 收录截图中 Inria STARS 的 McByte++ 体育视频长时多目标跟踪项目。

**开源结论：** 官方 McBytePlusPlus 仓库已公开并声明 Apache-2.0；论文为 arXiv:2608.15688。节点记录在线 Re-ID、轻量掩码传播与条件相机运动补偿，同时注明掩码实现需一次载入全部帧，官方 FPS 不含检测耗时。

**关键页：** [McByte++ 实体页](../wiki/entities/mcbyte-plus-plus.md)；与 [Roboflow Sports](../wiki/entities/roboflow-sports.md) 互链以区分专用跟踪器和一般体育 CV 工具。

# 2026-10-08 — HarnessPAI

- **操作：** 更新已有项目/论文节点（不新建重复实体），修订论文与仓库来源归档，新增官方项目页来源归档。
- **来源：** arXiv:2609.29166；Darwin Agent Team 项目页；Darwin-Agent/HarnessPAI README。
- **关键更正：** 旧条目称“已开源”；官方 README 截至 2026-10-08 明确研究代码尚未公开，安装与复现说明未提供。GitHub 仓库目前是论文/项目页配套仓库。
- **内容：** 补充作者机构、双时间尺度方法、评测口径与跨论文基线边界；将论文方法流程与代码运行时序图区分。
- **目标节点：** [HarnessPAI](../wiki/entities/paper-harnesspai.md)
- **来源归档：** [论文](../sources/papers/harnesspai_arxiv_2609_29166.md)、[代码仓库](../sources/repos/harnesspai.md)、[项目页](../sources/sites/harnesspai.md)

# Ingest 日志片段

- **日期：** 2026-10-09
- **意图：** 根据截图入库 Emil Kowalski 的设计工程 Agent Skills。
- **开源结论：** 上游公开仓库与 MIT License 已核查；本次归档固定到 2026-10-02 的 README/commit 快照。
- **关键页：** `wiki/entities/emil-kowalski-skills.md`；补充 Agent Skills 发现页的反向链接。

# Ingest 日志片段

- **日期：** 2026-10-09
- **意图：** 根据截图更新 HumanLayer `show-me` Skill 的已有知识节点。
- **开源结论：** `humanlayer/skills` 已有入库节点，本次补入官方博客并刷新 README 技能清单快照，避免重复建实体。
- **关键页：** `wiki/entities/humanlayer-skills.md`；新增博客来源归档。

# Ingest 日志片段

- **日期：** 2026-10-09
- **意图：** 根据截图入库 Microsoft VibeVoice-ASR 与相关开源模型系列。
- **开源结论：** 主仓 MIT；VibeVoice-ASR 模型卡亦标 MIT；权重与代码分开核验。
- **关键页：** `wiki/entities/microsoft-vibevoice.md`；连接到长音频说话人归因转写与人形语音交互。

# Ingest 日志片段

- **日期：** 2026-10-09
- **意图：** 将 rohitg00 的 LLM Wiki v2 Gist 作为 Karpathy LLM Wiki 的扩展来源写回现有方法页。
- **版本/许可：** 页面显示 7 次修订，最近活跃于 2026-10-08；未发现明确许可证，按公开文章/idea file 归档，不标注开源代码。
- **关键页：** 更新 `wiki/references/llm-wiki-karpathy.md`，新增 v2 来源摘录。

---
date: 2026-10-09
op: ingest
---

将 arXiv:2608.30773 纳入软体机器人与接触丰富操作知识脉络，整理其“交互获取信息”的方法主张、循环策略及两阶段 Sim2Real。当前提交资料未提供官方代码入口，页面明确标注复现边界，并与接触丰富操作概念页建立回链。

# HuMBLE ingest

- **日期：** 2026-10-10
- **论文：** [HuMBLE: Human Motion-Driven Behavior Learning for Embodied Locomotion](https://arxiv.org/abs/2610.10489)
- **类型：** arXiv 论文 / 人形机器人 locomotion 方法
- **来源记录：** `sources/papers/humble_arxiv_2610_10489.md`
- **实体页：** `wiki/entities/paper-humble-human-motion-driven-behavior.md`
- **摘要：** 以人体步态 retarget 动捕训练全身参考 teacher，蒸馏为 SE(2) 速度指令 + proprioception 策略，再以参考模仿和目标跟踪双任务 PPO 微调；在 Atlas R1/D1 与 Unitree G1 验证。
- **状态核查：** 论文与补充材料公开；未找到作者公开代码/权重入口。G1 数据被描述为将发布，Atlas 数据因专有属性不公开。
- **交叉链接：** `wiki/tasks/humanoid-locomotion.md`、`wiki/overview/humanoid-amp-motion-prior-survey.md`

# [2026-10-10] ingest | TEMPO 动态操作

- **意图：** 归档 arXiv:2609.16864、项目页与官方源码，将这项以时间上下文提升动态操作 VLA 的工作接入知识图谱。
- **开源结论：** 官方代码仓库提供数据预处理、微调和服务入口；README 仍将训练数据、检查点与 YAM 部署列为 TODO，论文发布的 TEMPO-Bench 下载入口尚未从 README 核实。
- **关键节点：** 独立记录 TEMPO 动态操作论文实体，链接 VLA 与 Manipulation；明确与另一篇同名 TEMPO（arXiv:2608.07314）区分。

- **操作：** ingest
- **意图：** 收录人类数据驱动人形控制与动作保真机器人世界模型，并核对相关项目的代码/数据开放状态。
- **开源结论：** VioLA 论文承诺后续发布代码与 checkpoint，尚未核实可访问入口；DreamTrue 官方仓库已开放 calibration、wmvideo、reward 组件及部分数据，完整数据待发布。SGS（arXiv:2610.12465）已在 main 有完整实体，本次复用既有节点、不重复建页。
- **关键知识节点：** VioLA 人形控制实体、DreamTrue 世界模型实体；补入 VLA、人形 locomotion、WAM、manipulation 的关联入口。
- **日期：** 2026-10-11

- **操作：** ingest（既有实体增量更新）
- **意图：** 根据 NVIDIA Long-WAM 项目页新增的 RoboCasa365 agent 组合与真机结果更新来源归档和既有论文实体。
- **更新：** 记录 GPT-6 Astra + Long-WAM 的 50-task RoboCasa365 结果，并补充 G1 移动杯抓取、YAM 长时任务报告；明确组合系统与 Long-WAM 单体结果的归属边界。
- **去重：** Long-WAM 已有 canonical 节点，本次不新建实体。
- **日期：** 2026-10-11

# 2026-10-11 ingest

接入 MemCompiler，归档论文、项目页和官方代码入口，提炼逐步状态条件编译、Brief State 与 Soft-Mem 双通道方法，并与现有具身记忆/部署期适应节点互链。论文称代码与数据可用；README 有 ALFWorld、ScienceWorld 运行入口，复现仍依赖外部环境数据、模型/API 配置。Zetta 与 Zeva 的 arXiv 节点已存在主库，未重复创建。

---
op: ingest
date: 2026-10-11
---
RoboDuet（RA-L 2025，arXiv:2403.17367）新增独立项目实体并归档论文、项目页、训练实现和真机部署代码；训练与部署仓库均开放，后者覆盖 Go1/Go2 + ARX5。

# 2026-10-12 — Ingest Draft

- 新增 [Draft 项目实体](../wiki/entities/paper-draft-parametric-robot-design.md)：记录参数规格到 MJCF 的编译链、数据拟合与 twin 验证、统一 RL 课程实验、开源代码入口和适用边界。
- 新增论文摘录与源码归档：[论文](../sources/papers/draft_arxiv_2609_38405.md)、[官方仓库](../sources/repos/draft.md)。
- 与 MuJoCo/MJCF 及自动形态搜索路线建立交叉引用。
- Wiki Lint 暴露一篇超过 180 天未复核的 RL 方法对比页；复核并修正其绝对化比较及不可横向比较的固定步数示例，使质量检查不被仓库级陈旧提醒阻塞。\n- 未修改 Actions/workflows、catalog、log 汇总或生成文件。

---
date: 2026-10-13
type: ingest
---

- Ingest: **Robotic Servo Tracking of Moving Targets with Dynamic Imitation Constraints** (arXiv:2609.14589; IROS 2026).
- 新增论文实体与来源摘录；补充 Visual Servoing 方法页反向链接及轨迹级动态约束对比。
- 核对 Kinova/RealSense 真机结果、理论假设与代码开放状态；截至入库日未找到官方可运行代码入口。
- 未更新 catalog.md、log.md 或导出文件。

# 2026-10-13 — Ingest VICAR

- 新增 [VICAR 实体](../wiki/entities/paper-vicar-contact-aware-video-imitation.md)：总结视频/场景恢复、接触与速度保持的两阶段重定向、movable-contact generator、PPO 训练、仿真/真机结果与边界。
- 归档 [arXiv 论文](../sources/papers/vicar_arxiv_2610_13079.md)、[官方项目页](../sources/sites/vicar.md) 和 [官方仓库](../sources/repos/vicar.md)。
- 与 VisualMimic、动作重定向流水线、接触丰富操作等知识节点交叉链接。
- 仅新增与更新知识/来源源文件；未改 Actions/workflows 或生成文件。

---
date: 2026-10-13
type: ingest
---

- Ingest: geo-sleuth（Oldcircle/geo-sleuth），开源跨 Agent 照片地理定位 skill。
- 新增 wiki 实体与仓库来源归档；补入 OSIRIS 与 LAYS 节点的反向链接。
- 记录脚本分层、地图/地形/影像候选核验、官方示例的精度边界，以及隐私/用途限制。
- 未修改 catalog.md、log.md 或导出文件；本次仅核读官方仓库文档，未本地运行定位流程。

# 2026-10-13 — SimVLA ingest

- 新增 SimVLA 论文实体与论文、项目主页、代码仓库来源归档。
- 记录 SimAction/SimVQA 预训练、SimDeploy rollout 后训练、数据规模与真机零样本评测。
- 明确公开仓库边界：仿真/数据工作流可用，训练 recipe、SimDeploy 训练适配器与 checkpoint 未包含。
- 关联 VLA、manipulation、loco-manipulation 导航。

- **操作：** ingest
- **说明：** 归档 Axis Robotics Platform 官方技术报告，补充既有 Axis Robotics 实体的跨仿真器数据链路、LIBERO 轨迹清洗验证和部分开源边界。

- **操作：** ingest
- **说明：** 入库 WING（arXiv:2610.03607），整理交互中心潜动作、低频 DCT 引导、仿真/真机评测和代码待发布状态，并关联 WAM 知识页。

# InternW0-Δ 入库记录

- 日期：2026-10-13
- 唯一实体：`wiki/entities/paper-internw0-delta.md`（沿用已有实体，未重复建节点）
- 一手来源：arXiv:2609.31394v1、官方项目页、官方 GitHub 仓库。
- 本次更新：重写浅层旧条目，补方法结构、训练期未来监督与推理边界、数据口径、仿真和真机结果、开源状态、限制及 Mermaid 训练/推理图；新增论文/项目页/仓库归档；连接 WAM 概念页。
- 状态校正：官方代码仓已发布训练、评测和部署代码（MIT）；权重仍未见发布并标记 forthcoming；处理数据受原始来源许可制约。
- 资料核验：2026-10-13。
- 未修改 Actions/工作流配置、生成目录或 catalog/export 文件。

# Ingest: eFlesh

- 日期：2026-10-13
- 新增：[eFlesh](../wiki/entities/eflesh.md)；论文、仓库及项目页来源归档。
- 更新：触觉感知概念页链接该磁性软触觉皮肤。
- 一手来源：<https://arxiv.org/abs/2506.09994>、<https://github.com/notvenky/eFlesh>、<https://e-flesh.com/>。

# Ingest: Motion2MixamoRig

- 日期：2026-10-13
- 新增：[Motion2MixamoRig](../wiki/entities/motion2mixamorig.md)；[来源归档](../sources/repos/motion2mixamorig.md)
- 更新：GVHMR 实体关联该视频/照片到 Mixamo 的工程化下游。
- 一手来源：<https://github.com/MaxLiu22/Motion2MixamoRig>；上游模型信息见 <https://github.com/zju3dv/GVHMR>。

# Ingest: EGalahad sim2real stack and leaderboard

- 日期：2026-10-13
- 新增：sim2real deployment/runtime 与 Motion Tracking Leaderboard 总览；补齐 SONIC 与 GRIT v0.0.1 项目实体。
- 映射：15 个 leaderboard policy rows → 10 个唯一项目家族节点。版本变体共用项目实体，不重复建页。
- 更新：Sim2Real 概念页及排行榜涉及的既有项目实体添加交叉链接。
- 一手来源：<https://github.com/EGalahad/sim2real>、<https://egalahad.github.io/sim2real/>、<https://egalahad.github.io/sim2real/leaderboard/>、<https://nvlabs.github.io/GEAR-SONIC/>、<https://github.com/mrzuang/GRIT_teleop_deploy>。

# Ingest — Test-Time Compute for Humanoid Behavior Foundation Models

- **日期：** 2026-10-16
- **意图：** 收录 TTCO 论文、官方项目页与运行代码；在 BFM 适应分类中加入测试时命令优化路线。
- **源码核验：** 项目页直链官方 GitHub；主代码 Apache-2.0，SPIDER sampler 保留 CC BY-NC 4.0。代码可运行，但需另外准备 HEFT checkpoint 与 G1 机器人资产；未发现项目专属权重或独立数据集下载页。
- **关键页：** [TTCO 论文实体](../wiki/entities/paper-ttco-test-time-compute-humanoid-bfm.md)；[BFM 概念页](../wiki/concepts/behavior-foundation-model.md)。

2026-10-16 ingest — 归档 UVTA 论文、项目页、MIT 代码与 Hugging Face 数据集；建立跨本体视触觉动作建模实体，并关联触觉感知知识页。

# Ingest: TRACE 跨具身人形控制迁移

- **意图：** 收录 TRACE（arXiv:2610.17999），归纳其将 SONIC 从 Unitree G1 迁移到 H2 的预对齐、动作筛选、蒸馏和低秩强化学习流程。
- **开源结论：** arXiv 指向官方项目页，但本次无法访问；未发现可确认的代码仓库，开放状态记为待核实。
- **关键页面：** [TRACE 实体页](../wiki/entities/paper-trace-cross-embodiment-bfm.md)、[论文来源](../sources/papers/trace_arxiv_2610_17999.md)、[项目页核查](../sources/sites/trace-bfm-project.md)。

---
date: 2026-10-18
op: ingest
---

将 DR-WM 论文与官方项目页归档，并整理到动作后果预测专题。官方项目页目前将代码和数据标为 coming soon，暂无可运行实现。

- 2026-10-19 | ingest | Joshua Bird 的 Low Cost Mocap 项目：确认 MIT 开源仓库含相机处理、ESP32 固件和 3D 文件；补充项目来源与动捕实体页，区分约 20 美元相机系统与约 50 美元无人机成本。

# 2026-10-19 ORA ingest

- **Op：** ingest
- **意图：** 收录 ORA 官方博客及其 robot-use agent harness，沉淀方法、仿真结果与部署边界。
- **开源核查：** 官方仓库已公开，Apache-2.0；主量化结果来自仿真，真机内容为初步演示。
- **关键页：** [ORA wiki 实体](../wiki/entities/ora-open-robot-use-agents.md)；关联更新 [LLM 机器人控制接口](../wiki/concepts/llm-robotics-control-interfaces.md)。

- **2026-10-20** — **ingest**：新增 Embodiment-Aware Inference-Time Search 论文来源与实体页，整理冻结 ReMoGen 的候选搜索、G1 可行性评测及代码核验边界，并关联动作重定向概念页。

# [2026-10-20] ingest | PointZero NeurIPS 2026 状态更新

- **意图：** 复核已收录的 PointZero 官方项目页与代码仓库，补充发表信息并厘清 robot-free 仅指预训练阶段。
- **开源结论：** 官方代码仓库 README 仍标注 Release coming soon；项目页数据集按钮仍为 Coming Soon。
- **关键页：** [paper-pointzero](../wiki/entities/paper-pointzero.md)

---
date: 2026-10-21
op: ingest
---

归档 Viggle JST-2 官方发布与评测资料，新增世界模型实体页，并从 Marble 页面建立交叉链接；记录模型/API 的闭源状态及其与机器人仿真之间尚未验证的边界。

---
date: 2026-10-23
op: ingest
---

收录 huashu-art-motion 编码代理动画 Skill。核对公开仓库 README、SKILL 与许可说明；记录其面向技术解释和传播的用途，以及代码动画不能替代机器人仿真验证的边界。

## 2026-10-24 | ingest

- **意图：** 收录 Datawhale Diy-LLM 中文课程与 Stanford CS336 Language Modeling from Scratch 的课程站、在线/离线阅读和官方讲义仓库入口。
- **开源结论：** 两个项目提供公开课程材料；Diy-LLM 最新 Release 提供 PDF，Stanford 讲义仓库包含可执行 Python 讲座与 PDF。仓库元数据未返回许可证信息，不推断授权条款。
- **关键页：** sources/courses/、sources/repos/、sources/sites/ 下的 Diy-LLM 与 Stanford CS336 归档。

# Ingest: Phoenix-MWA

意图：归档 Anyverse Dynamics 与中科院自动化所强化学习团队的机器人操作项目。
开源结论：官方预训练代码和模型入口已公开；训练数据/权重资源与部分后训练、数据处理和 RTC 部署代码存在额外准备或待发布边界。
关键页：Phoenix 项目页、官方代码仓库与 WAM 知识节点。

# [2026-10-26] ingest

- **意图：** 收录 STAMP 人形动作片段时空对齐与人体动作先验论文。
- **开源结论：** 项目页已核查；页面没有提供可核实的公开代码仓库链接，记录为源码链接未核实。
- **关键页：** `sources/papers/robot_motion_transition_human_motion_prior_arxiv_2610_30817.md`；`wiki/entities/paper-stamp.md`。

# 2026-11-08 ingest｜DINOv3 与世界模型技术谱系

按主论文核对 DINOv3、GAWM、DUET-DINO、PointWorld、FlowWM、RLA-WM、JEPA-WMs；DINO-WM 作为使用 DINOv2 的历史对照。复用已有实体，追加缺少的原文/代码/项目页归档。原文和源码尚未全部通读；PR 保持 Draft 直至复核通过。

# [2026-11-08] ingest | Recova 既有节点原文复核与真机编排补全

- **去重：** `wiki/entities/paper-recova.md` 已存在且 `project_id: recova`；本次不新建重复实体。
- **官方原文：** https://arxiv.org/html/2610.01178v1 （论文 §1–5、附录 A–E、Tables 1–5、Figures 1–10）；https://research.nvidia.com/labs/gear/recova/
- **更新节点：** `wiki/entities/paper-recova.md`，补 Appendix A Algorithm 1 对应的 Mermaid 真机调度时序（**论文伪代码，不是源码时序**）、四任务逐项 20-trial 成功率、异步 VLM 判定与过期回调防护、训练动作 offset/absolute 语义、技能计数原文差异。
- **更新原文归档：** `sources/papers/recova_arxiv_2610_01178.md`，逐条记录对照章节、实验统计和未开放源码边界。
- **数据核验：** Base 23.8% → DAgger 77.5% → 恢复 87.5%；摸牌任务四轮人工接管 7/8 → 0/7；不能将后者推广到所有真机任务。
- **论文内部统计差异：** §4.2 报告 25 recovery skills；附录 D 图 8–9 展示 24 项。本次不推测缺少的一项。
- **健康度目标：** 沿用原节点 `type/project_id/tags/status/summary/original/sources` 和九节阅读骨架，`original` 指向标有「通读：已完成」的现有来源；按仓库三项静态检查预期 3/3，需 Actions 最终复核。
- **发布边界：** 没有找到官方独立完整源码/权重/数据下载入口，不虚构源码调用或复现结果；不更新自动生成的 `catalog.md`、`log.md` 或站点导出物。

# 2026-11-08 ingest — ResearchBoost-Agent：可审计的 AI 训练 Infra 优化

- **意图：** 根据作者的《ResearchBoost: RSI starts with Infra》、官方 README/Methodology/Judge 及可运行脚本，收录“先冻结裁判再由 Agent 持续提效”的技术路线，并为机器人训练工程提供辨析。
- **材料：** `sources/blogs/researchboost-rsi-starts-with-infra-2026.md`；`sources/repos/researchboost-agent.md`。
- **主节点：** [ResearchBoost-Agent 双语深读](../wiki/entities/researchboost-agent.md)（一个项目一个实体，不为 Motus/NanoChat 重复建立 ResearchBoost 主节点）。
- **开源/源码结论：** GitHub 仓库公开了实际运行入口及评测组件；本次查到的根目录未列 `LICENSE`，未擅自认定宽松代码再分发许可。
- **核心核验：** 2026-11-08 官方 README 累计 20 项、7 个领域，9.59× 仅是 8×B200 上 Faster-Motus 7.468→0.779 秒/迭代；NanoChat 1.0744× 在 8×H20 的 FP8 训练更新中测得。必须区分 step time、estimated eval wall-clock 与完整训练。
- **流程可溯源：** 冻结数值 baseline σ → 逐轮 profile/time/check → FINAL.json → `judge.sh` 最终 B-C-B `check --final` → `accept.py` PASS/收益/哈希校验。节点含 Mermaid 项目流程图和真实源码入口时序图。
- **边界：** 尚未独立 GPU 复现；短轨迹验证、bubblewrap 回退安全和商业授权均已单独标注。研究 Infra 速度提升不等于完整 RSI。
- **图谱入链：** [递归自改进 RSI](../wiki/concepts/recursive-self-improvement.md) 添加反向入口。
- **变更边界：** 仅改 wiki、sources 与 log.d；未触碰 `catalog.md`、`log.md`、导出/站点统计文件。

# 2026-11-08 · Odyssey-3 官方首发原文深读与去重更新

- **Op：** ingest
- **意图：** 根据用户提供的 Odyssey @odysseyml 首发截图查找一手资料，避免与已有 Odyssey-3 项目节点重复。
- **原文：** 2026-09-15 [Introducing Odyssey-3](https://odyssey.systems/introducing-odyssey-3)；2026-10-08 [Meet Odyssey-3](https://odyssey.systems/meet-odyssey-3)。两份官方文章已逐节核对并标注阅读范围。
- **开源结论：** 官网有交互研究预览与开发者入口；未发现可公开下载的 Odyssey-3 权重、训练/推理源码和完整数据；不绘制虚构的源码时序图。
- **关键差异：** 共享的是世界模型的视觉表征，不是一个零适配的统一执行器；驾驶 20 小时为模拟训练，77% 是安全员接管之间行驶距离比，不是任务成功率。
- **节点：** [Odyssey-3](../wiki/entities/odyssey-3.md)；[首发归档](../sources/sites/odyssey-3-introducing.md)；[后续发布归档](../sources/sites/odyssey-3.md)。

# 2026-11-10 · ingest · FLORA 原文深读与开源状态修正

- **意图：** 用户指定 Sicong Leng、Yunze Man、Zhiqi Li 等的 `FLORA: An Open Model Suite for Scaling Robotics Data Engines`（arXiv:2610.31779v1）进行 ingest。
- **去重：** 保留已有唯一实体 `wiki/entities/flora-robotics-data-engine.md`；论文、项目主页和源码均挂到此实体，不创建重复论文节点。
- **原文：** 核对 arXiv v1 正文与 Appendix A–H，补分段/字幕 GRPO、Rewarder SFT、不同测试协议及成本与生产吞吐的估计口径。
- **开放状态：** NVIDIA 官方 Code 链接现指向 `NVlabs/Flora`；开源推理示例与三类模型权重，**不含训练代码/生产服务**。补 `sources/repos/flora-nvlabs.md` 源码实际入口与 `sequenceDiagram`。
- **输出：** 完整中英标题、方法流程图、对照表、边界/许可说明；同步更新 paper / site / repo 归档。
- **未复现：** 未下载 130 GB / 56 GB 权重，也未在 H100 或 512×GB300 集群运行实验。
- **原文：** <https://arxiv.org/html/2610.31779v1>
- **项目：** <https://research.nvidia.com/labs/gear/flora/>
- **代码：** <https://github.com/NVlabs/Flora>

# 2026-11-10 · ingest · RoboLineage（CoRL 2026）

- **意图：** 根据用户指定的《RoboLineage: Agent-Native Data Lifecycle Governance Across Robot Policy Iterations》（Qian Luo 等；arXiv:2606.22142）收录跨机器人策略轮次的数据生命周期治理。
- **去重：** 检索 Robotics_Notebooks 主分支代码与 PR，未发现同名实体；论文/官网/代码统一到 `wiki/entities/paper-robolineage.md` 一个稳定 `project_id: robolineage` 节点。
- **原文：** 通读 arXiv HTML §1–5 和 Appendix A–K，保留 25 tasks / 500 rollouts、12 对 session、八任务匹配训练和三轮复采的口径，并区分人工活跃时间与物理采集。
- **开放状态：** 官方 GitHub MIT 许可，已提供 Python runtime、ROS2 数据采集与 VSA、review、dataset lock、训练/评测适配、FastAPI/Vue frontend；mock replay、打包评分脚本和更广覆盖 adapter 尚在 README 待办。
- **输出：** 中英双标题、原始资料三层归档、方法 Mermaid flowchart、基于 `run.sh` / `UnifiedRuntime` / `PostRolloutReviewWorker` / `TrainingLifecycleRunner` / `PolicyEvaluationAgent` 的 Mermaid sequenceDiagram，并从数据飞轮已有页面入链。
- **核验边界：** 静态阅读官方源码与文档；未在真机、GPU 或 ROS2 完整 workstation 运行，不声称复现论文中定量结果。
- **论文：** <https://arxiv.org/html/2606.22142v1>
- **项目：** <https://robolineage.github.io/>
- **代码：** <https://github.com/robolineage/robolineage>

# 2026-11-11 ingest：LHNav / DASH / VLA Adaptation Chess / ExoStack

- 意图：为长时程人形导航、异步 VLA 控制、VLA 具身适配实验及 ROS 2 外骨骼软件栈建立四个独立实体节点；保留英文题名与中文机制摘要。
- 一手来源：arXiv:2611.12136、2611.11854、2611.12676、2611.12306；LHNav 项目站、Chess 官方代码/LeRobot 数据及 ExoStack 官方实现与技术文档。
- 关键结论：LHNav 现有仓仅展示网页；DASH 未核得官方代码；Chess 公开 MuJoCo/训练/评测和 261 条真实轨迹；ExoStack 公开 ROS 2/micro-ROS 代码但 PolyForm Noncommercial 限非商用。
- 边界：结果为原作者报告；未在本环境完成硬件或完整 CI 复现，待 PR GitHub Actions 检查。

# 2026-11-11 ingest | Ai2 ToyBlocks 原始研究深化与 Sim2Real 边界核实

- **意图：** 响应 ToyBlocks 单项目 ingest，发现 2026-11-09 已由 PR #3551 建立主节点，因而选择更新现有唯一实体、补充定量实验与真实源码执行链，避免重建同项目节点。
- **原文：** https://huggingface.co/blog/allenai/toyblocks （2026-11-06）；https://allenai.github.io/ToyBlocks/experiments.html；https://allenai.github.io/ToyBlocks/sim2real.html；https://github.com/allenai/ToyBlocks
- **开源结论：** 仿真/数据生成、模型训练/评测、官方模型与数据已公开；FR3 真机执行工具包与 system identification 指南截至本次核查仍标注 Coming soon，完整一体化 RL 训练尚待补充。
- **主要更新：** VLA 空间泛化的五种对照方法、智能体与世界模型定量结果、FR3 真机与仿真分母区分、代码核验的 datagen 与 eval 时序图。
- **主节点：** [ToyBlocks](../wiki/entities/toyblocks.md)
- **核验边界：** 通读官方发布原文与实验/Sim2Real 页面，核对运行入口代码；未执行 Isaac、GPU 训练或真机部署。

# 2026-11-11 — ingest LIFE：Learning to Live

- 来源：arXiv:2611.00180v2（2026-11-04）、AgibotTech/LIFE 官方 README、RoboBeats `gate.py`、SSS-Bench `pipeline.py` / `agent.py`，项目页以及前作 ReSight arXiv:2610.33487。
- 唯一主实体：[`wiki/entities/paper-life-learning-to-live.md`](../wiki/entities/paper-life-learning-to-live.md)。
- 区分论文完整系统主张（RoboBeats / Plastic Memory / EDM）与公开可运行部分（门控推理、模型适配器、SSS-Bench）。
- 按源码绘制因果事件流图和 `Gate.stream` → `select` → writer / reader 的 Mermaid 运行时序图；解释 100/10/90 分块、0.5/0.3 滞回、提问截断与 hard10 单次最多 10 帧回看。
- 从既有 Agent 记忆 wiki 建反向链接；未改动 catalog/log/export 派生文件。
- 论文数字属作者报告，未进行 CUDA benchmark 与实机复现；项目主页正文抓取未完成，具体边界记录在 sources/sites。

# 2026-11-12｜Ingest ReACT、RedirectMimic 与 BEHAVIOR 2026

- **意图：** 将三项 2026 年 11 月新研究编译进机器人知识库，区分人形非对称负载移动、全身动作局部编辑与百任务家务 VLA。
- **论文：** [ReACT](https://arxiv.org/abs/2611.13929)、[RedirectMimic](https://arxiv.org/abs/2611.14049)、[One Policy for 100 Household Tasks](https://arxiv.org/abs/2611.14432)。
- **核对与开放范围：** ReACT 和 RedirectMimic 当前未确认可运行作者源码；BEHAVIOR 提供 Apache-2.0 仓库、可下载权重与示范数据，但完整 agent 练习会话未公开。
- **主要结论：** ReACT 的 G1 导航 40/40 完成不等于全部运动误差更低；RedirectMimic 仅对局部动作奖励参考做删改；BEHAVIOR 纯 VLA 本地 Q-score 0.392，公开榜混合方案为 0.446。
- **编译形式：** 3 份论文通读归档、2 份项目站点归档、1 份官方源码归档、3 个含 Mermaid 方法流程的中英双语实体页；可运行 BEHAVIOR 源码另附时序图；回链挂至人形移动与 VLA 方法页。
- **说明：** 本次仅基于一手论文和公开源码静态核查，尚未在本环境执行本地仿真或全仓预检。

# 2026-11-12 · Glen Berseth CoRL 2026 Reading List（全文 ingest）

- **来源：** 博客全文已取得并通读（`sources/blogs/glen-berseth-corl-2026-reading-list-2026-11-10.md`，原文落盘 `sources/raw/`）；101 篇（P0 26 / P1 45 / P2 30）。
- **节点：** 101 篇逐条对应唯一详情节点：新建与升级的节点逐篇读论文并核对清单摘要；2 篇全文拿不到（FlashRFCL、Emergent Control via Prior-Based Free Energy Minimization），节点为 draft、未达 3/3。
- **概述页：** `wiki/overview/corl-2026-glen-berseth-reading-list.md` 重写为 101 篇索引，含跨论文观察与局限。
- **说明：** arXiv 号由标题精确匹配搜得；OpenReview 被验证页挡住，未逐篇核对；会场标注取自清单。

# 2026-11-13 ingest：SuperMimic 获奖更新与 RoboCap LiDAR-100

- **意图：** 为既有 SuperMimic 实体补充 CoRL 2026 获奖动态，另收录 BitRobot 真实作业头戴 LiDAR 数据集，不新建 SuperMimic 重复节点。
- **核验：** 原文以 SuperMimic arXiv v2、作者项目页、现有已读代码归档，以及 BitRobot Hugging Face 数据卡为主。获奖由 11 月 12 日媒体报道核对，用户提供的 Berkeley AI X 原帖受限，标记待直接复核。
- **开源边界：** SuperMimic 研究团队有训练/回放源码但完整实验资产未知；RoboCap LiDAR-100 是非商业许可数据集，下载须接受条件，目前 50 / 100 小时开放，没有独立可运行策略训练仓库。
- **涉及页面：** wiki/entities/paper-supermimic.md 与 wiki/entities/dataset-robocap-lidar-100.md；另给 wiki/entities/paper-robomocap.md 添加区别说明与反向链接。

# 2026-11-13 ingest｜VINO 与 Volt：3D 场景自监督与体积 Transformer

- **意图：** 将社群所称“3D DINO 时刻”的 VINO 表征学习工作与 ECCV 2026 Long Oral 的 Volt 骨干分开归档，避免把两篇论文及不同的训练协议合并。
- **原文：** arXiv:2611.07176v1（含补充材料）与 arXiv:2604.19609v2；对照两个作者项目主页与官方 GitHub/Volt 训练代码。
- **开源结论：** Volt 官方代码、训练脚本和 HF 权重已发布；VINO 仓库只有 README 占位，模型权重和完整代码待发布。
- **知识沉淀：** [VINO](../wiki/entities/paper-vino.md) 与 [Volt](../wiki/entities/paper-volt.md)，并补充具身感知三维表征的交叉引用。

# 2026-11-13 ingest：Mundo 相机 Plücker 射线与可编程仿真技术精读

- **意图：** 对已有 Mundo 节点增量深入整理，避免重复实体；厘清 Scene Program、MuJoCo、Proxy Video、Plücker Camera Encoder 与视频扩散 Transformer 的职责分界。
- **原始资料：** 2026-10-23 作者官方技术博客全文、项目主页全部技术板块、商汤 2026-11-04 官方新闻、Luo-Yihang/Mundo 仓库 README；数学定义参考 ICLR 2024 Cameras as Rays。
- **核心修订：** 增加 Plücker 射线定义与相机坐标约定、注入位置、无位姿参考图的 learned embedding；改绘项目 Mermaid 方法图，补输入/仿真/训练/性能边界。
- **开放结论：** 2026-11-13 官方仓库只有 README 与 assets，README 将代码/权重列为 11 月底待发布；不绘制虚构源码运行时序图。
- **质量：** 为原文归档补显式通读记录，wiki 增加 original 和统一阅读骨架；仓库完整预检需以 GitHub Actions 为准。

# [2026-11-13] ingest | 星尘智能 CoMind / Be My Eye

- **操作：** ingest。
- **意图：** 收录星尘智能 CoMind 项目页及 arXiv:2611.12295v1 论文，准确组织双机器人受限通信下的任务相关上下文共享，并对比零通信 CHORUS。
- **已核对：** arXiv HTML v1 §1–6 方法、公式、Tables 1–5、定性实验与限制；官网 CoMind 任务描述与公开资源入口。
- **新增主实体：** [CoMind / Be My Eye](../wiki/entities/paper-be-my-eye-comind.md)；包含双语标题、机制、论文方法 Mermaid 流程图、数值证据和开源边界。
- **来源：** [论文](../sources/papers/be-my-eye-arxiv-2611-12295.md)、[官网](../sources/sites/astribot-comind-project.md)、[官方代码核验](../sources/repos/astribot-comind-code-status.md)。
- **开源判定：** 截至本日官网未公开该方法可运行代码、权重与数据；不虚构源码时序图。
- **关联：** 新主实体引用 [CHORUS](../wiki/entities/paper-chorus.md) 作零通信对照；[人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) 增加 CoMind 入链。
- **通读补齐：** PR #3699 复核中逐篇通读 Swarm Sensors 2025、SPL 2401.15026v1、ARTEMIS 2512.09431v1、RoboCompiler-Humanoids 2610.14237v1 及 CoMind 2611.12295v1；前四篇集中为[一手论文全文核验记录](../sources/papers/humanoid-coordination-fulltext-review-2026-11-13.md)，协调概念页以 `original` 关联该记录与 CoMind 归档。
- **纠错：** 区分单机内管理与队级集中控制、SPL 定性赛事与 60 min 仿真、Swarm 控球百分点与缺员/丢包口径；CoMind 图中未来帧改为独立训练目标，补充 Process Score 权重定义。

# 2026-11-13 ingest：Flash ALOHA（高速双臂动觉示教）

- **Op：** ingest
- **意图：** 为机器人学习知识库归档 Stanford Flash ALOHA 的原始论文、项目页与源码，并写入独立、可导航的论文详情节点。
- **查重：** 已用 Flash ALOHA、flash-aloha 与 ALOHA Lightning 查询当前仓库内容和 PR；未发现同论文专属详情页，新建唯一节点 `wiki/entities/paper-flash-aloha.md`。
- **原文核验：** 官方论文 PDF 12 页（方法、Table I–III、附录）与官方站点，来源完整记录于 `sources/papers/flash_aloha_icra2026.md`。
- **开源结论：** 官方 GitHub 已开放 MIT 许可的采集、训练及真机推理框架；未确认原论文完整五任务示范与检查点公开下载；新仓库 Flow/RTC 能力不可反推为论文主结果。
- **关键技术：** 可反驱手持示教、编码器采集轨迹、基于运动学的操作员手部图像遮罩、ACT 动作块重叠 Sigmoid 平滑。节点内含原文流程 Mermaid 和结合真实源文件入口的运行时序 Mermaid。
- **评测读法：** 各 50 条示范、五项成功率 80%–100%；电池插入 5.70 s vs 主从 17.87 s；抛接球 1.85 s。把速度、数据采集与任务成功率的因果边界分开。
- **关联入口：** `wiki/tasks/bimanual-manipulation.md`，避免孤立页。
- **源码边界：** 已追踪 `scripts/run.py` → 采集/训练/推理入口及 `blend_actions`；论文 FK+相机标定手部遮罩的完整函数仍未定位，不宣称源码完全复核。
- **校验：** 当前 GitHub 连接仅允许读写线上仓库，无法在此运行 `make ci-preflight` 完整本地检查；最终以 GitHub Actions 的 Wiki Lint / Mermaid 检查为准。

# [2026-11-13] ingest | FlowDPG CoRL 2026

- **意图：** 把 Skild AI/CMU/UPenn FlowDPG 的长期双臂策略优化路线收录为唯一论文节点。
- **原文核验：** arXiv:2606.22303v2 正文与 Appendix A–D，官网 PDF、任务/扰动评测。
- **交叉链接：** 双臂协调操作任务；正文增加基于论文 Algorithm 1 的 Mermaid 主干流程图。
- **开源结论：** 项目页未列正式源码/权重/数据下载，因此不生成未经核对的运行时序图。
- **指标纠正：** Franka AirPods 92% 为端到端成功率；YAM 炒蛋 85.8% 为离线阶段评分；不混入 PNP 营销信息。

# [2026-11-14] ingest | sources/blogs/embodied-research-digest-2026-11-12.md — 13 篇论文去重收录

- 逐页分析用户上传的 5 页研究资讯，确定 13 篇论文的 arXiv 来源。
- 复用主分支已有 MetaWAM、BEHAVIOR 2026、DexSeed、Elastic-WAM 四个节点。
- 为其余九篇创建独立论文实体、来源与源码/项目归档、Mermaid 方法图，以及可由 README 对齐的概念时序图。
- **开源与健康边界：** 后续已核对九篇原文及相关附录、追加实验约束与源码入口；知识节点健康度按规则升级，源码与机器人实测仍未独立复现。URDF2Ontology 原站 PDF 获取受限，已明确标注使用论文文字镜像。

# 2026-11-14 ingest：2026 VLA 15 项目开源对比

- **意图：** 将用户附件《15 个开源项目，看透 2026 年 VLA 的三个关键转变》（深蓝具身智能，25 页）整理为 2026 开源生态选型对照，衔接 2025 VLA 资源索引。
- **入库：** 二手报道来源导读 1 份；按论文/项目唯一身份升级 10 个既有 wiki 实体，并新增 5 个独立 wiki 实体（TurboVLA、Hy-Embodied-0.5-VLA、StarVLA 框架论文、vla-evaluation-harness、verl-vla）；新增 9 个一手原文阅读归档与补充官方源码导航；新增跨项目 comparison 1 页。
- **核验：** 当前官方 `allenai` 仓库纠正评测工具归属；Qwen-VLA 只披露研究结果、尚未找到完整开放代码/权重；区分 TurboVLA 单次推理 32 Hz 与整环频率；区分 Hy-VLA 10k+ h 总数据与 2k+ h 公开数据。
- **边界：** 未重新通读 15 篇独立原始论文/源码，未运行 15 套基准。各实体只指向对应论文或项目的一手归档；StarVLA 框架和 α 为两篇不同论文，也不更改自动生成的目录/站点导出物。

# 2026-11-14 · ingest · 紧密螺旋橄榄球投掷

- **意图：** 收录爱荷华州立大学 Zaid Mahboob / Bowen Weng 关于 Unitree G1 精确旋转出球的 Humanoids 2026 论文，形成跨动态操作与接触控制的知识导航。
- **原文：** https://arxiv.org/html/2608.16642v2（已核对 §I–§V 方法、实验、局限）；作者项目页 https://www.zaidmahboob.com/projects/tight-spiral/
- **关键结论：** 两阶段抛投/随动；MPC 采样优化求解一次约 500 ms，真机使用离线 52 维查表；最高旋转效率 93.6%、最佳球头角 0.286 rad；不能误读为在线 250 Hz MPC 求解。
- **开放程度：** 论文和演示公开视频；未查到该论文的官方可运行控制器仓库及查表数据，故源码运行时序图明确不适用。
- **知识落点：** 建立唯一论文 wiki 实体、论文与项目页 sources 归档，加入 WBC 概念入链；包含原文数据/控制流程 Mermaid。
- **验证边界：** 按仓库来源与阅读骨架静态核对；通过 GitHub 连接器提交，当前容器无法访问 GitHub，未本地执行全量 make ci-preflight 或真机复现。

# 位置编码教程 ingest 记录

# 2026-11-16 | ingest | Agentic Robots 第一批独立节点

- 从官方固定清单快照建立 307 条批次台账，编号匹配仅作候选，后续继续语义查重。
- 完成 PAFF 独立详情页：通读 v4，区分评测协议，静态核查 CALVIN 代码及默认重标注阈值，补充流程图和运行时序图。
- 综述建立入链，VLA Stage 5 建立阅读入口。代码未全仓审计，实验未复现，其余条目仍待逐项验收。

# 2026-11-16 | ingest | Agentic Robots 第二批

- 完成 TidyBot、OLAF、LMPC 三个独立论文节点；先按编号、标题、官方入口查重，区分 TidyBot2 与 Disney Olaf。
- 核读固定版本正文与相关附录；核查 TidyBot 官方实现，获取并静态阅读 LMPC 官方教学 Colab，记录 OLAF 空 Code 链接。
- 三类适应分别作用于语言规则、视觉运动策略与语言模型。建立综述入链和 VLA Stage 5 导航。
- 台账总计 307，累计完成 4，剩余 303；实验均未运行，节点健康度以脚本为准。

# 2026-11-16 | ingest | Agentic Robots stub 与地址覆盖

- 用户调整为先建 stub，不以健康度为本阶段门槛。
- 补入此前漏计的 additional_papers.yaml 23 条，范围从 307 修正为 330。
- 新建 229 个 stub，复用 101 个既有节点，节点缺失 0；项目入口未确认与无 arXiv 编号分别列出，未猜测地址。
- 深读仍为 4 条，剩余 326 条；本次地址提取不冒充论文通读或复现。

# 2026-11-16 | ingest | Towards Agentic Robots v1 分类补核

- **意图：** 论文节点已存在，不重复建页；依据原文改善摘要式旧页，聚焦 Table 1 四域十七类、执行编排与评测边界。
- **一手材料：** [固定 v1 HTML](https://arxiv.org/html/2610.20442v1)、[固定 v1 PDF](https://arxiv.org/pdf/2610.20442v1) 与 [TeX 源包](https://arxiv.org/e-print/2610.20442v1)；PDF 第 10 页 Table 1 原表已核。
- **开放边界：** [作者 Awesome 索引](https://github.com/chonghanqin/Awesome-Agentic-Robots) 是动态文献资料库及生成/校验脚本，并非机器人训练/推理方法代码。
- **主要位置：** [唯一论文实体](../wiki/entities/paper-towards-agentic-robots-survey.md)、[v1 来源归档](../sources/papers/towards_agentic_robots_arxiv_2610_20442.md)、[VLA Stage 4](../roadmap/depth-vla.md)。
- **待完成：** e-print 源包在当前环境无法解包，全部引用未逐条审计；故来源归档为「通读：未完成」、实体保持 draft；健康度需以脚本实测为准。

# 2026-11-16 · ingest

- 完整读取具身运控lab《11.09–11.13 人形／四足 29 篇》原始上传 PDF，建立 29 篇独立论文阅读坐标。
- 以 arXiv 主身份去重：复用 15 篇已完成论文详情；升级已有 BlinkMimic 草稿 1 篇；新建 13 篇独立论文节点及其一手原文归档。
- 本次更新的 14 篇论文包含方法、实验、局限、Mermaid 主流程、双语标题、跨页面引用；BlinkMimic 与 FORGE 另基于实际可运行入口添加源码运行时序图。
- 本次 29 篇均有健康度 3/3 的结构化判据；最终以报告脚本与 CI 实测为准。
- [29 篇阅读坐标](../wiki/overview/humanoid_quadruped_2026_11_09_13_29_papers.md)

# 2026-11-18 · ingest ffmpeg-skill

- 将 kajisho5/ffmpeg-skill 按唯一非论文项目实体收录，归档 GitHub README/SKILL/关键源码与官方主页。
- 描述 42 个媒体处理工具、SPEC 从 argparse 派生的契约、MCP 默认展示核心 12 项及 probe→edit→check→verify 的工程闭环。
- 添加依据真实脚本入口的 Mermaid 数据流程图与 MCP 源码运行时序图；与 video-shotcraft 双向链接。
- 仓库 MIT 开源；源代码/文档已核对，未执行视频处理回归。该项目用于实验展示视频后处理而非机器人真机控制。

# 2026-11-18 · ingest Code World Model 2.0 / Invoker-Render

- 新增唯一项目实体 `wiki/entities/code-world-model-2-invoker-render.md`，并归档作者官网、GitHub 推理实现和 Hugging Face 权重三类一手资料。
- 记录 Proxy 对世界状态与相机控制、外观首帧、四步 DiT 因果 chunk、KV cache、8 GPU 重叠编解码及官方性能测量边界。
- 提供基于公开入口的 Mermaid 项目流程图、源码时序图；与 EdenLive 双向链接，并挂载 WAM 纵深路线的 Stage 1 世界基座对照。
- 仅核读官方 README、官网、模型卡、部署文档和入口源码；仓库的技术报告 PDF 尚未完整读取，训练方法与数据未开放，GPU 未实测。

# 2026-11-19 | ingest | 具身机器人 FDE 交付商业模式

- 原文：《FDE 火了，具身模型的交付会是一门什么样的生意？》（具身智能之心；用户提供全文）
- 新增博客归档、厂商一手来源归档、对比知识页与 Mermaid 交付流程。
- 用官方智元、破壳、Dexmal、PI、Dream Labs、Formic 与 SEC Agility 的公开资料区分已证实、厂商陈述和待验证。
- 关联既有 FDE 工程参考书页面；不创建重复企业项目实体。
- 验证边界：当前执行环境无法访问 GitHub 仓库网络克隆，尚未运行本地 make ci-preflight、健康度脚本或 Mermaid 解析器；以 GitHub Actions 为后续门禁，不声称已通过。

# [2026-11-19] ingest | AutoVLA-D 从推理学习轨迹几何条件

- **操作：** ingest
- **日期：** 2026-11-19
- **资料：** [AutoVLA-D arXiv:2611.12382](https://arxiv.org/abs/2611.12382) / [ShivaTeam/AutoVLA-D](https://github.com/ShivaTeam/AutoVLA-D)
- **意图：** 解释驾驶指令语义如何经离散局部运动 token 过渡到最终连续航点；明确 TrajCond 是中间条件而非最终离散输出。
- **结论：** 新增独立论文详情，论文和源码分层归档，Mermaid 方法图与核心代码运行时序图，关联 DriveTeach-VLA 和 VLA 纵深路线。记录论文分位区间与当前公开代码 min/max 的差异，以及 GRPO 在主仓之外的复现边界。

# [2026-11-19] ingest | NeuIDO 神经内禀动力学算子

- **操作：** ingest
- **日期：** 2026-11-19
- **意图：** 收录 ECCV 2026 NeuIDO；区分“共享弹塑性神经算子”与“无需物理先验”的错误解读。
- **一手资料：** [arXiv v1](https://arxiv.org/html/2609.24313v1)；[官方代码与项目页](https://github.com/JiajingLin/NeuIDO)。
- **开源结论：** 部分源码已公开；README 对权重、环境、数据生成、完整运行命令仍标 TODO；未实测。
- **关键节点：** [NeuIDO 论文详情](../wiki/entities/paper-neuido-neural-intrinsic-dynamics-operator.md)，并在 Real2Sim Stage 2 与可微仿真页建立入链。

# 2026-11-19 Ingest：HyWorldVLA 自动驾驶混合世界建模

- **操作：** ingest 论文 arXiv:2607.20988（Quanfu Yu、Xian Wu、Hao Xu、Liulong Ma，比亚迪汽车新技术研究院）。
- **一手资料：** https://arxiv.org/html/2607.20988v1
- **原文归档：** [sources/papers/hyworldvla_arxiv_2607_20988.md](../sources/papers/hyworldvla_arxiv_2607_20988.md)
- **唯一论文实体：** [wiki/entities/paper-hyworldvla.md](../wiki/entities/paper-hyworldvla.md)
- **核对：** 论文正文、实验表、附录失败案例与损失权重消融；把 NAVSIM v1 PDMS 与 v2 EPDMS 分开，并区分正常天气与 655 例雨雾噪声子集。
- **架构要点：** 预训练的像素与 latent 混合监督 → 联合微调阶段让未来 latent 条件化规划头；流程图只画原文方法，不冒充运行时源码图。
- **关联：** 在 S²-VLA 详情增加方法对照与入链；挂载至 VLA Stage 5「世界模型融合」。
- **开放性：** 论文未提供 HyWorldVLA 官方实现和权重链接，因此不编造运行时调用、训练日志或复现结论。
- **验证：** 待 GitHub Actions Wiki Lint / Tests / Search & Export Quality 检查；未在本运行环境完整 clone 仓库跑 make ci-preflight 或真实驾驶仿真。

# 2026-11-19 ingest — OpenAI Research Acceleration

- **意图：** 收录 OpenAI 官方 2026-11-18 `Research acceleration: The jagged frontier`；区别研究活动强度、任务零干预成功率与模型能力指标。
- **原文：** <https://openai.com/index/research-acceleration-jagged-frontier/>（官方研究报告；正文已核读；网页方法弹层及交互图表原始数据未全部导出）。
- **身份与开放边界：** 非 arXiv 单论文／非可运行代码项目；报告未公开可复现的内部数据与专用实现；无需虚构时序图。
- **关键节点：** 独立报告节点 [OpenAI 科研加速](../wiki/entities/openai-research-acceleration-jagged-frontier.md)，源记录 [官方报告归档](../sources/sites/openai-research-acceleration-jagged-frontier-2026.md)，与 RSI/Auto-Research 概念页交叉引用，挂载 RSI 纵深 Stage 5。
- **评估视角：** 人机混合研究闭环仍是现状；内部观察数据不能外推为独立因果或机器人研究测评。

# [2026-12-02] ingest | ROBOCON 2027 足式机器人搬运仿真

- 收录 [ROBOCON-Legged-Map](../wiki/entities/robocon-legged-map.md)，记录 CPU GLIM、双臂取放与网页时序；严格区分注入真值的 8 箱叠放回放和早期 CPU GLIM 全链记录。

# [2026-12-02] ingest | FMP 人形流匹配运动先验

- 收录 [FMP](../wiki/entities/paper-fmp-humanoid.md)：区分训练期条件投影、网球仿真表和 G1 真机展示；项目页有可交互仿真，尚未释出训练代码。

# [2026-12-02] ingest | Cléo 机器人技能开发智能体

- 收录 [Cléo](../wiki/entities/cleo-robot-dev-agent.md) 作者报告，区分仿真教师、真机学生、定量抓取和定性展示。

# [2026-12-02] ingest | 3D World Simulator 原文与发布物核验

- 更新[既有节点](../wiki/entities/paper-hybrid-particle-voxel-dynamics.md)，基于论文、固定源码和 Hub 文件清单替换旧的二手索引与推断时序。

# [2026-12-02] ingest | Roboto Origin V2.0 复刻入口复核

- 更新 [RPO 既有节点](../wiki/entities/roboto-origin.md)：补官方图纸、物料、安装、固件与部署入口，记载 V1/V2 不兼容、主控选择及许可分层。

# [2026-12-02] ingest | SMP 方法页健康度与原文核对

- 更新 [SMP 方法页](../wiki/methods/smp.md)，以论文 v3 补齐奖励、初始化、工程边界和阅读结构，并链接 FMP 对照。

# [2026-12-02] docs | 补齐 SMP 直接关联节点健康度

- 核对 [SMP 方法页](../wiki/methods/smp.md) 的直接关联节点，补齐 6 页阅读结构或原文证据，不改节点身份与关联范围。

# [2026-12-02] ingest | Sequential Dexterity：长程灵巧操作的技能交接

- 新增 [Sequential Dexterity](../wiki/entities/paper-sequential-dexterity.md) 论文节点，对照 CoRL 定稿与官方源码，区分论文机制、公开仿真入口和真机证据。

# [2026-12-02] ingest | Amazon Ergo：开放权重编程 MoE

- 新增 [Amazon Ergo](../wiki/entities/amazon-ergo.md) 模型详情与官方资料归档，区分活跃参数、权重存储、部署预算与许可范围。

# [2026-12-02] ingest | Latent Forcing：双调度像素扩散

- 收录 [Latent Forcing](../wiki/entities/paper-latent-forcing.md)，对照 ICML 定稿与作者代码，标明 ImageNet 评测和 SOTA 主张边界。

[2026-12-12] ingest | 收录 VAIC：单目视频辅助人体佩戴 IMU 标定与源码时序

## 2026-12-18 ingest | RobotsHub RUA 与 Robot Harness

归档 RobotsHub 文章及两个独立 Skydive 机器人实验项目；区分仿真时钟、决策延迟和独立物理验收。

## 2026-12-18 ingest | 更新 VR4WAM 权重与运行路径

复用论文节点，固定 15 个官方策略权重的发布版本，补充 RTC 代码及评测口径。

## 2026-12-18 ingest | 深蓝具身智能：快慢系统与分层控制

归档文章及理论出处，区分奇异摄动、异步模型与实际控制时序。

[2026-12-19] ingest | 通读并收录 Jane Street Socratic Tutor 独立节点，补充 Agent Skill 封装回链

[2026-12-19] ingest | 收录 Anthropic Rattle，区分程序契约、后端定理和部署假设

[2026-12-19] ingest | 收录 Raschka 的 LLM 架构演进文章，核对公开预览并标注付费正文缺口

## 2026-12-21 · Ingest · General Instinct UMI2Sim2Real

- 通读官方技术博客和发布串；收录手持 UMI 数据、留出复演验收、仿真特权训练和视觉蒸馏的两条工作流。
- 将拆解真机任务进度与整单成功率、咖啡仿真结果和跟踪精度分开记录；补 Real2Sim 路线与 Narcissus 关联。

## 2026-12-21 · Ingest · 补录 SuperSONIC 后训练

- 回原报告 §5.5、图 33、表 5 与附录 E，补充 S1 的 GRPO/Flow-GRPO、冻结 S0 以及动作截断后的归因。
- 明确实体 G1 的严标准 88%→98% 合计 50 次上楼+50 次下楼，与普通完成率和仿真分开。

## 2026-12-21 · Ingest · Walking Chrome Dino

- 通读 Google 官方博客、作者发布和完整演示字幕，收录恐龙原型的两次真实返工及步态部署边界；更新已有 Antigravity 插件节点，不把开源技能算成恐龙工程。

## 2026-12-21 · 整理人形运动控制 Know-How

- 将经验清单改为按症状、首查信号、易误判点推进的排障页，并重画流程。
- 区分平台控制节拍、论文证据与本机验收，补 aibo 现有一手档案并去掉无依据的通用阈值。

## 2026-12-21 · Ingest · URA 真机适配实验细化

- 复用既有 URA 论文节点，按报告与官方实验页区分留出步行迁移、同舞蹈适配、动作演示与全局/局部误差。
- 补充 Sim2Real 路线入口及离线更新/在线控制的工程边界。

[2026-12-21] ingest | 补录 Hindsight 原论文、后续评测与运行边界

- 17:16 ingest：收录 Claude Code Best Practice 社区实践，核对固定仓库版本、天气示例、RPI 与跨模型配方及权限边界；补充 Skill 封装、验证闭环与 agentic robotics 路线。

- 17:47 ingest：收录 OpenXNav，通读 arXiv v1，核对官方项目页与预告仓；区分像素源帧锚定、低层实时定位规划、真机人工协助边界。

- 17:37 ingest：复核机器人学习基础文献，升级 Sutton/Barto、LaValle 等现有教材与 Khatib、Levine、DAgger、Dreamer V1–V4 节点；独立收录 PPO/SAC 原论文并对齐历史实现和评测条件。

- 17:45 ingest：复核 GR00T N1 白皮书、固定代码与模拟数据卡，独立收录 N1.6 官方技术发布、模型卡和源码，区分后续合成数据蓝图及 N1.7 主线。 补充 GR00T-Mimic 官方蓝图、固定 notebook 源码及 CPU 帧索引验证。

- 17:37 ingest：升级 BridgeData V2 与 DROID 原索引，核读正式论文及附录、核对官方训练源码与数据子集口径，补充具身数据路线。

- 17:38 ingest：收录 AlphaChip 物理宏布局、OpenAI RTL 优化和 Jalapeño 推理系统三项官方报告，复核公开原图、Vega-Lite 图表数据、代码与许可；保留 Nature Addendum PDF 未能完整取得的限制，区分 PPA、推理服务与机器人控制指标。

- 2026-12-25：收录 LeCun 2022 JEPA 自主智能立场论文与 V-JEPA 2024；更新 I-JEPA、V-JEPA 2 / 2.1、LeWorldModel 既有节点并接入 WAM Stage 1，复核原文、官方源码、许可及评测边界。

- 18:48 ingest：核验 BrainCo 两份独立数据集的固定 HF 版本、Parquet/CSV 和实际公开范围，关联具身数据工程路线。

- 18:51 ingest：收录 SteerWBC 论文、官网与浏览器实际 ONNX 推理接口，区分八种论文模式与十种网站配置。

- 18:48 ingest：核读强脑科技 CoMaR arXiv v2、扩展技术报告及 RevoHuman 产品与 SDK，新增论文和设备独立节点，区分名义触觉标定与跨具身验证。

- 18:56 ingest：EMR 查重，复核仍为 arXiv v1；深化 v0.2.10 Revo3、RP Hand 流式、Anchor 1 仿真与 MANO 去穿透，更新表4/5口径。

- ingest：BrainToken 1221 四种检查点、八类模态的推理与产品量化接口；核实四份模型卡/权重元数据、原始文档、许可证和示例预处理，区分旧 Brainμ0、未来 BrainMU 1.0 与实际已发布内容。

- 18:51 ingest：核对 BrainRosetta 公开神经数据目录、访问与许可边界，并收录 Brainμ-MCP v0.5.0 本地分析工具及合成数据验证。

- 19:01 ingest：收录第三拇指感觉表征 Nature Communications 正式论文与补充材料，复算图6配对相关并明确 OSF 开放边界。

- 19:09 ingest：收录 Cognition on Graph，核读正式/预印本及附录，核查官方串行检索、评测输入和 EM 子串口径。

- 18:54 ingest：新增 Spatial Intelligence Handbook，分九轮完成 662 页对应 arXiv v1 全书 HTML 正文核读、分章摘要、工程验收、配套策展；未逐幅核验独立原图或逐篇复读引用论文。

# [2026-12-29] ingest | 补充 Padilla 与 Paxton 七类触觉传感路线 X 原帖

- 意图：关联本次提交的作者 X 发布帖与同文 Article，复核 Substack 原文及作者公司、研究地图，不重复创建实体。
- 关键页：[七类触觉传感路线](../wiki/entities/article-padilla-paxton-tactile-sensing-landscape.md)；[原文归档](../sources/blogs/padilla-paxton-tactile-sensing-landscape.md)。

# 2026-12-29 ingest：Obs2Act 与 DM1-Flash 推理更新

- 独立收录 Obs2Act v1 全文与图表，区分每次尝试和摊销每成功 token；关联机器人执行框架、工具接口与纵深路线。
- DM1-Flash 在 main 已有独立实体，补充 HF README 新增 vLLM-Omni 服务契约；基础模型指针与客户端未变。不重复节点。

# 2026-12-29 ingest：Talk2Switch/SHINE 初步归档

- v2 正文与表图通读；核实原文引用的附录缺失（PDF、HTML、TeX），项目评分 JS 提供真机语音独立试验补充；保持 draft。
- 区分修订目标成功、指令约束、语音管理与问答；官方实现/基准未核实公开。

# 2026-12-29 ingest：Open Agentic Robotics 数据集
- 新增独立节点，固定 v0.1 revision，读取清单、格式、14来源卡与 reader，验证全部14来源清单 SHA 与6项合成读取测试。
- 区分真实、仿真、部分轨迹，训练资格和实际上下文边界，挂载数据管线及纵深路线。

# 2026-12-29 ingest：AdaFF-SLAM 与 SIFT-4D

- 核读 AdaFF-SLAM v1 9页、SIFT-4D v1 14页含附录；比较几何定位和运动精度、模块时序。
- SIFT-4D 固定推理源码与权重清单；28文件语法解析，训练与评测清单未发布，原创贡献无许可授权，未运行。

# 2026-12-29 ingest：HOI-World 与 SplatWorlds
- 核读两份16页全文及附录，记录显式几何和可执行运动不同；区分真实视觉环境扩增、物理间隙及边际加速。
- 官网未开放可执行代码/权重或数据，未独立运行。

# 2026-12-29 ingest：RUA Leaderboards

- 核验四个分榜、固定源码与提交指南；逐样本 CSV 复算、配对差异、25 Hz 等待推进和三套示例校验，区分静态与实时场景。
- 接入 RUA 项目地图、机器人智能体纵深路线 Stage 5；不把榜单成绩等同于受控基准复现或真机结果。

# 2026-12-29 ingest：RUABench v2 与公开评测更新

- 保留现有论文节点；61 页 v2 完整核读，补进新模型评分、时钟有效性、正式私有布局与 CUA 局部 TEST 的边界。
- 73 个实际任务配置逐项核对、12 个 CPU 单测与三个时序 guard 测试通过，未跑 GPU 仿真；更新公开策略与数据许可。

- 2026-12-29 ingest：独立归档 OmniEEG-Bench / EEG-Arena / MIND-EEG 三篇一手论文、固定代码与实际权重，区分离线脑电迁移评测和机器人闭环。

# 2027-01-01 VisionCoder 收录

- 通读 arXiv:2612.48731v1 正文、附录、图表和参考文献，归档物理门控、RLOO、外观奖励消融与仿真转移边界。
- 新建知识节点，补充 RoboSimReady 反链和 Agentic Robotics 路线。
- 论文预告评估器与权重发布，尚未验证对应公开代码；不声称运行复现。

# 2027-01-01 WeaveWAM 收录

- 完整核对 arXiv:2612.48085v1、附录与项目页正文，区分公开前/中训练与内部后训练数据，以及仿真和真机。
- 单卡动作吞吐不等同新策略推理频率，列出峰值显存与刷新延迟。
- 补 Fast-WAM 反链及 WAM 路线，未确认源码权重开放。

# 2027-01-01 TOWER ingest

- 通读论文正文附录、官方项目页与数据卡，核对论文人工标注和公开自动评分协议与证据边界。
- 统计参考实现10项清单校验、32项CPU回归通过；未运行GPU。增加评测选型反链与学习路线。

# 2027-01-01 OpenMotion 收录
- 论文全文及附录、项目页、代码核心合同和配方核读；Table6 4500次聚合复算及2项回归通过；两种子MuJoCo小型示例回放验证一致。
- 补充运控学习路线与全身追踪反链，明确缺少外部权重/模型及真机验证。

## [2027-01-02] ingest | 收录 Bottle Line Counter 的 4,422 B CNN 与整数规则计数

- 原仓库固定 4781743f，核查真实模型尺寸与 codec、1,664 计时记录，区分同一录像与跨产线验证、虚拟计时与实机、参数与 flash/RAM。
- 核查原 C 行为测试 9/9、非 MOT 检测/事件重算；TrackEval 缺失导致原完整 accuracy.json 对照未通过。
- 新增项目实体及原始仓库归档，接入目标检测与模型架构 Stage 5。

## [2027-01-02] ingest | Issue #5407 第四批 B：500 篇论文作者署名

按官方 arXiv 版本、完整标题和 ID 核对具名作者；保留原机构口径，尚缺机构的节点明确标注待核。此 PR 与第四批 A 合计 1,000 个节点，独立文件范围。

## [2027-01-02] ingest | Issue #5407 第四批 A：500 篇论文作者及机构署名

依据官方 arXiv 作者元数据补 500 节点；额外依据同版本原文首页署名字段，给 207 个原缺机构节点补可归一的已注册机构。此 PR 与第四批 B 合计 1,000 个节点；未识别机构仍待核。

## [2027-01-02] ingest | 收录 SKIM 长程机器人智能体上下文选择管理，论文 v2 全文及 RPent 固定源码核查

## [2027-01-02] ingest | 补齐 CS336 Spring 2026 五项作业与课程视频索引，纠正历史清单误标

## [2027-01-02] ingest | Issue #5407 第三批 500 节点署名与机构归属

- 489 个已有机构的独立论文补充官方 arXiv 作者元数据；11 个缺机构论文核对官方 HTML 原始署名（其中 6 个原本也无具名作者）。500 个候选均由缺至少一项变为两项可识别。
- 仅修改署名信息与可追溯出处；已有机构标签在仅作者补录节点未重新审核，不代表全员机构归属完整或同名身份已经消歧。抽样 56 个用官方版本摘要页独立核对标题与作者顺序全部一致。

## [2027-01-02] ingest | 更新 YanLing 双阶段训练、接触修正与仿真校准

## [2027-01-02] ingest | sources/papers/conditional-feasible-motion-families-arxiv-2612-50214.md — 收录条件可行运动族与 G1 感知式足端控制

## [2027-01-02] ingest | 增量核对 FlashMimic 快速配方与 CPU 试玩

- 核对固定新代码提交、45 分钟三种子报告、公开权重版本及部署证据边界。

## [2027-01-02] ingest | 收录 DOTS 人形连续越障

- 通读论文全 8 页和官方项目页，区分仿真结果、可用实现及真机证据。

## [2027-01-02] lint | 全量检查发现 0 个阻塞项和 23 条信息型预警，按已有证据补齐论文对比、评测标题、数据集速查和导航回链，留待复核波士顿动力专利栈

## [2027-01-02] ingest | 更新 MotrixSim 1.1 技术报告、公开 SDK 边界与 CPU 复核

## [2027-01-01] ingest | sources/repos/wmsysid-web-demo.md — 实测浏览器七项自测与参数耦合不确定性复核

## [2027-01-01] ingest | sources/papers/stickrua-arxiv-2612-50021.md — 收录六部件运动程序、条件化跟踪与真机证据

## [2027-01-02] ingest | sources/papers/sceneanything-arxiv-2611-25340.md — 收录可编辑场景重建、独立盲评与官方资产

## [2027-01-01] ingest | sources/papers/specwm-arxiv-2611-26211.md — 收录 SpecWM 速度场验稿、转向修正与流式推理调度证据

## [2027-01-01] ingest | sources/repos/babon-breath.md — 收录 BREATH 数字人体与 MOTOR 肌骨运动分析，核对 416→444 模型版本、许可及验证边界

- 完整核读 MOTOR 工作草稿与 BREATH 技术文档，计数固定版本 XML 驱动元素、运行四项官方数学测试；模型预测不等于照片直接测力或真机运动。

## [2027-01-01] ingest | sources/blogs/transluce-finetuning-effect-prediction.md — 归档微调意外泛化、监督预测与模型回归验收一手证据

## [2027-01-01] ingest | sources/papers/easynav-arxiv-2611-19894.md — 收录 EasyNav 实时导航架构与真机对比、当前安全边界

## [2027-01-01] ingest | sources/papers/agent2body-arxiv-2612-43096.md — 收录通用 CLI 智能体全身控制与仿真证据

## [2027-01-01] ingest | sources/papers/shadowmimic_arxiv_2612_29589.md — 更新 ShadowMimic v2 匹配预算、135 数据活跃系数与真机证据边界

## [2027-01-01] ingest | sources/blogs/wechat_embodied_epoch_optimus_gen3_2027-01-01.md — 收录具身纪元 Optimus Gen 3 解读并核验官方 X 原帖与专利 US20260310299A1，升级唯一实体页 wiki/entities/tesla-optimus.md（确认未开源）

## [2027-01-01] ingest | sources/papers/dive-mapping-arxiv-2612-41852.md — 收录多会话 LiDAR 散度引导建图与秩自适应 PGO

## [2027-01-01] ingest | sources/papers/looped-convnext-arxiv-2612-37755.md — 收录 Looped ConvNeXt 分层共享权重、循环视觉计算与表征

## [2027-01-01] ingest | sources/papers/paper-pear-go.md — 增补 PEAR-Go 模型与数据入口、版本和行数复核

## [2027-01-01] ingest | sources/repos/ewokos.md — 更新 EwokOS 微内核 IPC、异构 CUDA 编译及边缘推理证据

## [2027-01-01] ingest | sources/papers/llada3-live-arxiv-2612-44721.md — 收录全双工语音、异步委派与自投机解码

## [2027-01-01] ingest | sources/repos/native-rua.md — 增补 Native-RUA 模型合集、实时赛道原始计分及训练审计

## [2027-01-01] ingest | sources/papers/ocrbench-v2-arxiv-2501-00321.md — 收录 OCRBench v2.2 双语高难度评测与判分口径

## [2027-01-01] ingest | sources/papers/memor-arxiv-2612-38632.md — 收录 Meta CMU 共享空间记忆、多任务解码及导航证据

## [2027-01-01] ingest | sources/papers/roz-open-source-robot-use-agent.md — 收录 Roz 四基准仿真与信息边界、受限程序、独立裁判及逐题评测

## [2027-01-01] ingest | sources/blogs/bubbdex-reliable-ai-agent-architecture-2026-12-06.md — 通读可靠智能体架构 X 长文全部 11 节、配图与 3 条嵌入推文，升级为 complete 实体页并同步 Harness 概念页与智能体机器人路线 Stage 1

## [2027-01-01] ingest | 收录 LibreYOLO26 独立五任务视觉模型家族

- 官方原文、代码、30个模型卡及许可证、RF100-VL记录核对；补充目标检测与足球感知学习入口。

## [2027-01-01] ingest | sources/repos/meta-infer.md — 收录 Meta-Infer PCIe 长上下文推理、量化通信、KV 布局与 SLO 对照；CPU 合同测试通过，GPU 性能未独立复现

## [2027-01-01] ingest | 更新 CBWBT 全库跨环境比较与六抽样发布快照

- 复用原节点，严格区分作者外部比较、官方 JSON 历史与当前版本、真机证据；未复跑。

## [2027-01-01] ingest | ThinkTime-Bench 实时技能决策评测

- 核对论文 v1 全文与补充材料、官网及官方代码关键入口；记录完全通读与部分读码范围。
- 新增实体，关联实时智能体、动作分块、VLA与控制延迟，挂载 Agentic Robotics 纵深。
- 核对旧 L20 CLI 与论文 H20 档案差异，执行540回合 dry-run 与11项CPU断言；非完整仿真/真机复现。

## [2027-01-01] ingest | sources/papers/qmimic-arxiv-2612-49114.md — 收录 HE-FastSAC 分钟级全身动作跟踪与评测边界

## [2027-01-01] ingest | sources/papers/panoexchange-arxiv-2612-47118.md — 收录多智能体共享全景世界模型

## [2027-01-01] ingest | sources/papers/kinvas-arxiv-2612-44926.md — 收录运动学画布空间对齐与世界动作模型

## [2027-01-01] ingest | sources/papers/goodrua-arxiv-2612-44628.md — 收录机器人使用智能体动态配额与失败态纠错后训练

## [2027-01-01] ingest | sources/papers/anthrovla-arxiv-2612-49157.md — 收录四末端人形全身移动操作与锚定RTC

## [2027-01-01] ingest | sources/videos/gamma-brain-christmas-demo.md — 补 Gamma-Brain 作者圣诞演示原件与证据边界，技术报告及权重待发布

## [2026-12-31] ingest | sources/blogs/matt-mcdonagh-software-engineering-2027.md — 收录 Software Engineering in 2027 原文观点并更新软件工厂与 Harness Engineering；区分预测与实测

## [2027-01-01] lint | 全量检查发现 0 个阻塞项及 16 条信息型提示，补齐已核实的会议字段、论文对比与导航，标注终端语言模型评测

## [2026-12-31] ingest | sources/papers/pact_arxiv_2612_44993.md — 收录 PACT 接触与路径组合感知全身穿越；论文全文与项目页已核对，算法源码和权重未发布

## [2026-12-31] ingest | sources/sites/latent-space-programming.md — 收录 LSP 与权重空间编程对照

- 通读作者 LSP 技术博客和原帖，核对官网仓库，明确其非模型推理实现；与已收录 MIT WSP 去重关联。
- 核查视频物理一致性、仿真动作成对计数、跨模态结果及反馈预算，标注待发布论文/完整代码。

## [2026-12-31] ingest | sources/blogs/yunzhu-li-cost-of-the-next-task-20261230.md — 收录下一项机器人任务的成本

- 核读作者原帖和所附 X Article 全文，整理 time-and-effort-to-skill、长尾恢复数据、仿真保真与成本账本。
- 关联具身评测、Robot Agent Harness、Sim2Real 工作流与纵深路线；区分作者说明性目标、引用实验和编辑者计算。

## [2026-12-31] ingest | sources/repos/lauren-tan-software-factory-components.md — 核对 Lauren Tan 软件工厂原始资料与七个公开入口

- 复用信任金字塔详情页，核对原帖七类工程约束、独立组件版本、许可证和实际文档，区分第三方七步操作建议与内部生产配置。
- 原始大会图表补齐月度 PR 数与贡献者规模；挂载智能体机器人 Stage 1，明确独立验证、真机安全和授权合并边界。

## [2026-12-31] ingest | sources/sites/cbwbt-project.md — 收录启发式学习人形全身跟踪 CBWBT

- 核读单机和跨本体技术博客，固定公开 MIT 源码；区分开发期程序优化和运行时 EKF/iLQR、跨本体测试后修正与真机验证边界。
- 挂载全身跟踪、传统模型控制和智能体机器人入口；核查公开数字和示例测试，不声称复现完整动捕数据。

## [2026-12-31] ingest | OpenHumaniom 与 Humaniom-WBC

- 通读两个技术博客，固定四个仓库与HF公开资源，区分高层WAM、重建标注、WBC和数据工作台；新增两个实体及关联入口。
- 复核CSV、真实部署参考接口与公开权重；WBC合成ONNX8/8，G1契约6/6，未运行机器人。

## [2026-12-31] ingest | XeeVision 官方发布状态复核

- 固定更新版模型卡，记录中英文演示清单差异；仍无权重、代码及技术报告。复用既有节点。

## [2026-12-31] ingest | Gamma-Zero v2 与官方榜单

- 复核论文版本、HumanoidArena 和 LocoManiLab 官网数据，区分 HOI、HSI、总体、DR 与训练协议，保留既有实体。

## [2026-12-31] ingest | sources/blogs/wechat_sourcemind_ruhl_2026-12-31.md — 收录 SourceMind 微信报道及一手项目页/源码仓库（xwzhang221/RUHL，commit ec38d04，MIT 已开源），新建 wiki/entities/ruhl.md，挂载至智能体机器人纵深路线 Stage 2C 并补齐与 Beating Neural Nets with Code / RoboDojo 的互链；核实 46 配置均值 90.66%（过程分，SR 85.19% 无分任务表）、33 运行时模块、deploy.py SHA-256 及与 RoboDojo Agent Track §3/§4 规则差异

## [2026-12-31] ingest | sources/courses/slam-autonomous-driving-robotics-outline-2026-12-31.md — 自动驾驶与机器人 SLAM 八章课程一手资料索引

- 图中 38 个原目录条目拆为 60 个知识点，全部映射相关 75 个去重一手入口；导航纵深 Stage 1 已挂接。
- 核对深蓝学院公开大纲、高翔 SAD 配套代码、原论文和作者教材等；完整课件和视频未访问，归档未通读，PR保留草稿。

## [2026-12-31] ingest | sources/papers/actmirror-arxiv-2612-48047.md — 单目手物联合重建、可编辑 Episode 与仿真复用，CPU及Blender合成例验证

## [2026-12-31] ingest | sources/courses/robot-grasp-learning-outline-2026-12-31.md — 收录八章机器人抓取与操作学习目录的一手资料索引

- 180 个编号末级知识点均匹配至少一个相关原始入口，136 个去重来源；阅读索引见 references/papers/robot-grasp-learning-course-primary-reading.md。
- 已找到高度吻合的深蓝学院敬巍官方公开课纲，并与既有八章枢纽互链；课程原视频、讲义及具体课堂引用仍未取得；目录已核查，原课程通读未完成，保留草稿；来源入口核验非逐篇全文精读。

## [2026-12-31] ingest | sources/sites/mosmos-mossdive.md — 收录 Mossdive 纸飞机及实时交互配套接口

- 核对官方 MosMos 产品正文、MOSS 发布线程十项演示说明、MOSS-Live 1.1 模型和接入指南；明确桌面核心未公开，不将仿真/游戏描述作真机验证。
- 固定 npm 配套 SDK 0.1.0/0.2.0，分别运行官方生成模板契约测试 3/3；新增 [Mossdive 实体](wiki/entities/mossdive.md) 并串联语音交互、Skydive 与 Harness 路线。

## [2026-12-31] ingest | ViDecide 因果视频状态转移与自停决策

- 核读 arXiv:2611.26389v1 28页正文与补充材料，公开官网、源码、模型数据卡；新增唯一论文实体及来源。
- 核验 RoboTwin 700 测试清单及原作者 CPU 配置/规则测试；视频 SSR 与真机执行分开，WAM Stage 1 和智能体规划反馈入口保持交叉导航。

## [2026-12-31] ingest | R² 点云配准中英文官方资料复核

- 复用 arXiv:2612.37025 唯一既有实体，补充官方中文项目页、README、训练耗时与权重版本；论文仍 v1，核心源码和指标未变。
- 相关路线已经挂载，未重复建页；OpenReview PDF 仍 403，未执行 GPU 推理或交互演示。

## [2026-12-31] ingest | Hi-H2H v2 复核

- 更新既有论文节点与项目入口至 v2；全文既有核读，新增摘要与版式、LLM Usage Statement 移除，核心实验数值无变。

## [2026-12-31] ingest | 更新 WISP 正式项目页与附录

- 复核 arXiv 原论文及项目 PDF 新增附录，记录真机 20 Hz 接口、六项网络参数数和评估口径。
- 官方代码权重待发布；保留原节点并更新接触操作路线。

## [2026-12-31] ingest | 小种群 GA 网络拓扑优化

- 核对 IEEE 与 SYNASC 公开作者摘要、DOI；录入独立论文草稿，连接 GA 和模型架构路线。
- IEEE 全文受限，源码未核实，待补全文后转正式。

## [2026-12-31] ingest | XeeVision-1-9B 稀疏视觉模型公开卡片

- 核读官方模型卡与24场景分项，明确权重、报告和推理代码待发布，挂载感知编码路线。

## [2026-12-31] ingest | sources/blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md — 查重确认 AlphaBrain 2.0 已于 PR #5250 入库，补充微信报道核验与 AlphaBrainGroup/AlphaBrain2_0_RoboCasa365（eval-only，memory.enabled=false，replan_steps=15）源码时序图；核实 HF 权重匿名 401、arXiv:2612.45040 被管理员移除（PDF 404），同步更新 paper-alphabrain-2/vla/depth-vla

## [2026-12-31] ingest | sources/blogs/paxton_is_robot_learning_over_2026-12-30.md — 收录 Chris Paxton《Is Robot Learning Over?》Substack 一手原文及 SourceMind 微信编译稿差异核对，沉淀至 wiki/entities/article-paxton-is-robot-learning-over.md 并挂载具身评测/智能体机器人纵深路线 Stage 0（观点文章无配套开源代码）

## [2026-12-31] ingest | sources/blogs/wechat_robotshub_5_computer_robot_projects_2026-12-31.md — 收录 RobotsHub《不用买真机！一台电脑就能玩的5个机器人项目》二手综述，核实 16 条引述并一手溯源通读 ReTrace (arXiv:2610.15814v3，未列出官方代码/项目页)，新建独立论文实体页，更新 paper-harness-vla、agentic-manipulation-policies 与智能体机器人纵深路线 Stage 3

## [2026-12-31] ingest | FlashMimic 无模型全身参考运动跟踪

- 核读 35 页论文与附录、官方代码和仿真权重；核实 1749D 输入、50Hz/200Hz、MFRL 与 WM 比较条件、真机证据和高速预设差异。

## [2026-12-31] ingest | Ultralytics MCP 视觉模型研发工具

- 核对官方远程 OAuth 服务、视觉模型生命周期、客户端配置与技能仓开放边界；挂载 Agentic Robotics Stage 1。

## [2026-12-31] ingest | Instant-RUA、LiveRUA、ain_slam、Yuheng

- 收录程序复用与异步抢占、固定滞后 LIO；更新玉衡多帧因果采样与解析回退。
- WoRV-0、ChangeJEPA 已在 #5340、#5339，避免重复实体。

## [2026-12-31] ingest | WoRV-0 与 MixWorld 独立论文收录

- 仿真监督文本记忆与 Adaptive Keypose、混合虚实数据的动作条件世界模型；核对公开推理与权重边界、真机评测条件、原文与路线页面。

## [2026-12-31] ingest | 收录 HandCrafter 与 ChangeJEPA

- 两篇独立原文通读，核查 HandCrafter 发布边界及 ChangeJEPA 24预测器、几何规划源码，互链与纵深路线。

## [2026-12-31] ingest | GRAM 与 Robota-PD — 收录显式几何关系 VLA 和特权蒸馏 Robot-Use RL 的完整论文与附录，区分仿真/真机评测及尚未公开可运行实现的边界

## [2026-12-31] ingest | sources/blogs/wechat_zanehub_planetary_joint_backdrivability_2026-12-31.md — 收录 Zane Hub #435《为什么行星关节模组反驱性最好？》，新建 wiki/concepts/joint-backdrivability.md 并完成多项一手纠偏（摩擦折算公式倒置、GB/T 41400 张冠李戴、GB/T 30819 过期、Schaeffler CES 2026 卖点反转、MIT Cheetah 0.25 N 归因错误、Unitree G1 拆解速比差异）；无开源仓库发布；已双向互链并挂载至人形整机硬件设计与力矩电机设计纵深路线 Stage 1

## [2026-12-31] ingest | sources/blogs/wechat_zanehub_factory_embodied_robot_routes_cn_vs_overseas_2026-12-30.md — 收录 Zane Hub #434 国内外具身智能机器人进厂技术路线与场景差异对照，回源核对 Figure 02/03 宝马、Agility GXO 10 万箱、Boston Dynamics Atlas HMGMA（补齐 98% 完成率 / 9.5% 干预率 / 三层栈）、Gemini Robotics 2.5 奔驰 PoC、ISO 10218:2025 与国标 GB/T 48316-48317，新建 wiki/comparisons/factory-embodied-robot-routes-cn-vs-overseas.md 并挂载至人形整机硬件设计纵深路线 Stage 6

## [2026-12-31] ingest | Physical2RSI：物理递归自改进证据与 R1/R2 两轮对照

- 通读 arXiv:2610.29677v1 正文与附录，核对官方文献库，资源代码非机器人训练/部署。
- 新建论文详情与三份来源归档，回链 SAIL 研究地图及 RSI Stage 0，区分行为、学习程序与递归因果证据。

## [2026-12-31] lint | 全量健康检查发现 15 条信息型预警，核对 HomeBody 来源、补齐评测和感知回链及页面结构，修正通用验证步骤的缺页误报

## [2026-12-31] ingest | sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md — 收录泊松比《2026全球AI-CAD年终盘点！》二手综述并一手溯源通读 CADFlow (arXiv:2612.41332, MIT 已开源) 与 Parametric CAD Bench v3 (arXiv:2611.02659, Apache-2.0 已开源)，新建两篇独立论文实体页，更新 text-to-cad、pdf-engineering-drawing-pmi-ocr-vlm 与机器人建模数字孪生纵深路线

## [2026-12-30] ingest | BEHAVIOR Humanoid 与 MimicNow 更新

- 新收录 BEHAVIOR Humanoid，论文、三仓和 50 任务数据元信息已核对；沿具身评测与移动操作路线挂载。
- MimicNow 原论文没有新版，现有节点已覆盖核心结果及部分 G1 真机演示；补充精度开关、安装/编译及许可证更新。

## [2026-12-30] ingest | 收录 GenericAgent 自进化智能体

- 论文全文/附录、固定源码与复现实验材料核对；补充分层记忆、上下文、SOP 代码复用与证据边界。
- 4 项 mock loop 断言及 22 网页任务统计复核；未运行真实工具或模型。

## [2026-12-30] ingest | 核对 Heuristic Learning 前置文章与无人机竞速演示线索

- 通读原始 Learning Beyond Gradients 博客、附录、固定版本公开材料；补充现有 Beating Neural Nets with Code 节点，沿用智能体机器人纵深 Stage 2A。
- 演示原帖、真实发布者、评测日志与代码尚未定位，保留待核线索、草稿 PR，不作为已核实成果或真机验证。

## [2026-12-30] ingest | HomeBody 正式论文补录

- 将 9 月项目节点补全 arXiv:2612.36163v1，原文全文、附录和表格核对；补齐作者 Justin Gu、正式结果及与旧演示的证据区别。
- 核对 12-23 固定源码、默认技能与论文差异、真实部署边界；15个核心 Python AST 与 registry/频率断言通过。挂接 Agentic Robotics Stage 2B，修正移动操作页的过期开放状态。

## [2026-12-30] ingest | Xiaomi-Robotics-2

- 通读 12 月 30 日官方技术博客，核对官方仓库与榜单，建立 XR-2 唯一实体、站点与仓库原文归档，连接 XR-1 与 VLA Stage 3。
- 复核 96 条开放任务评分及双机产线吞吐换算，区分演示与定量评测；源码、权重和技术报告待发布。

## [2026-12-30] ingest | sources/papers/heron_e0_arxiv_2612_44790.md — 收录 HERON-E0 统一技能学习

- 39页原文核心正文、官方博客与代码发布状态；核对 N3/G1 部署频率、真实任务数据与官方表格差异；Stage 4 挂载。

## [2026-12-30] ingest | sources/sites/anchor-1-community-projects.md — 收录 Anchor 1 四项社区集成

- 新建 HUA 节点，ATLAS 补表6；复用 Skydive-Humanoid 与 EMR 已有节点，补官方社区集成入口及 HUA 纵深路线。

## [2026-12-30] ingest | sources/repos/touch-in-the-loop.md — 更新 TouchCompass 与 Hephaestus 部分开源状态

- 复用现有论文详情；核对模型张量、七路采集、原仓测试与 HF 快照；训练、推理调度和权重待发布。

## [2026-12-30] ingest | sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md — 收录深蓝具身智能《2027 年灵巧手要铺开，得解决两件事儿》（6 篇复用 / 4 篇新建通读一手全文：UniDex、VideoManip、DexImit、XL-VLA；核实工信部 SJ/T 12353-12357—2026 与 IDC 2.5 万台口径）

## [2026-12-30] ingest | 世界模型导论教材入库

- 核对作者仓库、教材 PDF 版本与许可边界；归纳具身角色与 L0–L7 评测证据阶梯。
- 逐章核读第 1–13 章正文、公式与图表文字；不复制全文或将教材引述视作独立复现。

## [2026-12-30] ingest | Look Ahead Together | 多机器人预测协调

- 通读原文和附录，核对公开单seed权重、重采数据、真实入口与时延预算，新增双臂关联及多机器人纵深。

## [2026-12-30] ingest | sources/blogs/wechat_embodied_epoch_joint_history_2026-12-30.md — 收录具身纪元关节发展史并交叉核验一手来源，新建 wiki/overview/robot-joint-evolution-and-deployment.md 并挂载至人形整机硬件设计与力矩电机设计纵深路线

## [2026-12-30] lint | health-check | 一手资料复核消除全量 lint 的 18 条信息型预警

- 最终全库 0 个阻塞、0 条信息型预警。
- 按官方资料复核 15 个逾期页，修复 3 条结构与评测分类提示。ModSkill 原文与源码复核同步至 BFM 技术地图。
- 验证与逐页证据见 [Issue #3997](https://github.com/ImChong/Robotics_Notebooks/issues/3997)。

## [2026-12-30] ingest | Gamma-Zero | 粗细交互与运动预测

- 通读报告、核实公开仿真权重和源码运行时，重算548项公开成绩，区分 Gamma-Brain 与本报告；新增独立节点及移动操作路线。

## [2026-12-30] ingest | RoboVellum | 交互式机器人全栈手册

- 核查固定仓库与官方指南、运行时入口、PID/LQR教学计算及许可缺口，新增实体。

## [2026-12-30] ingest | MimicDuo | 可微物理长短窗课程

- 原文 v1 §1–8 与附录 A/B；CUDA/ROCm/Metal 入口与部署边界核查，新增独立论文节点及全身动作跟踪、RL 运控路线索引。

## [2026-12-30] ingest | 补充 G1 自由滚动球经典 LQR 仿真案例

- 核对 Miles Miao 12 月 26 日演示与 28 日后续限域扰动结果，归档作者公开文字，更新 LQR / iLQR 工程案例；不将未公开控制设计或仿真性能误作真机验证。

## [2026-12-30] ingest | 收录 FlashNeRD 神经动力学

- 核对论文 v1、Newton Neural 固定实现与 Isaac Lab 3.1 发布演示；独立/混合求解、模型-only 性能与完整 PPO 吞吐分开记录。新增 FlashNeRD 实体与 Isaac Lab/Newton 双向关联。

## [2026-12-30] ingest | sources/blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md — 核对公众号《MiniMax Bunny：注意力约束下的规模化智能》与一手报告 arXiv:2612.13801、公开仓 83d6ef8 及 Bunny 文档；未另建重复实体，合入 wiki/entities/paper-minimax-code.md 并挂载至智能体机器人纵深路线

## [2026-12-30] lint | health-check | 全量 lint 修复 39 条确定性预警，剩余 15 页待时效性复核

- 发现 0 个阻塞、54 条信息型预警。
- 修复论文结构和元数据、Wiki 互链、ECHO 来源更新及巡检误报。
- 剩余 15 条时效性预警，逐项记录在 [Issue #3997](https://github.com/ImChong/Robotics_Notebooks/issues/3997)。

## [2026-12-30] ingest | 补充 Agnes Harness 桌面分发与运行恢复

- 原项目节点更新：核对 0.1.0 公开安装器与 0.1.1 候选、签名更新和活跃任务门控，验证原始源码合成断言，区分发布、上游 CI 和设备端安全。

## [2026-12-30] ingest | sources/blogs/wechat_ai_nomad_shijie_minimax_bunny_2026-12-24.md — 合并升级 paper-minimax-code（补充 arXiv:2612.13801v1 §3.5/§4 实验、Bunny Coordinator Preview 83d6ef8 开源边界与时序图，并区分公众号补充口径）

## [2026-12-30] ingest | 收录 Omni-Agent 任意模态感知与证据复核框架

- 通读论文原文、项目与固定源码，归档 OmniSense-Bench 数据与评分口径；核对任务、清单、运行时及离线单测，区分模型外置工具与机器人实时控制。

## [2026-12-30] ingest | 收录 SimMarketBench 市场策略评测

- 通读技术报告及评分协议，读取固定源码并对账6600局、220份策略，验证复算与单测；记录发布和生成清单哈希差异，明确市场模拟而非现实与真机。

## [2026-12-29] ingest | AMCL 导航定位基础论文与 Nav2 Humble 实现

- 通读 MCL 1999、KLD 2001 与 Robust Mixture-MCL 2001 CMU 作者预印本；固定 Humble 1.1.18 核对运行链、配置、KLD、恢复和 map→odom。区分 Rolling 参数、理论与实际实现，未执行整机。挂载导航 Stage 1。

## [2026-12-29] ingest | 收录单卡 A800 LingBot-VLA 后训练诊断

- 核对固定工程仓、配置、代码与公开度；复算输入/整步计时，区分 BF16 真实训练作者诊断和独立轻量 CPU 验证，保留修复后闭环未测边界。

## [2026-12-29] ingest | 更新 InterHarness 正式论文与发布的数据

- 复用既有实体，核对 arXiv v1、官网更新、HF 固定版本 CSV 全表和抽样 NPZ、公开回放代码；分辨论文生成总量与发布范围、接触/运动学检查及未做下游策略和真机验证。

## [2026-12-29] ingest | sources/blogs/wechat_deepblue_lecun_jepa_10_papers_2026-12-29.md — 收录深蓝AI盘点的 LeCun 团队 2026 十篇 JEPA 代表论文：8 篇复用已有 3/3 实体，新建 Temporal Straightening（arXiv:2603.12231v3，MIT 已开源含 UPDATES.md 复现对照）与 PALM（arXiv:2612.27954v1，一阶增广拉格朗日多重打靶，官方代码待发布），挂载至 WAM 纵深路线 Stage 1

## [2026-12-29] ingest | sources/blogs/wechat_bcihub_neural_engineering_ten_open_problems_2026-12-29.md — 收录郭亮教授在「脑机接口社区」发布的原创战略议题建议稿《神经工程领域十大开放问题》（非学界共识、无开源代码），新建 wiki/entities/neural-engineering-ten-open-problems.md 并与《不断演进的重大挑战》《神经科学前沿十问》双向互链

## [2026-12-29] ingest | 收录 PhyRes 面向控制器的预补偿重定向

- arXiv v1 全文 8 页和项目页；50 Hz 命令、冻结跟踪器、MuJoCo 重锚定和自碰撞解耦。明确 7/7 单腿 Balance 1 与脱绳 Balance 2 失败边界；未见源码/权重。挂载重定向纵深 Stage 3。

## [2026-12-29] ingest | Galbot-RUA 官方仿真榜单及待核流式执行

- 核对官方 JS 数据、四维等权与审计标星、276 条回放清单；区分默认 Score 与 SR 排序、展示样本及本地跨基准线索。团队方法原文待核，保留草稿，挂载智能体机器人 Stage 5。

## [2026-12-29] ingest | 收录 MemSeek 主动搜索与空间记忆 VLA

- 核对 arXiv v1、官方新增图表、38份数据元信息与三任务9951帧实际Parquet；区分47维模型目标/数据记录、初步结果/后续官网对照及可见率/整任务成功率。挂载移动操作纵深。

## [2026-12-29] ingest | Beating Neural Nets with Code 启发式程序策略

- 通读博客及复现附录，公开记录重算 Atari/MuJoCo/ImageNet/Go/CIFAR；实际 CPU 跑 Dex5-S 固定前32个种子的三组回放，区分与作者 GPU 1024 和官方跟踪 RL 不同的任务条件、代码许可和真机边界。

## [2026-12-29] ingest | 神经科学前沿十问的来源核对与草稿

- 核验会务原始日程及现场报道，记录 5+2+3 研究方向，与已有类脑导航、计算及身体感觉表征条目关联；公开完整十问原文缺失，保留草稿。

## [2026-12-29] ingest | 补充 EmbodiChain GS-World 四项球类演示

- 更新已有 EmbodiChain 实体，逐项核对官方完整视频、预测误差与仿真回放；区分乒乓首拍精度和十次接触，记录专用 NDM 复现边界。

## [2026-12-29] ingest | 收录 GenieDrive 4D occupancy 引导驾驶视频世界模型

- 核读 arXiv 正文及补充、CVF 接收版索引、固定官方源代码与权重，区分占用网络吞吐、视频率与第一阶段复现边界。

## [2026-12-29] ingest | Universal Brain Model 正式论文与 OmniEEG-0.1

- 更新 Meta UBM 正式 arXiv 2612.34411v1，复核 59 页正文和附录、公开四种 61k h 子集模型卡与 MIT 源码/非商用权重。
- 收录 OmniEEG-0.1（官方技术页、encoder-only Large、Brain_Atlas 166 维敏感性先验、冻结 readout 排名矩阵、CC BY-NC 4.0），保留单设备与跨设备，模型体积与实际推理资源，以及网页自报/论文主榜的口径边界。

## [2026-12-29] ingest | 收录 BCI2000、EEG跨人跨会话综述和 BCI Competition IV

- 三篇独立详情，核对原文、经典实验协议与源码授权/数据开放边界。

## [2026-12-29] ingest | ASID、SGFT、SimDist — 核对仿真主动辨识、价值塑形与仅微调潜动力学三条真实适配路线，区分公开代码子集与原文真机结果

## [2026-12-29] ingest | 收录 POINSOT 五点仿真训练人形 VLA

- 复核原文 9 页，明确 29+2 维动作、5/50Hz 控制、反馈消融与配对实验，真实楼梯抓取 2/3、人工技能切换及外置里程计，官方代码尚待发布。

## [2026-12-29] ingest | 核读 MMP SGS UWLab 专用 CUDA 移植与原环境验收

- 更新 Metamorphysics 与 SGS 既有节点、UWLab 2.1 归档；固定官方源码与原始报告，区分仿真评测、异构GPU时长和同卡吞吐。两条 X 帖文无法访问；不据此认定移植作者。

## [2026-12-29] ingest | sources/blogs/wechat_zanehub_dexterous_hand_reducer_transmission_2026-12-29.md — 收录 Zane Hub #433《灵巧手的关节传动，未来会更倾向于哪种减速结构？》：新建 dexterous-hand-joint-transmission-selection 概念页（五约束/四减速路线/末端腱绳与连杆/远置与内置/力控耦合），对照 Faulhaber 06/1·08/1 与 Maxon GP 6/8、因时 RH56 手册、Shadow Hand 规格书、ORCA Hand 与 LEAP Hand 论文纠偏三处口径偏差并补全 Omdia vs IDC 2025 出货量口径；交叉 5 个相关概念/总览页并挂载人形整机硬件设计纵深 Stage 1

## [2026-12-29] ingest | 收录 Bloodshot 代码式影视工作室

- 核查 MIT 开源、Blood 固定版本、场景绝对时间与原生运行路径，连入程序化视频工具链，并明确机器人演示与物理验收边界。

## [2026-12-29] ingest | AlphaNIST 与 DexScale 官方代码更新复核

- 复用两篇既有节点，补充 Isaac Lab 3.1 NIST 任务的真实源码与 DexScale 1.1.0 版本差异；ResetBot 无新原文或代码。

## [2026-12-29] ingest | 补充 RoboLive 官方实现、探针权重及异步控制评测

- 沿用已有论文实体，复核 v1 全文与正式源码，补充训练、定位、执行时序及复现边界；区分论文设置与公开实现。

## [2026-12-29] ingest | 收录 MAGI-2 基础音视频模型
- 核对官方报告博客、推理代码、41 分片和许可；明确与旗舰 1080p、世界动作模型及机器人训练的区别。

## [2026-12-29] ingest | 收录小型无人机具身自主观点与 CEFFYL，复核 Phycoder
- 阅读 Science Robotics 正文与补充，复算文献统计；CEFFYL 论文与附录、公开代码及权重/评测集边界；已有 Phycoder 不重复建节点。

## [2026-12-29] ingest | 收录 OmniReset 与 SGS 在 UWLab 2.1 的 Newton 迁移

## [2026-12-29] ingest | sources/sites/roboscience-dodopod.md — 收录机科未来 EaaS 控制台及机器人技能创作入口；控制台访问受限，保留草稿

## [2026-12-29] ingest | sources/repos/awesome-robot-use-agent.md、awesome-rua-paper.md — 核对 RUA 三轴策展目录与 SQLite 资源索引，补充独立实体和学习入口

## [2026-12-29] ingest | RoboDojo Agent Track — 更新独立规则、四维榜单、单 seed 与冻结系统说明，核对最新 MIT 代码与官方论文 v3

## [2026-12-29] ingest | sources/blogs/nikitamounier-reflex-full-duplex.md — 收录 Reflex 全双工动作研究原型与公开分析代码，补充 Versal-4B 500k BF16 新权重

## [2026-12-29] ingest | sources/papers/alphabrain-2-technical-report-202612.md — 收录智平方 AlphaBrain 2.0，核对72页技术报告、记忆时序、80D接口、评测与开放状态

## [2026-12-29] query | 写回机器人 Skill 概念页：用启动条件、执行策略、终止规则和可观测效果解释技能交接，并关联分层强化学习与 Agent Skills 封装

## [2026-12-29] ingest | sources/papers/robotdlss-arxiv-2612-14021.md — 收录 RobotDLSS 参考条件渲染，区分论文与蒸馏速度协议、可访问资源与许可边界。

## [2026-12-29] ingest | sources/papers/location-words-vla-arxiv-2612-23524.md — 收录夹爪相对位置词和无抓取运动数据修复 VLA 空间捷径；原文14页及附录 A–F 已核对，暂无本文可确认的公开实现。

## [2026-12-28] ingest | sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md — 收录 TJU强化学习实验室公众号文章并通读核实三篇新论文（VGG-Flow arXiv:2512.05116v2、Adjoint Matching arXiv:2409.08861v5、QAM arXiv:2601.14234v4）与官方仓（lzzcd001/vggflow 无 LICENSE、microsoft/soc-fine-tuning-sd MIT、ColinQiyangLi/qam MIT），复用库内 Flow Matching 归档，标注 RLinf/RLinf#1811 仍为 open 未合并，新增三篇独立实体页与最优控制全景 query 页并挂载至扩散与流匹配策略及模仿学习纵深路线

## [2026-12-28] ingest | sources/blogs/wechat-alphaist-dexterous-manipulation-2026-review-2026-12-23.md — 收录 Alphaist Partners 灵巧操作 2026 年度回顾，补齐 4 篇一手论文实体（Dex-S0、DaP、EgoMyo 含开源代码核查、Fiber Optic Sensing Glove）并完成纵深路线挂载

## [2026-12-28] ingest | sources/blogs/wechat-datawhale-14-ml-hypotheses-2026-12-27.md — 收录 Datawhale 公众号《机器学习的 14 个关键假设，一篇讲明白！》及配套开源仓库 datawhalechina/key-book（CC BY-NC-SA 4.0），新建 wiki/queries/ml-fourteen-hypotheses-map.md 并挂载至模型架构纵深路线 Stage 0；完成 34 条 arXiv 题录与 6 项关键一手摘要/官方页核验及 Chinchilla 对比规模纠偏

## [2026-12-28] ingest | 收录 DM1-Flash 官方技术报告与模型接口、Nobody WebGPU 虚拟人源码

## [2026-12-28] ingest | 收录 WildTrack3D 米制视频目标跟踪与公开模型数据，区分论文和发布版本

## [2026-12-28] ingest | 收录 Satya Nadella 黄金时代观点文章，核验作者 LinkedIn 全文及 X 镜像

## [2026-12-28] ingest | 收录 iPlanner RSS 2023 与 NVIDIA Microduck 固定行走策略 ToF 避障教程

## [2026-12-28] ingest | 收录 Yiwen Shao 全双工交互 2027 六方向原文与机器人三时钟编排

## [2026-12-28] ingest | 补充 MoMaInf 环境就绪、CoT 标注及 64 场景 Preview 目录复核，沿用已有节点

## [2026-12-28] ingest | sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md — 具身智能研究室年末 39 项目盘点：25 复用既有 canonical 节点，14 新建并通读 arXiv 一手全文（其中 4 项已开源可运行附源码运行时序图），新建技术地图并挂载至 7 条纵深路线

## [2026-12-28] ingest | 收录 DGSfM：v3 全文、ACCV 2026 最佳论文奖、固定源码、深度引导全局 SfM 证据边界

## [2026-12-28] ingest | 补充 ManiCycle 已有节点：LIBERO 三轮评估及真机示范数量边界

## [2026-12-28] ingest | 收录 GroundedRUA、ALK Retarget、RUA-Forget、Seasoned Place 四篇论文，核读正文附录、代码数据、实验边界及关联路线。

## [2026-12-28] ingest | 收录 ETA0 与 LabAtlas，核读完整正文附录、官方源码资产，分别核验机器人后训练与科学证据评测。

## [2026-12-28] ingest | 收录 CFD 仿真知识树：从物理模型、网格与求解到独立工程验证，复算圆管示例。

## [2026-12-28] ingest | 更新 Project SuperDex v1.2.0，核对 Lab beta、CPU训练接口和61个release labs，复验5项recipe测试。

## [2026-12-28] ingest | 收录 DexSkydive H2 双 Sharpa Wave 仿真驾驶舱，区别同名转笔论文，核对两后端并运行 CPU 回归测试。

## [2026-12-28] ingest | 收录 Google OR-Tools，核对 v10.0-rc.1 破坏性变更及实测 CP-SAT、Routing、MathOpt 示例。

## [2026-12-28] ingest | 收录 WSP4VLA：校准配对、跨任务权重更新及技能保持；核对原文与官方源码并复算公开表。

## [2026-12-28] ingest | Snappy & Harambot、XIAO Robot Lab、EAI-Lab：核查仓库文档、关键源码和本地轻量断言，补充设计、控制与教学仿真工程案例

## [2026-12-28] ingest | COLD 与 HyViGS-SLAM：通读原文与项目页，补充真机轨迹修订、异步视觉惯性与高斯建图，官方实现均未核实

## [2026-12-28] ingest | FigArchitect：通读 arXiv:2612.16979v1 36页、官方项目页与固定源码，新增 paper-figarchitect 独立节点；公开源码无明确许可证，离线 smoke 通过。

## [2026-12-27] ingest | 收录 QuadArm-VLA 四足机械臂全身协调与结构化动作接口

## [2026-12-27] ingest | 收录 Ling-3.3-flash 开放权重及混合注意力部署边界

## [2026-12-27] ingest | 收录 DexTutor 自主生成灵巧手示范与冻结判据

## [2026-12-27] ingest | 收录 SeeMo 人体动作与第一人称视频双向世界模型

## [2026-12-27] ingest | 收录 PromptHub 本地 Prompt、Skill 资产管理与只读 MCP 源码边界

## [2026-12-27] ingest | sources/blogs/wechat_guyueju_ppo_quadruped_rough_terrain_2026-12-27.md — 归档古月居《基于近端策略优化的四足机器人复杂地形行走》并核对 7 项一手来源（纠偏非对称 critic、base_com=None、关节重置与摩擦常量、PPO 符号及 rsl-rl 版本差异），同时将 Isaac Lab 默认环境清单挂载至 RL 运动控制纵深路线 Stage 2

## [2026-12-27] ingest | Addy Osmani 大任务工作流：通读12项原帖文字镜像，原站403，复核 Claude Code 官方最佳实践；沉淀需求、验证、权限与风险审阅闭环。

## [2026-12-27] ingest | BBM：通读 arXiv:2612.36600v1 16页技术报告，区分时钟动作集合、共享主干和边缘学习设计与仿真验证；BrainAPI 入口访问失败，待复核。

## [2026-12-27] ingest | CTS-MoE：通读 arXiv:2606.19633v2 正文及附录 A–F，核对地形过渡 jerk、Go1 10/10 长路线与感知路由；项目页 Code (soon)，CoRL 2026 workshop。

## [2026-12-27] ingest | MF-OPD (arXiv:2612.41128) — 主文 v1 核读；§4.1/4.6 所引附录未出现在 PDF/HTML/官方 TeX，保留 draft。

## [2026-12-27] ingest | 12月27日机器人热榜 — R²、SwiftRTC、Hi-H2H、DexTrust、RUA-R1、Motion World Models、SuTaR、ProDigi、DiffTau 9篇独立论文；另 MF-OPD 附录缺失单独 Draft #5189。

## [2026-12-27] ingest | sources/repos/context-mode.md — 本地工具结果索引、上下文节省及 ELv2 边界

## [2026-12-27] ingest | sources/papers/steerwbc-arxiv-2612-40660.md、kit_arxiv_2612_37691.md — 两论文已有，复核主仓与浏览器资产版本及接触指标

## [2026-12-26] ingest | sources/repos/gbrain.md — 跨智能体共享记忆及混合检索，区分原型、正式版和评测限制

## [2026-12-26] ingest | sources/repos/itwalks.md — 收录 Issue #5151，CMA-ES 步态、舵机仿真、硬件未验证

## [2026-12-26] ingest | sources/blogs/openai-skydive-2026-12-26.md — 核对 Skydive 九项入口，独立论文与仓库，补 SuperSONIC 已有节点；区别官方与社区、仿真与真机

## [2026-12-26] ingest | sources/papers/neurocrispr_arxiv_2612_29914.md — 通读 NeuroCRISPR v2 并核对 G-Schur、21项实验与 ProgVLA 子实验资产

## [2026-12-26] ingest | sources/papers/sparsedrivev2_arxiv_2603_29163.md — 新增 SparseDriveV2 因子化词表评分、NAVSIM/B2D 与权重核验

## [2026-12-26] ingest | sources/blogs/wechat_guyueju_smolvla_principles_practice_2026-12-26.md — 归档古月居《SmolVLA视觉-语言-动作模型的原理与实践》并核对 6 项一手来源（纠错作者误写、1:1 交错注意力与 warmup 差异；避开开放 PR #5178 冲突），同时将 SmolVLA 挂载至 VLA 纵深路线 Stage 2

## [2026-12-26] ingest | sources/papers/siglip_arxiv_2303_15343.md — 补齐 SigLIP 原文、Flow Matching 独立实体与 SmolVLA 基座权重接口；ACT/LeRobot 沿用近期已核对节点

## [2026-12-26] ingest | sources/repos/mirrorlife.md — 收录虚拟住宅、独立物理与刚体动作回放

## [2026-12-26] ingest | sources/papers/spatial_coding_first_exam_arxiv_2612_39846.md — 收录 Spatial Coding First Exam 米制原生空间编码评测

## [2026-12-25] ingest | sources/papers/wam_vs_vla_arxiv_2612_41454.md — 收录 WAM 与 VLA 受控比较

## [2026-12-26] ingest | sources/courses/cmu-11768-ai-agents.md — 收录 CMU AI Agents 21 份课件、三份独立作业并补技术流程与纵深导航

## [2026-12-26] ingest | sources/papers/from_parts_to_sim_arxiv_2612_39800.md — 收录自下而上关节资产与物理先验生成

## [2026-12-26] ingest | sources/papers/worldverse_arxiv_2612_39578.md — 收录 WorldVerse 任意视角合成与位姿排序流式世界模型

## [2026-12-25] ingest | sources/sites/xvinavbench.md — 收录人形机器人真实扫描仿真导航基准

## [2026-12-25] ingest | sources/papers/yanling_arxiv_2612_41243.md — 收录接触中心人形技能学习

## [2026-12-26] ingest | sources/repos/grape-devops.md — 收录组织级多 Agent DevOps、事件持久化、技能与质量门禁

## [2026-12-26] ingest | sources/papers/score_smoothing_arxiv_2601_19285.md — 收录 Score Smoothing 原理、记忆评测与源码复现边界

## [2026-12-26] ingest | sources/papers/mora_world_arxiv_2612_40964.md — 更新 MoRA-World 正式技术报告与开源实现

## [2026-12-26] ingest | sources/papers/wedex_arxiv_2612_40532.md — 收录 WEDex 双灵巧手真实智能体评测与工具消融

## [2026-12-26] ingest | sources/papers/certified_sysid_arxiv_2612_33252.md — 收录 H1-2 激励轨迹精度与解耦双证书、辨识和模仿验证

## [2026-12-26] ingest | sources/papers/drivor_arxiv_2601_05083.md — 收录 Valeo.ai 四相机紧凑视觉轨迹规划与独立评分

## [2026-12-26] ingest | sources/papers/awkn_mark_arxiv_2612_41209.md — 阶段级T800移动操作基准及真仿校准、同步评测接口、Awaken-HI开放状态

## [2026-12-26] ingest | sources/blogs/wechat_zanehub_embodied_ai_moat_2027_2026-12-26.md — 收录 Zane Hub #430《2027 年，具身智能公司的护城河在哪里？》：新增 embodied-ai-commercial-moat-engineering-metrics 概念页（六层护城河/LCC与热余量/Weibull与ISO 281 L10/带分母验收指标/有效小时成本/RTY/2025-2027法规时间线），核对 ISO 10218-1:2025、EU 2023/1230、ISO/CD 25785-1、工信部联科〔2026〕285号、Figure BMW 试点、Agility AGLT 与宇树招股书公开口径，纠偏 IEC 62443-3-3 SL2 强制认证与 IDC/SAG 出货归属两处问题；交叉量产工程、测试流程与产业成本页并挂载人形硬件设计纵深 Stage 6

## [2026-12-26] ingest | sources/repos/unity-codex-astra-games.md — 收录 Unity 6 Codex 技能、编辑器工具与独立验证闭环

## [2026-12-25] ingest | sources/papers/mimicnow-2026.md — 更新正式 arXiv、129514 索引及10种子权重

## [2026-12-25] ingest | sources/papers/ma-bptt-arxiv-2612-29267.md — 复核 MA-BPTT 一手资料与现有节点导航

## [2026-12-25] ingest | sources/papers/egoprobe_arxiv_2610_17128.md — 收录第一视角流式长程与精确事件记忆评测

## [2026-12-25] ingest | sources/papers/dreamtamer_arxiv_2612_39173.md — 收录动作条件世界模型可靠性后训练

## [2026-12-25] ingest | sources/papers/ppato_arxiv_2612_41247.md — 收录策略先验轨迹优化，缺参数附录保留草稿

## [2026-12-25] ingest | sources/papers/mda_arxiv_2606_02552.md — 收录混合密度深度估计与飞点边界

## [2026-12-25] ingest | sources/papers/embodiedperf_arxiv_2612_40954.md — 收录具身推理与实时控制系统测量

## [2026-12-25] ingest | sources/sites/isaac-lab-v310-release-renderers-nerd.md — 更新 Isaac Lab 3.1.0 独立渲染与 NeRD 训练核查

## [2026-12-25] ingest | sources/papers/dapr_arxiv_2612_32859.md — 收录 DAPR 密度条件执行与区域参考依赖，主文已读，补充材料未公开核验，保留草稿

## [2026-12-25] ingest | 补充预测编码、互补记忆、前额叶认知控制、后继表示与TTT原始论文

独立 DOI/arXiv 节点，明确理论与具身系统的概念比较边界。五篇可获取一手原文已读；SR 的原作者 MATLAB 仓当前不可取，TTT 正式 PMLR PDF 下载受限；源码及复现边界逐项说明。

## [2026-12-25] ingest | EBKernel Cog-WM | 四篇论文及官方技术报告系列

- 查重后独立收录 PAVE、GLaM、LHMM、Foresight-JEPA 与 Cog-WM 技术路线；统一核对四份官方报告和基准原始提交，区分仿真、真机、公开源码与训练/部署证据。

## [2026-12-25] ingest | 收录 BSC-Nav 类脑空间记忆导航，正式补充 PDF 与数据重新核对。

## [2026-12-25] ingest | 收录 Fast LeWorldModel、V-JEPA Policy、RoboJEPA 三项独立一手资料，接入 WAM 纵深路线。

## [2026-12-25] ingest | 核读 ROS/ROS2、MuJoCo、Habitat、RLBench 及 LeRobot / Isaac 官方文档

- 新增 ROS 2009 与 ROS2 2022 独立论文，升级 Habitat 2019 现有清单页、补全 MuJoCo 与 RLBench 原始论文证据。
- 校正后端兼容、仿真吞吐与真机频率区别；LeRobot rollout 与 Isaac Sim/Lab 官方文档版本复核。

## [2026-12-25] ingest | 更新 OXE/RT-X、Octo、ACT/ALOHA、Diffusion Policy 四个经典节点

- 来源：用户 2026-12-25 17:31 清单（Sentinel_624e582a99d4819187ad7219e8a38de3）。
- 按 arXiv ID 与原有 project/code 查重，复用四个 canonical 节点，不新建重复实体；原有深度路线已包含相应节点。
- 复用四篇原文正式归档，结合当前官方仓库源码补充 RT-1-X 实际动作接口、Octo 统计量及输出 shape、ACT 原版真实环境和 temporal aggregation、Diffusion Policy 实际动作窗口及真机时间戳调度。修正论文实验口径。未下载模型权重或实机复现。
- 相关页原有 CamX/CamUVA 仍为 2/3，OpenReview 原文遭访问限制；不是此次入库独立条目，未改变其原有核对状态。

## [2026-12-25] ingest | 复核 SayCan、CALVIN、LIBERO 与 π₀ 四篇经典机器人学习论文

- 查重：保留四个既有独立 canonical 实体页，不新增重复论文、方法或基准实体；原文完整阅读档案继续保留。
- SayCan：官方桌面 Notebook 的静态检测 affordance 与真机论文逐技能条件评分不同，补源码时序；CALVIN：核准 7D/8D 动作与 30Hz、MTLC 与 LH-MTLC 指标并补评测源码调用。
- LIBERO：补齐 E.4 Fig.21–26 显著图复核与代码版本；π₀：核对 OpenPI 逆时间约定、模型默认维度与配置。
- 皆为原文与公开代码静态核对，不宣称独立训练、评测或真机复现。

## [2026-12-25] ingest | Versal — 官方25页报告、公开4B/9B/16B权重与双相机50×38动作、20D本体接口；9B HF F32文件与BF16描述差异、API权限及非商用许可

## [2026-12-25] ingest | Gamma-Brain — 归档团队 Bench2Dex 原始提交与5200回合聚合结果；技术报告、模型与20Hz真机口径待核实

## [2026-12-25] ingest | LatentSurflo — 双流匹配三维表面生成，区分假设补全、配准精度与网格生成耗时；官方实现和权重待发布

## [2026-12-25] ingest | DexLoop — 更新已收录实体的官方网站仓库、公开汇总实验表及异步架构，区分网站源码与机器人训练栈、三任务周转时间与16独立任务成功率

## [2026-12-25] ingest | Ego2Dex — 完整论文及附录、共享32D手姿潜空间、82D动作与68D服务接口；代码部分开源、权重与原始完整训练未公开

## [2026-12-25] ingest | 收录 C4RT 完整四维重建与跟踪

- 通读 arXiv:2612.29812v1 22 页与附录 A–F，核对官方静态展示仓；模型与权重仍未开放。
- 区分多层交点生成与传感事实，注明首帧真值 Sim(3)、八次采样择优、可见点指标、H200 非实时推理，关联几何重建、感知和 Real2Sim Stage 1。
- 二次核验：Table 2 的时空 Chamfer 指标为 CD4D，推理耗时见附录 A.4 / Table S1；7 个直接关联页面均通过健康度实测，PR 正文逐页列明。

## [2026-12-25] ingest | 收录 Stanford 接触与机器人灵巧性讲座

- 核对官方活动、70:56 录像完整自动字幕及讲者出版物，新增独立讲座节点与视频归档。
- 归纳接触模式、方向柔顺、外在灵巧性、接触收缩不确定性四条研究路线；明确预规划延迟、未发布幻灯片、不同独立研究的评测边界；关联操作、接触丰富操作和 CEER2，挂载纵深路线 Stage 0。

## [2026-12-25] ingest | 收录 PhySpark 物理对齐视频世界模型

- 通读 arXiv v1 26 页及 A–G 附录，与 v2 全文对照，核对官网 Code (soon)、实际静态展示代码与实验。
- 记录11.29小时独立模拟事件、非对称注意力/3D约束、七任务仿真策略81.6→89.9%及冻结骨干对照；区分数据时长、训练耗时与真实控制。

## [2026-12-25] ingest | 收录真人尺度双臂机器人强化学习大回环

- 正式 DOI 10.1002/adrr.202600008，通读出版社 HTML 与官网，补齐两套策略、机械能奖励、50/200 Hz、仿真 9/10 与实机 8/12 圈。
- 区分 MEVITA 基础开源双足与未公开大回环专用控制源码；关联 RL、阶段专家切换、Sim2Real。

## [2026-12-25] ingest | 收录 Panova 1.0 全景图像生成

- 新增论文、项目页及代码归档与独立实体；通读 arXiv v2 50 页，核对推理、门控与 8K 发布边界。
- 关联生成式世界模型与机器人仿真场景生成，区分静态 ERP 视觉与可交互度量世界。

## [2026-12-25] ingest | sources/papers/legged_robots_mission_readiness_scirobotics_2026.md — 收录足式机器人未来十年使命就绪综述，高低层接口及五条工程方向

## [2026-12-25] ingest | sources/papers/litchi_world_arxiv_2612_38163.md — 收录 Litchi World 多尺度智能体仿真白皮书

## [2026-12-25] ingest | sources/blogs/boris-cherny-claude-code-workflow-2026-01-02.md、boris-cherny-claude-code-workflow-2026-12-23.md — 收录两次工作流原帖与验证闭环演进

## [2026-12-25] ingest | EmbodiGrade 正式 arXiv 身份与发布版本复核

- 更新既有独立节点（不重复），两份41页PDF完整提取文本等同；代码分支仅引用链接元数据变化；HF revision未变，补实际split元数据和开放边界。

## [2026-12-25] ingest | 收录 CSG-Nav 置信度感知零样本目标导航

- 新增独立论文节点、三类原始资料归档与零样本导航、深度路线导航入口。
- 区分预印本35页、期刊公开预览、研究源码、真机50次实验；记录量化证据和复现缺口，不宣称实际导航运行。

## [2026-12-25] ingest | Harmonic-Reasoning 独立 OpenPI 阶梯流匹配实现

核对官方仓库核心代码与 GEN-0 原博客；明确异步 cache、动作队列及 ROS2 目标重发频率，CPU scheduler 抽取检查通过，未运行模型或真机。

## [2026-12-25] ingest | 收录 JevBot 一次前向关键帧决策

- 新增独立论文实体、原文、项目、源码和模型归档；挂载 RLBench 和 Agentic Robotics Stage 4。
- 区分 RLBench 仿真 59.1%、RM75 孪生适配后 100/120 真机抓持、单轮模型延迟与整段运行耗时；保留离散索引和版本约束。未实际执行 GPU 或真机。

## [2026-12-25] ingest | WorldRUA 零样本几何世界模型预演与场景记忆

通读 18 页原文与附录，核对公开源码及平台范围、仿真/真机结果与许可；独立实体与来源归档，关联 HERON-WorldRUA 但明确非同一项目。

## [2026-12-24] ingest | 收录 NVIDIA Auto Ontology 官方语义编译与 Text-to-SQL 工具；核对版本、MCP/REST、评测边界及机器人运维数据接口。

## [2026-12-24] ingest | sources/papers/trackwam_arxiv_2611_39292.md — 收录 TrackWAM 论文、Starter v1 推理代码、权重与 ForkTrack 基准，区分完整模型与公开基线及真机控制边界

## [2026-12-24] ingest | sources/datasets/open-robots-glb.md — 收录 30 机器人铰接资产，核对元数据、Viewer 运行时及物理仿真边界

## [2026-12-24] ingest | sources/blogs/wechat_zanehub_robot_dynamic_stiffness_2026-12-24.md — 收录 Zane Hub #428《机器人动刚度有哪些影响因素？》：新增 robot-dynamic-stiffness 概念页（六环归因链/复动刚度/锤击试验/五条改善路径），核对 Pan et al. 2006、Altintas、Harmonic Drive 与 Nabtesco 一手资料并勘误伺服刚度式；交叉静刚度与模态分析页，挂载人形硬件设计纵深 Stage 2

## [2026-12-24] ingest | sources/papers/mosu2_arxiv_2611_11148.md — 复核最新 v3 与项目页，更新既有 MOSU2 节点、版本差异和实验口径

## [2026-12-24] ingest | 4DTac

- 新增独立实体及论文、仓库、站点、模型卡归档；通读论文25页及附录。
- 源码核读区分26维传输/18维实际条件，真实参考服务器仅当前触觉条件化；记录作者报告的显著性、训练先验、许可及部署边界。
- 关联 Flex-π 和 WAM/接触丰富操作路线，保留配对试验的有效分母和真机限制。

## [2026-12-24] ingest | RoLT 已有节点复核：补充本体输入输出、仿真频率计算、PWE消融及CPU动作编解码测试

## [2026-12-24] ingest | WAMology 已有节点的一手资料深入复核

- 保留既有 WAMology 独立详情，补齐 61 页 v1、六轴设计对照和官方互动实验资料。
- 记录 DROID 数据边界、15Hz 动作序列/同步推理、真实 128/160、最佳 checkpoint 与三种子平均，明确网页展示不是开放训练代码。

## [2026-12-24] ingest | sources/papers/confluxnav_arxiv_2612_34907.md — 通读 LightNav-0.5 后训练技术报告，更新公开代码与模型版本及许可

## [2026-12-23] ingest | 复核既有 USB-LiDAR-VL53L9 节点：固定新版仓库，补充公开 PCB、协议、ST 器件范围、第三方验证及开源边界；不重复建节点。

## [2026-12-23] ingest | 复核 AuroRUA 12月22日公开源码与27B权重，更新既有论文节点与RSI路线

## [2026-12-24] ingest | sources/blogs/boris_cherny_software_singularity_2026-12-21.md — 收录 Boris Cherny《We are entering the software singularity》博客全文、配图数据与 X 原帖（status/2135160262756123032），沉淀概念页 software-singularity 并互链软件工程基础/软件工厂/RSI 与 depth-rsi Stage 5（论述文，无配套开源代码）

## [2026-12-24] ingest | sources/models/glm-5-4-model-card.md — 收录 GLM-5.4 循环 MoE、权重许可及 RadixArk 量化边界，核对官方配置及部署技术文档

## [2026-12-24] ingest | sources/papers/mimicnow-2026.md — 通读 MimicNow，核对分钟级 WM 课程、几何屏障、精确数据与真机验证边界，新增独立论文节点

## [2026-12-24] ingest | TokenGeo：收录跨视角稠密视觉检索论文与源码，区分图像排序和度量位姿

## [2026-12-23] ingest | PipeKV 与 ForceSteer：逐层 KV 流水、力觉噪声引导与柔顺控制；原文已读、官方实现未核实

## [2026-12-24] ingest | Katelyn Lesse 多 Agent 系统工程问题

- 作者网站完整文章、相关安全架构原文及 X 官方短帖归因核查；个人观点，非官方产品报告。新节点把运行资源、授权、隔离、监控停止映射到机器人 SDK 验收，并挂载 RSI 治理路线。

## [2026-12-24] ingest | BAAI Thor 谱系批量核对与收录（Thor v4 / Thor2 v1 / Motion2Force v1 / WBI-Arena v2）：升级 3 个既有实体页并新建 WBI-Arena（原 ThorArena）实体页，完成 4 篇全文与项目页核查（均无已发布可运行代码/权重/数据），补齐机构标签、Mermaid 流程图、源码运行时序图不适用说明、交叉引用与纵深路线挂载。

## [2026-12-24] ingest | sources/papers/ma-vla-survey-arxiv-2405-14093v8.md — 查重确认 arXiv:2405.14093 已由 wiki/entities/paper-vla-survey-embodied.md（HMI P071）收录，不重复建页；按 v8 原文（54 页/786 refs/表 I–VIII）、Crossref TNNLS 卷期（vol.37 no.7 pp.3031–3051）与 Awesome-VLA 仓库核查升级元数据、机构标签、流程图、结论与局限，并挂载至 roadmap/depth-vla.md Stage 0；开源结论：综述，Awesome-VLA 仅含文献索引与 JSON（无运行代码、根目录无独立 LICENSE 文件）

## [2026-12-24] ingest | sources/papers/equipment_aware_wheeled_maneuvering_arxiv_2612_30814.md — 收录 SUTD 非完整轮式设备操控论文（arXiv:2612.30814v1），新建实体页与 SUTD 机构注册，并挂载至移动操作与 Sim2Real 纵深路线；核验无官方项目页或开源仓库

## [2026-12-24] ingest | sources/blogs/google-ai-tips-2026.md — 通读 70 条年度技巧，补充独立工作流节点与工程工具链关联

## [2026-12-24] ingest | sources/papers/foundationflow_arxiv_2612_02196.md — 收录双帧 RGB-D 场景流，核对代码及门控资源

## [2026-12-24] ingest | sources/papers/kit_arxiv_2612_37691.md — 收录接触保持视频重定向与可微残差学习，项目待开源

## [2026-12-24] ingest | Mira-Action 与 RUA-Arena — 通读两篇原文，核对官网源码权重和资产；记录实际接口与评测边界

## [2026-12-23] ingest | sources/papers/body_of_thought_arxiv_2612_37604.md — 全身智能体物理推理评测；sources/papers/jepa_dots2_arxiv_2612_36972.md — 物理历史与任务查询分离，均已通读，完整实现未核实

## [2026-12-24] ingest | AstraBrain-Agent 与移动操作 PAC 综述

- 两篇原文全文核对，新建两个论文独立实体；AstraBrain 论文区分已测的并发架构与计划中的三轴对照，论文运行框架未公开。
- PAC 综述区分规划、动作生成、实时控制功能，附录 A–D，项目仓是综述网站而非统一机器人训练代码。分别挂载 RSI 验证与移动操作纵深路线。

## [2026-12-24] ingest | sources/papers/roll_jepa_arxiv_2612_37438.md — 收录 Roll-JEPA（arXiv:2612.37438v1，天津大学/HKUST/SUAT）：将旧节点 project-roll-jepa 升级合并至 paper-roll-jepa 并登记 page-aliases；核对主页、源码 e8c281c 与 ModelScope，判定部分开源（仅 LIBERO base 代码+数据，无权重/增强配方/其他基准/LICENSE）；挂载至 roadmap/depth-wam.md Stage 3

## [2026-12-23] ingest | sources/papers/graphlora_arxiv_2606_07526.md — 收录 GraphLoRA（ACL 2026 Findings，LLMRec 结构感知低秩适配），消歧 arXiv:2409.16670，核对官方源码并记录 README 层号写反、硬编码路径与 MyLinear 漏乘 scaling 等差异；无匹配机器人纵深路线未挂载

## [2026-12-23] ingest | INTACT-Zero
- 通读官方项目页与展示站点核心源码，新增独立详情、原始归档与 INTACT 回链、Sim2Real 纵深路线。区分三任务联合实录和单独的 Luna V3 演示，不将网站仓库写成已开源策略实现。

## [2026-12-23] ingest | Platonic Reasoning
- 通读 arXiv v1 61 页及附录 A–L，固定官方源码与模型卡，补独立详情、PRH 回链和模型架构纵深路线。区分十对映射实验、独立验证配对和 100 对公开权重。

## [2026-12-23] ingest | sources/blogs/visual_looped_transformers_2026-12-22.md — 收录 Maarten Grootendorst 的 A Visual Guide to Looped Transformers（33 张配图、14 条脚注逐条核验），新建 wiki/entities/article-visual-looped-transformers.md（无统一可运行实现），并交叉链接 general-looped-models.md、article-visual-multimodal-generation.md 与模型架构纵深 Stage 1

## [2026-12-23] ingest | sources/papers/adversarial_landing_league_arxiv_2612_22440.md — 收录 6-DoF 种群对抗 RL 行星着陆论文（arXiv:2612.22440），核实 UPM/Arizona/Indra/URJC 四机构与 MIT 开源仓库 RocketNeurons/adversarial-landing-league，新建 paper-adversarial-landing-league 实体页并挂载火箭回收控制纵深路线 Stage 6

## [2026-12-23] ingest | 补充核对斯坦福 CS329Z（2026 秋季）全部 19 讲 Stanford Online 视频与播放列表 PLPRcF5HR02_U（18 支，漏收第 16 场 SWE-bench 客座课 heiGKFgvJvk）、github.com/cs329z 全部 5 仓固定提交与许可证（MIT vs 无 LICENSE），并逐项核验 hw2-submissions 确为 104 道匿名 Harbor 评测题（tasks/manifests/v1 release 三重 1:1 匹配）

## [2026-12-23] ingest | sources/papers/movebench_arxiv_2610_26185.md — 收录 MoveBench 运动健康教练中文 LLM 评分细则基准（Keep × 首都体育学院，arXiv:2610.26185v4），部分开源 80 题 Release 1 子集与生成/校验工具，私有三评委判分未开源；已与 Wan-Move 同名视频基准区分

## [2026-12-23] ingest | sources/papers/johan_arxiv_2610_10512.md — 收录 JoHan（arXiv:2610.10512v1，HKU/UC Berkeley）联合 2D–3D 流匹配手部运动恢复；部分开源（ViT-H/512 step 145k RAW 推理与权重）；新增 wiki/entities/paper-johan.md 并挂入 roadmap/depth-motion-retargeting.md Stage 2 与 wiki/methods/wilor.md

## [2026-12-23] ingest | sources/papers/cores-scaling-embodiments-arxiv-2612-31577.md — 收录 CORES（arXiv:2612.31577v1，Stanford/Princeton），归档论文与官方项目页（Code soon 未开源），新建 paper-cores-scaling-embodiments 实体并挂载至 hub-cross-embodiment、embodied-scaling-laws 与 depth-cross-embodiment Stage 3

## [2026-12-23] ingest | sources/repos/shadowmimic.md — 核查 ShadowMimic 官方 MIT 代码库（PoirotJin/ShadowMimic）并升级 paper-shadowmimic.md，补齐源码运行时序图、21-DoF 关节映射、开源边界及 Real2Sim/BFM 纵深路线挂载

## [2026-12-23] ingest | 收录 AutoKernel DeepSeek-V4.1-Flash 4P4D，核验单机双平台调度及严格 SLO，CPU 规划测试通过

## [2026-12-23] ingest | 收录 Floating-Base Distillation 浮动基蒸馏、技能接口与仿真采样成本

## [2026-12-23] ingest | sources/blogs/deronin-robotics-engineering-roadmap.md — 核对 Ronin 原帖与公开实现，将 ROS 2 录放和 SO-101 示范学习接入既有路线

## [2026-12-23] ingest | sources/papers/martel_arxiv_2612_35454.md — 收录 Martel 原生三维场景生成报告，记录地图编辑证据与源码、权重、数据开放边界

## [2026-12-23] ingest | 通读 Nav2Manip 原文与补充材料，收录 ATM 与 CANF、仿真真实执行协议和部署，挂载导航及移动操作路线

## [2026-12-23] ingest | 通读 DexGO 主文和补充材料，核对实际浏览器双手推理索引与权重，挂载接触操作路线

## [2026-12-23] ingest | sources/papers/lagrange.md — 收录异构 GPU 仿真的拓扑编译、接触池隔离与容量评测，核对公开源码及外部资产依赖

## [2026-12-23] ingest | sources/papers/ura-humanoid-arxiv-2612-29055.md — 复核 URA v2 的真机舞蹈误差、采集与更新预算，归档仅供展示的公开仓库并串联系统辨识与适配路线

## [2026-12-23] ingest | sources/blogs/darkchem.md — 收录 DarkChem 与上海交大 OCSR 服务，提炼文献结构化提取与分层评测，核查邀请码与公开制品范围

## [2026-12-23] ingest | sources/papers/ttt-drive-arxiv-2612-04347.md — 复核 TTT-Drive 全文、场景记忆与评测协议，官方实现和权重仍待发布

## [2026-12-23] ingest | sources/papers/movens-live-arxiv-2612-33213.md — 收录人形全双工语音与全身运动，核对真机证据和部分开放的复现边界

## [2026-12-23] ingest | sources/papers/nablapo-2611-39503.md — 收录 NablaPO，核对 v1 评测口径与当前配方，归档公开代码、受限数据和待发权重

## [2026-12-23] ingest | sources/repos/stereo-vo-twin-vo.md — 复核 MIT 开源的双目里程计与课程，补记 KITTI 01 修复、BA 对照和测试边界

## [2026-12-23] ingest | sources/papers/asyncrua-arxiv-2612-35234.md — 补核 AsyncRUA 配对仿真时钟、冻结模型适配与公开评测资源

## [2026-12-23] ingest | sources/papers/simon_arxiv_2612_35514.md — 复核 SIMON 的首试迁移、公开基准与真机实验，记录官方源码及权重入口的访问结果

## [2026-12-23] ingest | sources/papers/paper-swiftwam.md — 补齐 SwiftWAM 滚动计划、评测协议与公开复现边界，挂载 WAM 和 VLA 纵深路线

## [2026-12-23] ingest | sources/repos/zdtaichu-5-1-4b.md — 复核已有模型节点的评测口径、运行流程与发布许可

## [2026-12-23] ingest | openpilot 1.0：通读官方模型卡与2025世界模型论文，升级既有节点，核对20 Hz模型及100 Hz控制，区分仿真与L2实车使用。

## [2026-12-23] ingest | 收录 DexWLA、MoMaInf 技术报告，核对原文与公开状态；区分策略推理、控制频率和评测证据。

## [2026-12-22] ingest | CoLM / SIMON 两个独立节点：交互场参考、代码式物理验证与评测边界；SIMON 补齐主文、附录A–K与作者博客全文核对。

## [2026-12-22] ingest | 收录 Stereo_VO 双目里程计与 Embodied Studio 仿真评测，核对实现、数据和系统边界。

## [2026-12-22] ingest | AsyncRUA 与 Datum 原生 RUA：调度与脚本监督两条路线；核对论文附录及官方源码

## [2026-12-22] ingest | 通读 LLScenes 与 CoSiT，收录可编辑场景与物理代理/渲染解耦的真实仿真迁移对比

## [2026-12-22] ingest | sources/papers/kodii-rover-navigation.md — 收录视觉路标导航、实车验收及多仓实现的复现边界

## [2026-12-22] ingest | sources/papers/360-jepa.md — 收录全景跨朝向表征学习，核对代码、权重与恢复数据的公开范围

## [2026-12-22] ingest | sources/papers/vistream-mbzuai.md — 收录 MBZUAI 的流式视觉惯性紧耦合论文，对照 RSS 前序初始化并核实 GPL-3.0 源码、外部基准与上游权重

## [2026-12-22] ingest | sources/blogs/wechat-embodied-epoch-robot-data-supply-2026-12-22.md — 收录具身纪元供应链案例，在 Maxinsights 节点补充质检返工与相机轨迹验收口径

## [2026-12-22] ingest | sources/papers/wmsysid-arxiv-2612-25700.md — 复核 WMsysID v1、补齐公开演示资源和部署证据并挂载迁移路线

## [2026-12-22] ingest | sources/papers/rolt-arxiv-2612-30082.md — 复核训练与动作实现差异、仿真对照及代码数据公开与权重待发布边界

## [2026-12-22] ingest | 收录 SilHand 多视角二值掩码人手重建，核对 Clean 与真实分割协议、AMANO 数据格式及推理源码。

## [2026-12-22] ingest | 收录 DexHOI 高速人手交互数据集，核对 400 Hz 采集、三项基准、仿真条件与受控发布许可。

## [2026-12-22] ingest | 收录 Kimodo Qwen Adapter，核对社区文本编码替换、量化显存口径及 SOMA77 到 GLB 动画烘焙

## [2026-12-22] ingest | 收录 CoLa-WAM 论文及官网，解释任务感知视觉压缩、训练期未来预测与动作块推理口径。

## [2026-12-22] ingest | LightNav-0.5 Flash — 核验官方发布视频、八项 SR 与端侧客户端频率，新建独立节点；Flash 权重未公开。

## [2026-12-22] ingest | ExtendBFM：补入 arXiv v1 论文与附录，更新原有节点的输入、数据和评测边界

## [2026-12-22] ingest | ZDTaichu5.1-4B：通读官方技术文章、模型和两类数据，核对后训练和评测入口

## [2026-12-22] ingest | TrustLoco：通读论文，核对 Go2-W 深度退化实验和公开训练校准源码

## [2026-12-22] ingest | 复核 #4823 待办中的 43 页，按论文、厂商文档和固定源码补足原文依据与复现实验条件，区分撤回版本、项目页和软件发布。其余 76 项保留缺项，详见 docs/checklists/node-health-4823-2026-12-22.md。

## [2026-12-22] ingest | 当日机器人热榜：运行时、双目建图与人形重置

- 建立 Native-RUA、SceneFields、AuroRUA、Continual RUA 与 ResetBot 的独立论文详情和原文归档。
- 两项公开实现补运行时序；区分仿真、真机与代码证据。

## [2026-12-21] ingest | 收录 Chaser Robotics 显式智能：参数化技能、物理孪生核验与真机闭环执行

## [2026-12-21] ingest | sources/sites/joyai-embodied-ai.md — 接入京东探索研究院具身智能公司路线，串联 EgoLive、JoyAI-Sim 与两版 JoyAI-RA，补齐导航状态漂移和偏航纠正研究。数据商城需登录，云端评测示例依赖挂载资产，未见完整模型实现与权重。

## [2026-12-21] ingest | 收录 Elad Gil 的 2027 AI 展望

- 区分能力、组织理解和实际部署，补入机器人评测与受控试点判据；将趋势判断与一手实验证据分开。

## [2026-12-21] ingest | 通读机器人前瞻触觉产业访谈，拆解四条路线与整手验收

- 保留七家访谈的证据归属，区分融资统计、测试条件和企业口径；链接触觉知识链和原有项目页。

## [2026-12-21] ingest | 收录 EmbodiGrade 具身泛化基准

- 区分 110 项可获取零样本仿真任务、578 项少样本与双 ARX X5 真机子集；补充评分图、IWDE 与源码时序。

## [2026-12-21] ingest | 收录智元灵渠 OS，核对 Alpha 公开范围与 A2 运控接口

- 对照主仓、训练和部署代码、智元公告与基金会说明；区分 1.0 发布与全栈源码可下载。
- 补充 47×66 观测、12 维腿部动作与 100/1,000 Hz 频率边界，入链 Sim2Real 部署纵深。

## [2026-12-21] ingest | MessyNav 补齐论文与附录通读，校正真机与离线评测口径并接导航纵深

## [2026-12-21] ingest | 收录关节 NVH 台架方法、谐波减速器振动与 PMSM 电磁声振实测

## [2026-12-21] ingest | HOI2ROI：SONIC 潜码纠偏、缺陷感知微调与 G1 搬箱

## [2026-12-21] ingest | PMM：监督跟踪、生成器联训与平地公开实现

## [2026-12-21] ingest | AnyDive — 补 macOS Preview 5、Android 预览与数据边界

## [2026-12-21] ingest | GAF-WAM、Graph2Act-VLA、CoWM 与 SpikeWAM

## [2026-12-21] ingest | GrimoDex、RAC-Nav、SOFT-VLA、GMRM 与腱驱连续体动力学

## [2026-12-21] ingest | COOK-E、PEAR-Go、DirectAct、AnyMotion 官方发布入口复核

## [2026-12-21] ingest | MAGE — 天然标尺、米制尺度估计与单图深度

## [2026-12-21] ingest | 收录 Meta Muse Glimmer 1.5 与 muse-inference

## [2026-12-20] ingest | 收录 Film World Model 动态故事世界与多机位观测

## [2026-12-20] ingest | 收录五个数字人、物理烘焙与游戏开发项目

## [2026-12-20] ingest | 收录 Tasks.md 的文件式看板、迁移与联调使用边界

## [2026-12-20] ingest | 收录 Web-VLA 的互联网视频动作预训练与本体接口

## [2026-12-20] ingest | 收录 AMDA 的 AMD GPU CUDA 兼容计算栈

## [2026-12-20] ingest | 收录蜘蛛网启发的抗损柔性触觉传感论文

## [2026-12-20] ingest | 收录 Google GNM Prediction 并补全 GNM Head 技术报告

## [2026-12-20] ingest | 收录 AGCCD 夹爪与控制器协同设计

## [2026-12-20] ingest | 收录 Raschka 12 月 LLM 研究月报、Qwen4 与 Inkling 循环对照

## [2026-12-20] ingest | sources/patents/us20260394048a1_figure_head_neck_assembly.md — 收录 Figure AI 双足机器人头颈总成申请

## [2026-12-20] ingest | sources/papers/archeone-3d-arxiv-2612-19038.md — 收录指令驱动三维定位，核对源码、模型和评测发布边界

## [2026-12-20] ingest | 收录 LoopDVR 与 COCO 参数显存延迟对照

## [2026-12-20] ingest | 补齐 WayTrace 官方项目页与单次决策样例

## [2026-12-20] ingest | 收录 NVIDIA NOCA 电脑操作智能体与官方白皮书

## [2026-12-20] ingest | 补录 Metamorphysics 0.1.27 软件预览与 CPU 冒烟验证

## [2026-12-20] ingest | 收录哈工大深圳 Σ₀ 双先验人形移动操作论文

## [2026-12-20] ingest | 收录 Zane Hub 第 424 篇：以最小闭环入门机器人

## [2026-12-20] ingest | 收录 12 月 20 日机器人热榜：动作表征、世界模型、物理仿真、灵巧操作和自动采集

## [2026-12-19] ingest | sources/repos/birdview.md — 更新 Birdview v0.5.0 审阅与约束

## [2026-12-19] ingest | sources/papers/shadow_arxiv_2612_18505.md — 补充 SHADOW 真机演示范围及平地参考训练条件

## [2026-12-19] ingest | 收录 NVIDIA SuperSONIC 技术报告

- 通读官方 123 页技术报告 v0，新增独立实体与全身追踪回链；区分策略请求、动作输出、总线频率以及真机评测口径。

## [2026-12-19] ingest | 补齐 RUABench 与 RoboCoEvo 的 arXiv 全文

- RUABench 复用既有详情节点，补论文、更新数据访问状态并核对新的代码快照；RoboCoEvo 将待发布资料卡升级为正式来源和独立详情页。

## [2026-12-19] ingest | 收录机器人热榜 9 篇论文与 AnyDive

- 每项使用独立节点并添加方法页回链。论文正文核对范围与尚未完成的通读范围分开记录；未运行外部代码。

## [2026-12-19] ingest | 收录混合解析可微物理仿真

- 通读主论文和 SuperMimic 背景原文，新增论文节点，更新 MuJoCo Warp 可选步进反传；区分论文章节、公开实现版本和实验边界。

## [2026-12-19] ingest | 收录 MOTIF、URA 并串联五项人形动作研究

- 新增独立 MOTIF 与 URA 节点，复用 MooM、MATCHA、DIRECT；在全身跟踪方法页按数据、生成、适配、调度和闭环执行区分。补齐 MATCHA 的仿真对照。

## [2026-12-19] ingest | 收录 MA-BPTT 多智能体可微世界模型

- 独立论文节点与 BPTT 关联，归档 arXiv v1 全文和作者页，区分模型内训练、物理仿真评测及尚未验证的真机部署。

## [2026-12-18] ingest | 收录新一代 RoboMirage 刚柔体接触仿真

- 新建独立物理引擎节点，回链 RoboScience VLOA；归档官方发布和开环抓取报告，分开解释仿真-真机匹配率、并行仿真吞吐与真机证据。

## [2026-12-18] ingest | 收录 CounterStrike-10K 同步多视角数据

- 核对论文、作者发布卡、目录与读取源码，区分托管的 10K 和 25K 清单。

## [2026-12-18] ingest | 收录抓取与操作八章课表及知识节点

- 建立课表枢纽，复用已有节点，新增位姿估计、抓取、强化学习及操作部署条目。

## [2026-12-18] ingest | 收录 IndoorUAV-v2 室内语言导航基准

- 通读原文，核对 UE5 示例与数据发布边界，接入导航纵深 Stage 4。

## [2026-12-18] ingest | 收录 XSteer 机器人策略可引导性基准

- 核对作者全文、公开执行器和数据版本，加入具身测评纵深 Stage 3。

## [2026-12-18] ingest | 复核 VTA 项目主页与执行证据

- 复用现有论文节点，补作者主页的源码可用性核查、事件边界与反馈频率、真机试验分母，并挂入 WAM 纵深。

## [2026-12-18] ingest | 补齐 Demo2Skill 源码与实验边界

- 复用独立论文节点，归档作者主页和固定源码，补阶段时序、实验分母与 Real2Sim 纵深入口。

## [2026-12-18] ingest | 收录 MooM 和七类机器人触觉传感路线

- 核对 MooM 论文、作者主页及推理源码，补充跨构型适配计时、真实导出接口和重定向纵深入口。
- 归档 Padilla 与 Paxton 的触觉长文及研究地图，补齐硬件选型中的指标口径和覆盖取舍。

## [2026-12-18] ingest | 收录 WMsysID 世界模型系统辨识与 MK1 两类真机验证。

## [2026-12-18] ingest | 收录第二批机器人评测资料，补齐 Cardea、Sage-DexMan、Ora 和 Real2Sim-Anything。

## [2026-12-18] ingest | 更新 InterEvolve 原文与公开代码，独立收录 DeltaSR 视频超分。

## [2026-12-18] ingest | 独立收录 Narcissus 仿真孪生与 SageVLA-D0 高频接触操作。

## [2026-12-18] ingest | 收录 XRetarget 跨人形动作重定向论文与纵深路线。

## [2026-12-18] ingest | 独立收录 Rust 语言官方资料与 Zword 证据可追溯的静态反编译。

## [2026-12-18] ingest | 收录 12 月 18 日机器人热榜的 9 篇论文与 Real2Sim-Anything，补齐正文出处、评测口径和 Mermaid 图。

## [2026-12-18] ingest | 收录 Freefall 语音桌面智能体，核对动作循环、平台限制与数据流。

## [2026-12-18] ingest | 收录 Lightning-LM 激光惯性建图与分块定位，核对官方源码、3DGS 与实验口径。

## [2026-12-17] ingest | 收录 Emelia 人形移动操作训练回路、部署源码与模型。

## [2026-12-17] ingest | 收录 AGenCode 冻结式低层闭环代码策略与实验边界。

## [2026-12-17] ingest | 补录 Amazon FAR-1 Manipulation 官方团队贡献附件，沿用现有节点。

## [2026-12-17] ingest | 收录 ActiveMoMa 验证式主动恢复与公开代码、权重、数据。

## [2026-12-17] ingest | 收录同济 MIAS 双旋转相对位姿论文，区分纯旋转、平移方向和尺度。

## [2026-12-17] ingest | 收录 Ani4D 单目骨骼动画与 PdfCraft 文档工具，区分动画重建和机器人重定向。

## [2026-12-17] ingest | 收录 KV-SLAM 单目稠密建图与性能口径

## [2026-12-17] ingest | 核对 NVIDIA Dex 四库源码、ADEPT 仿真边界与许可

## [2026-12-17] ingest | 收录 AnyMotion 统一轨迹编译、闭环跟踪和浏览器仿真

## [2026-12-17] ingest | 收录 Optimist：跨本体双臂操作的世界动作价值模型

## [2026-12-17] ingest | 收录 HERON-WorldRUA 官方榜单、空仓状态与 InnerLoop 适配器

## [2026-12-17] ingest | 收录 Hyper-INRs 论文与组件源码，补充玉衡公开权重文件与体积

## [2026-12-17] ingest | 直接收录 Ora 官方主页的动作块、时延和 RL 评测说明

## [2026-12-17] ingest | 复核 DINOv3 v1 并补充官方 ViT-S/16 的稠密特征接口

## [2026-12-17] ingest | 收录 SuperMimic 运控八项研究、Persim Labs Human2Sim 与 FAR-1 Manipulation，补充 SuperSafe 和 Ora

## [2026-12-17] ingest | 收录 Cosmos-Latent-Policy、RoboWorld4D；补充 Super Visual Mimic、Roll-JEPA 和宇树 RobotSkills 一手资料

## [2026-12-17] ingest | 核对 Google 生态 AI 开发工具清单，补充独立节点与工具链选型图，区分个人仓库与归档项目。

## [2026-12-17] ingest | 收录 ESEnv-2k 首批 20 类 200 个 USDZ 环境，固定数据版本并补充 EmbodiedSmith 论文与纵深路线。

## [2026-12-17] ingest | 收录 TACT 触觉闭环抓力调节，核对预印本分位数定理、动作块插值与实机结果。

## [2026-12-17] ingest | 收录 BehR 文本世界模型的行为一致性论文、固定版评测源码与四个检查点，补充逐任务回放口径。

## [2026-12-17] ingest | 收录 LoopDrive 选择性循环 Transformer 的驾驶规划，核对源码时序、权重版本及模型效率口径。

## [2026-12-17] ingest | 补充 HeyPCB Explore 硬件地图的实时入口、官方图解和板卡复用核查流程。

## [2026-12-17] ingest | 通读并收录 Physical Intelligence π₁，区分任务时域、吞吐量与未见本体迁移

## [2026-12-17] ingest | 收录 NVIDIA CUDA Cores 与 Tensor Cores 两个概念及官方源码时序

## [2026-12-17] ingest | 通读 Genmo Mochi 2 技术报告，收录世界模型、实机控制接口与评测口径

## [2026-12-16] ingest | 收录 Apollo Cyber RT 官方文档与运行时源码，补齐 Apollo 全栈仓库交叉链接

## [2026-12-16] ingest | 收录 HoloAgent-1 技术报告，区分新版演示与旧版公开代码

## [2026-12-16] ingest | 收录 DriveCache 驾驶视频缓存调度

## [2026-12-16] ingest | 收录 RoboSandbox_API：统一环境接口、两套适配器及 WonderSim 动作回放

## [2026-12-16] ingest | 收录 Steer-S1，核对论文 v2、双系统源码时序及三套权重

## [2026-12-16] ingest | 补灵巧操作分层综述的作者英文 PDF 与 200 毫秒滑移时序

## [2026-12-16] ingest | 更新 DynaMimic：补论文 v2、A3 数据发布与官方评估时序

## [2026-12-16] ingest | 独立收录 Linker LeRobot 与 UniPath，补源码时序与关联页。

## [2026-12-16] ingest | 补 DexForesight v2 原文与真机演示入口，收录灵巧操作分层策略综述。

## [2026-12-16] ingest | 收录 ManimCode 教学动画视觉纠错论文并补验证闭环关联。

## [2026-12-16] ingest | 收录 NavBind 分叉导航指令评测，核对到站率及成对动作结果。

## [2026-12-16] ingest | 扩展 Modern Robotics and Physical AI 课程大纲及选课路线，补九部分 Mermaid 图。

## [2026-12-16] ingest | 收录 Oleg Shipitko 的现代机器人与物理 AI 交互课程。

## [2026-12-16] ingest | 收录具身纪元遥操接管与部署数据回流文章。

## [2026-12-16] ingest | 收录 RUABench 实时动态操作基准、官方评测代码和数据入口。

## [2026-12-16] ingest | 按 v2 更新 Thinker-RSI，独立收录 VLMs That Act 与 MiniDesk 源码时序。

## [2026-12-16] ingest | 收录 Mobius 多智能体工作台：固定官方源码，区分黑板写入与异步投递，明确非商业许可。

## [2026-12-16] lint | 清零 2026-12-16 每日全量 lint 遗留 13 条信息型预警：复核更新 dynaretarget-vs-toporetarget-retargeting、新建 conjugate-gradient-vs-direct-solvers 选型对比页、补齐 9 篇 paper-* 实体对比/评测/结论章节、细化 lint_wiki.py 非具身 autoresearch 边界并补充单测

## [2026-12-16] ingest | 收录 Super Visual Mimic 视觉人形跑酷论文与源码

## [2026-12-16] ingest | 收录 SuperMimic-perceptive，复核 InstinctMJ、Parkour 和 TGI

## [2026-12-16] ingest | 收录 Zane Hub 的 RK3588 机器人主控选型文章

## [2026-12-16] ingest | 收录 Amazon Ora 与 SAID，更新南洋理工 RoMA-27B 官方评测和环境

## [2026-12-16] ingest | 收录 TrackBack 根轨迹锁定与关节参考修正

## [2026-12-16] ingest | 收录 12 月 16 日热榜十项及 AuxGeoWAM，补充 InSpatio-R2S2R 论文入口

## [2026-12-16] ingest | 收录 UniFace Python 人脸分析与推理后端，区分模型许可。

## [2026-12-16] ingest | 收录 PhysGaussian 正式论文、作者仓与 MPM 源码时序。

## [2026-12-16] ingest | 收录 DexNDF 灵巧手几何先验、Sharpa 适配与零样本验证。

## [2026-12-16] ingest | 复核 DexScale 仿真技能演示和官方代码发布状态，更新原节点。

## [2026-12-16] ingest | 收录 TailRemote 原生主机、浏览器会话和基准口径。

## [2026-12-16] ingest | 收录 AnyShot 作者预览，分开记录 50 投演示、G1 动态动作和 A3 定点。

## [2026-12-16] ingest | 收录腾讯 TeamAI CLI 团队资源分发及运行时序。

## [2026-12-16] ingest | 收录 Game Autoresearch Bench 的算力预算、独立重训与评测源码。

## [2026-12-16] ingest | 收录网页版 KartSim 作者仓库、训练指南和 PPO 运行时序。

## [2026-12-16] ingest | 收录 InterHarness 作者项目页与仿真合成数据。

## [2026-12-15] ingest | 更新 WB-RSI 官方代码发布范围与瓶子回放时序，不新增重复节点。

## [2026-12-15] ingest | 收录 NVIDIA nanolize，以冻结行为检查约束仓库重写。

## [2026-12-15] ingest | 收录 Logto 身份认证与 API 授权

## [2026-12-15] ingest | 收录 Redoc CE API 参考文档工具

## [2026-12-15] ingest | 收录 Real2Gym 与 GPT6-real2sim 两项视频到仿真工作

## [2026-12-15] ingest | 收录 InSpatio-R2S2R 双臂工位仿真到真机系统

## [2026-12-15] ingest | 收录 RoboDeploy-0：工业工位的双臂真机与仿真评测

## [2026-12-15] ingest | 收录 Entity3R：端到端实体感知几何基础模型

## [2026-12-15] ingest | 收录 MoRA-World 混合神经仿真与 ABC-Sim 机器人 VLM 后训练实录

## [2026-12-15] ingest | 按原文两部分整理 RUA 的 16 项主线及关联项目，逐项链接独立节点

## [2026-12-15] ingest | 收录 OnCue 冻结全身策略的反馈解耦与精细操作验证

## [2026-12-15] ingest | 收录行星关节力控文章与偏振成像 DOI，补齐 SWAP 作者 PDF

## [2026-12-15] ingest | 收录 Jay Alammar 的图解 Transformer 原文与架构阅读路径

## [2026-12-15] ingest | 复用六个独立节点，更新 Lento 与 OpenSauce 原文、visloc-rs v0.6.0 和三项评测证据

## [2026-12-15] ingest | 收录 Beam Bots 机器人运行时与故障隔离边界

## [2026-12-15] ingest | 收录 SHADOW 地形与接触梯度人形控制，复核 ResSafe 真机对照和项目发布状态

## [2026-12-15] ingest | 收录 Experience-time Scaling 技术报告，区分经验技能更新与基础模型版本及评测口径变化。

## [2026-12-15] ingest | 更新 WorldTruth 两轨评估代码、离线演示和挑战数据发布范围。

## [2026-12-15] lint | 复核 150 个未满分知识节点，补足 20 页一手依据与运行链，归并 5 个重复节点并保留旧详情跳转。

## [2026-12-15] ingest | 收录 InstinctMJ ACP + SuperMimic 社区分支及 BotWorld G1 地形接触数据。

## [2026-12-15] ingest | 收录 12 月 15 日热榜的 10 篇独立论文与公开源码入口。

## [2026-12-15] ingest | 收录 NVIDIA Aerial ISAC SDK：核对官方仓、感知数据与截图的试验范围。

## [2026-12-15] lint | 续查 170 个未满分节点，补核论文全文与官方运行入口并登记剩余证据缺口

## [2026-12-14] ingest | sources/blogs/thedataasset-robotics-data-market-2026-12.md — 通过 agent-reach 通读 @TheDataAsset 英文原文，升级机器人数据市场实体页至 complete (3/3) 并挂载具身数据纵深路线

## [2026-12-14] ingest | 收录 Σ-0：跨示范来源的人形灵巧全身操作、G1 真机评测与动作块接续。

## [2026-12-14] ingest | 收录 GeoAct 显式几何动作解码论文

## [2026-12-14] ingest | 收录 Residual MPC 正式 DOI、预印本与作者视频

## [2026-12-14] ingest | 收录 The Robotics Data Market，区分英文原文入口、中文译介与市场判断

## [2026-12-14] ingest | 收录人形机器人自平衡轮骑行论文

## [2026-12-14] ingest | 更新 Anchor 1 部署源码与权重发布，补控制时序

## [2026-12-14] ingest | 收录 OpenUI 流式界面与 React 源码时序

## [2026-12-14] ingest | 收录经典逆运动学文献，补 Mink 与 Pinocchio 的固定源码时序。

## [2026-12-14] ingest | 收录 Mini Cheetah 阻抗匹配与助跑跳跃论文，补充关节扫频工程案例。

## [2026-12-14] ingest | 收录 3D Coding 综述，补充仿真资产的反事实可编辑性验收。

## [2026-12-14] ingest | 归档 ICLR 2027 高分论文复盘，补独立论文节点

## [2026-12-14] ingest | 收录采样式运动动力学规划 Science Robotics 观点

## [2026-12-14] ingest | 复核 Touch in the Loop 三频触觉闭环与真机消融

## [2026-12-14] ingest | 收录 PATH-Net 越野遥操作偏好

## [2026-12-14] ingest | 复核 PROOF 足式感知回退原文与固定源码

## [2026-12-14] ingest | 收录 Lento 1.0 技术报告与 RUAInfer

## [2026-12-14] ingest | 收录 OmniFabric 裁片纹理重建

## [2026-12-14] ingest | 收录 AnyFlow 2.0 分布轨迹回归蒸馏

## [2026-12-14] ingest | 收录 WholeDex 全身灵巧交互生成

## [2026-12-14] ingest | 收录 Toru Lin 固定式机械臂工位搭建指南

## [2026-12-14] ingest | 复核 WM4VLA、CanonMimic、MIRACLE 和 Plumb，新增 RoboRookie 独立节点

## [2026-12-14] ingest | 收录 12 月 14 日机器人热榜：Plumb、OpenSauce、L2M-RC

## [2026-12-14] ingest | 收录 Hypervolve M-RSI 与 RSI-Compass，区分双循环、一次改进及留出递归协议

## [2026-12-14] ingest | 收录 Grog3D（arXiv:2612.16782v1）：稀疏无位姿照片的场景补全，核对源码与非商业许可

## [2026-12-14] ingest | 通读具身智能仿真分层原文，更新仿真三层概念、源码调用与 Sim2Sim 对照口径

## [2026-12-14] ingest | 更新 SimReady Central 官方抓放教程、资产验收与当前提交入口，复用原节点

## [2026-12-13] ingest | 收录 4DAnything（arXiv:2612.02443v2），核对官方推理入口、权重与评测口径

## [2026-12-13] ingest | 收录 EvoTrias（arXiv:2611.15309v2）与 FAST-Evolve 官方实现，区分论文指标与源码行为

## [2026-12-13] ingest | 收录 OhMyGame 开源游戏创作与试玩工作台

## [2026-12-13] lint | 每周审查全量 36 条成长路线与 41 家公司/7 家实验室路线：修复 Stage 0 错位、反引号排版缺陷与 VINO 开源边界口径，补齐 115 个 3/3 新节点与 11 项公司路线里程碑，并刷新 35 条纵深路线 1985/1985 (100% 3/3) 健康度台账

## [2026-12-13] ingest | 核清三项未满分论文的一手全文与评测边界

## [2026-12-13] ingest | 按公众号原刊正文与 FlexGlue 附录完成五页健康度复核

## [2026-12-13] ingest | 收录 AgentMimic 并补齐 Any2Any 与 TRACE 的跨具身控制原文及实现证据

## [2026-12-12] ingest | 12 月 13 日机器人热榜 — 九篇论文与 Microduck Playground 分别收录，核对三项源码入口

## [2026-12-12] ingest | sources/blogs/deeplanauto_transformer_2026.md — 按 arXiv 身份收录 Transformer 架构十篇一手论文

## [2026-12-12] ingest | sources/papers/motion2force_arxiv_2612_12764.md — 收录按动作相位生成双手力轨迹的全身控制论文

## [2026-12-12] ingest | sources/papers/bodyharness_arxiv_2612_16041.md — 收录 BodyHarness，核对 iGPC、动作预演与真机表格不一致

## [2026-12-12] ingest | 收录 NVIDIA × Sharpa 的 Newton 水弹性触觉仿真，区分传感器回放、仿真训练与真机插装

## [2026-12-11] structural | docs/style.css & docs/company-roadmaps.json — 修复公司技术路线图高亮节点压住左侧标签列并更新英伟达 2026 年 4 月后七条主线 25 个节点

## [2026-12-11] ingest | 批 13B：补齐剩余 564 个 paper-sa 实体源码运行时序图并核验原文通读与阅读骨架健康度

## [2026-12-11] ingest | 批 13A：补齐非 paper-sa 剩余 377 个实体源码运行时序图小节并修复 468 节点及一跳阅读骨架与已核验原文通读状态

## [2026-12-11] ingest | 公司路线新增阿里巴巴（Alibaba）并补齐 RynnVLA-002、ABot-PhysWorld、DreamX-World 1.0、RynnWorld-Teleop、ABot-AgentOS、EgoAlign、RynnUnify、RynnWorld-Latent 等全部相关节点至 3/3 健康度

## [2026-12-11] lint | 清零全库全部信息型预警并通读原文升级 PR #4722 节点健康度至全量 0 阻塞 / 0 预警

## [2026-12-11] lint | 每日全量 lint 自动修复 243 个陈旧时间戳、6 个知识链枢纽回链与 1 篇综述结论区块（信息型预警 313 → 71）

## [2026-12-11] ingest | 批12B：推进后500篇实体源码运行时序图，并补全53个一跳关联节点骨架与一手原文核验

## [2026-12-11] ingest | 批12A：推进500篇实体源码运行时序图，并补全163个一跳关联节点骨架与一手原文核验

## [2026-12-10] ingest | sources/repos/ — 完成 PR 4715 全部 173 个新增仓库与 23 个复用/关联页一手核对、流程图/源码运行时序图补齐，变更页与索引关联页全量 3/3

## [2026-12-10] ingest | 按 22 类为 242 个唯一 GitHub 仓库关联独立详情，复用已有节点并校验一一对应

## [2026-12-10] ingest | 收录 Forget-Me-Not 人形长时视觉记忆

## [2026-12-10] ingest | 收录深蓝AI端到端驾驶路线解读，补建模与闭环验收对照

## [2026-12-10] ingest | 收录微软 Freehand、模型规模反转与源码运行时序

## [2026-12-10] ingest | 收录 SLAM-All-In-One 中文资料汇编与配准示例边界

## [2026-12-10] ingest | 收录机器人使用智能体 RUA 概念与一手论文对照

## [2026-12-10] ingest | 收录 TouchWAM，核对视触觉三流模型、公开数据与真机评测

## [2026-12-10] ingest | 收录 VLM 可解释性教程、官方实验源码时序与证据边界

## [2026-12-10] ingest | 收录 MobileRUA 论文、两级原语源码时序和仿真评测数据

## [2026-12-10] ingest | 收录 MIT 人形机器人视觉闪避与姿态恢复，区分预计接触时间与处理延迟

## [2026-12-10] ingest | 收录廖洽源 SuperMimic 作者访谈，补充任务建模、恢复时域与交互数据边界

## [2026-12-10] ingest | 推进第11批500个实体节点源码运行时序图（含76个可运行开源仓真实时序图及424个不适用原因核实），补全一手来源归档与1-hop关联邻居页面健康度

## [2026-12-10] lint | 修复知识详情表格的货币符号、列数与转义问题

## [2026-12-10] ingest | 收录 NVIDIA NemotronLabs VoiceChat v2、工具指标和推理时序

## [2026-12-10] ingest | 收录 Phycoder 与 WorldScape 3.0 原文、证据边界及预览时序

## [2026-12-10] ingest | 完成 Batch 10 共 500 个实体节点源码运行时序图、原文通读校验与全量 1-hop 关联页（51/54 可修复页、1-hop 并集 805/806 页）3/3 健康度修复

## [2026-12-10] ingest | 收录 Zero-Tracker、可信执行综述、Φ-WAM、HuScale、Scene-Designer、MARS，更新 DriveSTA 与 Spark-H3

## [2026-12-10] ingest | 收录 AutoStageRL 人类视频分阶段奖励与跨本体移动操作

## [2026-12-10] ingest | 第九批核对与补全 200 个 wiki 实体节点（全部达标 3/3 健康度并补充基于已核验源码或原文核查的源码运行时序图），同步补全第八批与第九批共 794/799 个一跳关联知识页至 3/3 满分（剩余 5 篇为真实闭源或付费墙受阻来源：HWM-0、DeepSeek Harness SuperAgent 与 3 门付费课程摘要）

## [2026-12-10] ingest | 收录 Science Robotics 机器人学习从行动到交互的观点

## [2026-12-10] ingest | 第八批 100 个源码/论文条目一手资料与源码运行时序图核对（含纵向路线挂载）

## [2026-12-10] ingest | 收录 MimicPhys 执行感知视频动捕与 RefHead

## [2026-12-10] ingest | 第七批 50 个源码/论文条目一手资料与时序图核对（合并 5 处重复策展页，更新 7 条纵深路线）

## [2026-12-10] ingest | 收录 Dex-DAgger 主动手套纠偏与交还控制

## [2026-12-10] ingest | 收录 onetake 一镜到底动效与验收脚本

## [2026-12-10] ingest | 补齐下半年动作重定向成果的纵深路线入口

## [2026-12-10] ingest | 补充 LocoManiLab 的具身模型测评路线入口

## [2026-12-10] ingest | 收录下半年动作重定向选型与独立项目

## [2026-12-10] ingest | 收录 NVIDIA cuGeo 地理空间库与真实发布边界

## [2026-12-10] ingest | 收录 Paras Chopra 非步行物体强化学习原片

## [2026-12-10] ingest | 收录 NVIDIA SRL ICLR 2027 VLA/WAM 研究现状与基准比较

## [2026-12-10] ingest | 收录传统工业机械臂六步作业与验收流程

## [2026-12-10] ingest | 收录全板载导航、WorldTruth、Sight-RLT、Modo 与 OlympicBench

## [2026-12-10] ingest | 收录 12 月 10 日机器人热榜十项研究与项目

## [2026-12-10] ingest | 收录 MiniMax Code 技术报告与公开运行时

## [2026-12-10] ingest | 收录 EchoNav 原文与时序占用补全评测

## [2026-12-10] ingest | 复核 Embo-Harness 的公开源码与实验口径

## [2026-12-10] ingest | 收录 Atomic Chat 本地推理与 8 GB 显存基准

## [2026-12-10] ingest | SRL-MPC：补核 NeurIPS 2026 论文 v2、真机配对评测与源码开放状态

## [2026-12-09] ingest | 收录 Lean 4 语言与 CADE-28 系统论文，核对 v4.36.0 批处理检查路径并关联机器人动作契约

## [2026-12-09] ingest | 收录 ECCV 2026 FoundationGeo，核对逐像素校准、焦距消融、官方评测源码与模型版本

## [2026-12-09] ingest | 收录地平线 HWM-0 官方项目页、发布仓库和 RoboDojo Preview 模型资产；技术报告待发布，保留草稿

## [2026-12-10] ingest | 收录 NVIDIA Triton Inference Server 官方文档与 r26.11 请求调用链

## [2026-12-10] ingest | 收录 MIT FormalGen：物理机制的形式化组合、Lean 证明与有限元验证

## [2026-12-09] lint | 复核 NVIDIA Physical AI 工具链技术地图：补齐官方原文，区分策略评测、SIL/HIL 与车队仿真

## [2026-12-09] ingest | 闭环协变量偏移 — 基于 DAgger 原文建立概念页，补充恢复数据与闭环评测要点，挂载模仿学习 Stage 1。

## [2026-12-09] ingest | 补入潜在动作模型独立概念，复用论文原文归档并链接 WAM 入口

## [2026-12-09] ingest | 收录 AdaRSI，核对按需适配、仿真对照与真机恢复

## [2026-12-09] ingest | 收录 Fotor Agent，区分代码生动态图形与独立 Code2Video 论文

## [2026-12-09] ingest | 收录 Genie Master-Harness 论文，核对 EEP、多机真机试验和仿真复测

## [2026-12-09] ingest | 分别收录尺度敏感打散、Nemotron-Cascade、MSA 与 ACORN

## [2026-12-09] ingest | 复核第六批 162 个直接关联节点，补齐一手资料与运行说明

## [2026-12-09] ingest | 第六批核查 50 个高入链条目的一手资料、官方源码与运行时序，补齐实验边界、缺项及纵深导航

## [2026-12-09] ingest | 收录 SParseToBody 稀疏全身控制与仿真演示

## [2026-12-09] ingest | 收录 Kairos 3.2 技术报告、开源权重与 Kairos-Data

## [2026-12-09] ingest | 收录 Terminal-RSI 论文及官方配方，区分严格完成和过程得分

## [2026-12-09] ingest | 收录机器人关节模组尺寸链设计与校核

## [2026-12-09] ingest | 收录 Ψ0.1：短期视觉引导、五项例程与开放资产

## [2026-12-09] ingest | 补核 RoMAN-Flow 的在线离线 RL 对照及视频接触技术地图

## [2026-12-09] ingest | 核对 RoMAN-Flow 原文、源码与仿真实机评测

## [2026-12-09] ingest | 收录智元 BEE：逐维干预计量、真机后训练与产线证据边界

## [2026-12-09] ingest | 核对约束控制技术地图的 11 篇原文与关联节点

## [2026-12-09] ingest | 更新 FAST-LIVO-RS 代码发布状态与 SeeingTouch 齿轮实验口径

## [2026-12-09] ingest | 收录 Robota-RSI 共享框架预训练、整合与目标后训练

## [2026-12-09] ingest | 收录 Open X-Simulation 仿真轨迹协作征集

## [2026-12-09] ingest | 收录 LuBan、独立运控项目、SAM1K 与 CIO-LIO，更新 RoboMo 和 Atlas 原文

## [2026-12-09] ingest | 收录 WE-Dream：潜动作预训练、混合路由与人形闭环证据

## [2026-12-09] ingest | 收录 NavRelay、DrakeWarp 与 ICF 原论文；补核 Fast-RUA 动作数据和新增权重。

## [2026-12-09] ingest | 收录 12 月 9 日机器人热榜十项：九篇论文和一个移动操作硬件项目，区分仿真、真机与发布证据。

## [2026-12-09] lint | 每日全量 lint：清理 16 篇陈旧页面时间戳、补齐 4 篇论文实体缺失对比/结论节与 3 篇枢纽回链，并将 mjModel/viewer 纳入高频术语豁免，全库 0 阻塞 / 0 信息型预警

## [2026-12-09] ingest | 收录 Generalist GEN-1.6 并更新公司路线

## [2026-12-09] ingest | 收录 CURRY 并区分 Isaac Gym、MuJoCo 和 Unitree G1 评测

## [2026-12-08] ingest | 独立收录 RESET v3，并关联已有 BennuFork 节点

## [2026-12-08] ingest | 补录 DexRemo 正式 DOI、作者元数据与 R2 遥操源码

## [2026-12-08] ingest | 收录 RevolveVLN 演化式自中心导航记忆与官方发布边界

## [2026-12-08] ingest | 收录机器人低延迟推理部署与 GPU 性能排障速查

## [2026-12-08] ingest | 收录 Nsight Compute 官方文档入口与 CUDA 内核排障流程

## [2026-12-08] ingest | 收录 NVIDIA Nsight Systems 官方指南与机器人推理排障流程

## [2026-12-08] ingest | 通读 Structure over Reasoning v1，补充导航重跑与真机证据

## [2026-12-08] ingest | 收录 Strata 消费级硬件本地模型推理

## [2026-12-08] ingest | 收录 EMR v0.1.9.1 对 RP1 和 RP Hand 的支持范围

## [2026-12-08] ingest | 复核 EgoHTR v2 与公开重建、G1 重定向产物

## [2026-12-08] ingest | 收录无问智科 InfiniSim 按需仿真与具身评测

## [2026-12-08] ingest | 收录千寻智能 Spirit v1.8 数据效率和真机评测

## [2026-12-08] ingest | 收录 MIT RoboBuilder 软硬件协同设计与真机视频反馈

## [2026-12-08] ingest | sources/blogs/anthropic_fde_agent_playbook_2026_12_07.md — 收录 Anthropic 企业智能体五阶段交付方法；原文未提供配套可运行源码

## [2026-12-08] ingest | 收录上海人工智能实验室 PAI-Router 物理 AI 模型服务路由平台

## [2026-12-08] ingest | 收录 Interoperable Context 公开信，区分可复用上下文和平台内部状态

## [2026-12-08] ingest | 收录 From VLMs to VLAs 作者教程与动作分块 CPU 实验

## [2026-12-08] ingest | 收录 Pixelcore 像素游戏与动画 Agent Skill

## [2026-12-08] ingest | 补齐 ReMoMask-2 原文、固定权重与单阶段推理时序

## [2026-12-08] ingest | 收录 ReMoMask 第一代论文、开放权重与实测口径差异

## [2026-12-08] ingest | 按一手资料同步 RoboParty Lab / Party OS 五方向路线与发布边界

## [2026-12-08] ingest | 收录《AI学》双册教材、互动实验与 PDF 构建流程

## [2026-12-08] ingest | 核对第五批关联节点原文并归并 Dreamer 重复索引

## [2026-12-08] structural | 第五批 50 个节点补充源码时序、原文证据与工程边界

## [2026-12-08] ingest | 补充 Agentic Data Curation 基线与上游更新

## [2026-12-08] ingest | 补充 PEAR 推理预算与延迟口径

## [2026-12-08] ingest | 收录 Omni-Reason 通用视频模型及 170 类任务评测口径

## [2026-12-08] ingest | 收录 MOSS-Live 全双工实时交互系统

## [2026-12-08] ingest | sources/sites/sunday-robotics.md — 公司路线新增周日机器人（Sunday Robotics，https://www.sunday.ai/blog），新建公司与 ACT-1 实体页，合并重复策展占位页并补齐全部相关节点至 3/3 健康度

## [2026-12-08] ingest | 收录 Datawhale How-Agentic 智能体设计教程与双臂装盘实验

## [2026-12-08] ingest | AFP：收录对抗力先验、A3 Ultra 越障与仿真消融

## [2026-12-08] ingest | 基础模型的物理对齐：收录 YY时间全文观点与物理干预验收

## [2026-12-08] ingest | MoGe-4D：更新既有独立节点的 arXiv v2 原文与开源状态

## [2026-12-08] ingest | 收录 GenLPO：用生成误差构造驾驶世界模型的局部偏好对

## [2026-12-08] ingest | 收录 Proteus 穿衣人体模板对齐与合成数据引擎

## [2026-12-08] ingest | 收录 HABIT 人机交互数据、真机评测和双臂策略训练源码

## [2026-12-08] ingest | 收录 Fast-RUA 论文、3D 工具与后训练实现、权重及 Action SFT 数据

## [2026-12-08] ingest | 收录 DejaVenu、AgentHOI、Luban、DexRetargetBench，核对 SnowBall 并更新 Anvil-RT 权重

## [2026-12-08] ingest | LoEI 具身智能分级：更新 arXiv v2，复核作者审计仓的固定版本

## [2026-12-08] ingest | 复核 Discrete Forcing，补 RoboTwin Clean 50 源码与评测入口

## [2026-12-08] ingest | 复用 Mundo 节点，补论文评测和公开推理时序

## [2026-12-08] ingest | 收录 ExtendBFM：交互感知的人形全身控制

## [2026-12-08] ingest | 复核安全条件化动作跟踪：补仿真指标口径和 ONNX 部署时序

## [2026-12-08] ingest | 收录 NVIDIA Halos 物理 AI 安全平台与 Outside-In 开源蓝图

## [2026-12-08] ingest | 收录 12 月 8 日机器人热榜十篇论文，核对源码与评测口径

## [2026-12-08] lint | 分类治理 6 项高频术语预警（新建 3/3 健康度概念页 wiki/concepts/mano.md 及原文/官网归档；ANYmal/bpy 归入已覆盖表；BSD-3-Clause/mixed/Simple 归入停用词并补齐 pytest 单测），全库达到 0 阻塞 / 0 信息型预警

## [2026-12-08] lint | 每日全量 lint 巡检与确定性修复：补齐 3 篇 paper-* 三段式与 1 篇结论、7 篇评测/感知枢纽回链、1 篇 §5 局限与 72 篇来源一致页面 updated 时间戳（信息型预警 89→6 条，0 阻塞）

## [2026-12-08] ingest | 收录 Stanford Live Imitation 在线双臂模仿学习论文

## [2026-12-08] structural | 通读 #4585 中余下 36 篇论文的正文与方法相关附录，补齐原文归档及实验核对。Argus 补充方法和 NAVSIM 官方附件均已补录。

## [2026-12-07] structural | 延续 #4580 核对下一批 100 页。补源码时序、阅读骨架和原文归档，保留未完成项及复核范围。

## [2026-12-08] ingest | 补齐 SO-101 Bench 与 NVIDIA Sim2Real 实训的一手资料及源码时序

## [2026-12-08] ingest | 收录 JoyAI-Sim：真机、仿真与人类演示的双向转换

## [2026-12-08] ingest | 基于 NVIDIA 一手资料补齐 GR00T-Dreams 蓝图与源码时序

## [2026-12-08] ingest | 添加大语言模型类人认知偏差论文书目与题库核查（草稿）

## [2026-12-08] ingest | 将 JoyAI-RA 0.1 策展节点补齐为原文核验的论文详情

## [2026-12-08] ingest | 复核 RoboHarness v3、ECCV 工作坊奖项与官方仓发布范围

## [2026-12-07] ingest | 收录 DisasterWorld 灾后多机器人幸存者搜寻基准，核对指标与资源开放状态

## [2026-12-07] ingest | 收录 FlashRobo：核验技术报告与 256k 附录，补充推理加速和评测运行时序

## [2026-12-07] ingest | AgentGarten：复核 arXiv v2、流式神经渲染源码和公开边界，补齐相关页健康度

## [2026-12-07] ingest | 补录 Click-and-Traverse 官方项目页，复核 arXiv v2 与 G1 部署时序，区分公开权重和论文实验范围

## [2026-12-07] lint | 复核第三批 100 个高入链节点的一手资料，补齐 54 页健康度

## [2026-12-07] structural | 延续 #4578，核查下一批 100 个高入链节点，补 78 张源码时序图、20 条不适用说明与 2 条待核对记录

## [2026-12-07] lint | 补齐 Draft 参数化机器人设计详情页健康度与原文核验

## [2026-12-07] structural | 延续 #4572 按入链数补齐 50 个源码时序图待办节点（35 篇新增时序图、15 篇核查不适用，补齐 8 篇原文归档或阅读骨架，50 篇健康度 3/3）

## [2026-12-07] ingest | 补充 Sam Padilla 访谈：数据交付供应链、采集与部署反馈

## [2026-12-07] ingest | 收录 4K4World：稀疏视锥体素、4K 前馈重建和推理发布边界

## [2026-12-07] ingest | 收录具身智能研究室人形运控基模综述，区分训练、调用与纠偏

## [2026-12-07] ingest | 核对 NVIDIA CUDA 小版本兼容性与 deviceQuery，补机载闭环计时说明

## [2026-12-07] structural | 为链接度最高的 50 个有源码 wiki 节点补齐源码运行时序图（44 篇新增 sequenceDiagram、6 篇核实后标不适用），并通读一手原文补齐 25 篇未满分节点的阅读骨架与 `original:`（50/50 健康度全部达 3/3）

## [2026-12-07] ingest | NeDO：神经可变形体优化器

- 收录作者论文、WebGPU 演示与简化推理实现，记录接触截断、检查点及耐受性测试；区分时间预算下的残差和仿真帧率。

## [2026-12-07] ingest | Sage-Interaction：全双工交互与异步任务委派

- 收录 Sage-Interaction 独立节点，核对论文、语音演示源码、SFT 入口和模型权重；区分交互质量、提醒延迟及后台任务完成。

## [2026-12-07] ingest | InJePA：意图优先的视觉导航规划

- 新建 InJePA 独立论文节点；核对 v2 的仿真与 Lite3 真机对照、公开 Clean150/E12 及权重条款，补方法图和源码时序图。

## [2026-12-07] ingest | MeGAS：热力耦合的动态高斯与相变场景编辑

- 核对 ECCV 论文和作者补充材料、官方仿真代码与 Viewer 入口；区分主观视觉排名、同边界仿真几何对照与实物物性。

## [2026-12-07] ingest | DiffusionPOND：少步扩散模型在线强化学习

- 新建 DiffusionPOND 独立节点，核对四步 VBench、Gemini 评分与图像蒸馏对照；记录公开 LoRA、算法流程及运行时序。

## [2026-12-07] ingest | ReEnact：从人类视频任务语义编译人形机器人示范

- 通读 arXiv v2 与附录，区分作者仿真通过率、同配方 SIMPLE 对照和多视角实验，未将其记为真机结果。

## [2026-12-07] lint | 每周审查 36 条路线、39 家公司与 7 个实验室 JSON 及筛选配置；修复 3 处锚点、1 处重复链、1 处死链与 1 处主路线回链，并挂载近期 3/3 完备节点（1748 唯一节点，3/3 1746）

## [2026-12-07] ingest | 收录 Pi-RUA 并更新 PEAR 训练与采样栈

- Pi-RUA 新建独立详情与官方资料归档；PEAR 更新既有节点，区分代码更新、权重状态和原论文成绩。
- USDCraft v2、EviPilot、SpecWAM 已由 #4521 收录；ESpaDa 已包含在 #4564，本次不重复建页。

## [2026-12-07] ingest | 机器人热榜 10 项：长时世界模型评测、真机轨迹、遥操作与接触操作

- WBench-Long、TTT-Drive、Unified Teleop XR、ESpaDa、RealMobility-117K、FINEST、SuGA、MotionRelay、Toccata 分别建立独立详情；RoboColosseum 25K 更新既有真机评测节点。
- 论文实验与项目交付分开核验，尤其标明只有发布仓占位的链接及只在仿真中验证的结果。

## [2026-12-07] ingest | 补齐 DDGCT 与 GNN–Transformer PM2.5 的两份作者全文

- 更新原详情节点，分别核对评测口径和官方实现，不新增重复实体。

## [2026-12-06] ingest | SpatialDex：补齐论文全文、开源和真机口径

- 复用 arXiv:2610.29716 的独立节点，不更改详情路径。

## [2026-12-06] ingest | Thor2：对齐运动—力先验的人形全身控制

- 通读 arXiv:2612.05666v1，拆分带载跟踪、受控真机拉车与仿真自主推拉的证据。

## [2026-12-06] ingest | llm.asm 00-engine：Linux 静态与 UEFI 裸机推理

- 归档模型、指令集和测试边界；记录静态 CLI 的 CPU 冒烟结果。

## [2026-12-06] ingest | Lil’Log 作者技术博客阅读索引

- 新建站点阅读入口，复用站内方法与主题。

## [2026-12-06] ingest | GNN 与时序目录：待全文核验条目

- 保留可核对的一手来源和独立草稿节点。

## [2026-12-06] ingest | GNN 与时序目录：全文已核验条目

- 按论文身份建立独立节点，从 AI 架构地图连接到时空图预测方法。

## [2026-12-06] ingest | 收录 Tacinf 统一触觉基础设施

- 来源：sources/papers/tacinf_arxiv_2611_29240.md
- 页面：wiki/entities/paper-tacinf.md

## [2026-12-06] ingest | Duopra：全双工语音中的任务发起与执行

- 主节点：wiki/entities/paper-duopra.md
- 原文：sources/papers/duopra_arxiv_2611_25773.md

## [2026-12-06] ingest | BAVO-Bench：主动视角恢复与操作成功

- 主节点：wiki/entities/paper-bavo-bench.md
- 原文：sources/papers/bavo_bench_arxiv_2609_37292.md

## [2026-12-06] ingest | 收录轮式与双足人形机器人部署选型

- 来源：sources/blogs/wechat_zane_hub_wheeled_vs_biped_deployment_2026-12-06.md
- 页面：wiki/comparisons/wheeled-vs-biped-humanoid-deployment.md

## [2026-12-06] ingest | 收录 Beyond Hitting：三类 AMP 击球先验、任务条件化选招与定向回球，独立记录仿真与真机落区表现。

## [2026-12-05] ingest | 收录 HABI-12K 室内全景与 HABI-Bench；核对视图预算、几何真值、读取器及受限数据发布。

## [2026-12-06] ingest | 收录 Lumine 2：双时间尺度上下文、像素到键鼠的实时运行时、以及长篇游戏的作者评测条件。

## [2026-12-06] ingest | NavGPT-3：补核 arXiv v2 与 Go2 真机运行时评测
- 复用现有 NavGPT-3 节点，补全全文与项目页、公开仿真评测链路，以及路线修正、保护停机和恢复指标的评测边界。

## [2026-12-06] ingest | 12 月 6 日机器人热榜十项，补独立节点、官方来源及路线链接

## [2026-12-06] ingest | sources/papers/visir_parkour_2611_39105.md — 收录零样本四足视觉跑酷及真机评测

## [2026-12-06] ingest | sources/repos/lok_i_orcs.md — 更新 ORCS v0.1.2，复核 ViBe 与特权工具边界

## [2026-12-06] ingest | sources/papers/3dgs_compression_survey_2502_19457.md — 收录 3DGS 压缩综述及 Real2Sim 选型边界

## [2026-12-06] ingest | sources/papers/somawam_2612_04358.md — 核对双视角力矩骨架、关系码及 G1 评测，接入移动操作路线

## [2026-12-05] ingest | sources/blogs/jiaxin_zhang_where_training_data_comes_from.md — 收录训练数据六阶段、验证及蒸馏，连接具身数据清洗与合成。

## [2026-12-05] ingest | sources/papers/apollo_world_2611_36445.md — 收录百度 Apollo World，核对反应式交通、同步生成与闭环仿真评测

## [2026-12-05] ingest | 气液两相流 VOF：界面输运与分层验收（原文待补）

- 记录自由度FreeDof 教程的已核对部分，引用 Hysing 基准和 Basilisk 回归示例。
- 微信全文未取得，缓存截止 §6.1；不作为全文收录完成。

## [2026-12-05] ingest | Atlas Viewfinder：单图空间外扩、SPZ 与碰撞代理

- 复用已有 Atlas 节点，核对产品、API 和官方客户端案例，不重复建项。
- 区分生成盲区与真值、浏览器渲染与 Frameboy、外观与碰撞；挂载 Real2Sim Stage 1。

## [2026-12-05] ingest | VelvetVoice：收录英语流式语音合成并核验测速

- 独立节点区分一步潜变量采样、描述检索式音色设计和参考录音克隆。
- 记录低层 benchmark 的批量 32、单条与热身首块，分列代码和模型许可。

## [2026-12-05] ingest | 通读 PhysWord 原文与附录，复核代码开放状态和关联健康度

## [2026-12-05] ingest | 归档物理训练环境解读并复核 RoboFinals RL-Env

## [2026-12-05] ingest | 收录 Agentic Data Curation 与教师演示的数据闭环

## [2026-12-05] ingest | 收录 HUMANO 人形移动操作基准与官方评测接口

## [2026-12-05] ingest | 收录 Hugging Face Transformers：模型加载、推理时序与机器人部署边界

## [2026-12-05] structural | roadmap/depth-agentic-robotics.md — 新增第 35 条纵深路线「智能体机器人（Agentic Robotics）」并接入全站入口、路线视图与健康度台账

## [2026-12-05] ingest | 收录 Amazon FAR-1：快速感知、离散多模态推理与评测开放边界

## [2026-12-05] ingest | 收录 Library of Hands：冻结世界模型，辨识并复用部署时的动作接口映射

## [2026-12-05] ingest | 收录 InSync：训练期世界状态验证与轮级强化学习归因；区分仿真评测、跨策略迁移和真机演示。

## [2026-12-05] ingest | 收录 EwokOS 微内核源码、QEMU 启动与 VFS IPC，区分板卡移植和控制链路验证。

## [2026-12-05] ingest | 收录 OpenAI 对齐评测、系统卡、行为差距、披露框架与部署模拟

## [2026-12-05] ingest | MiniMax-M4 技术报告：长上下文缓存与多教师蒸馏

## [2026-12-05] ingest | 收录 SpecWAM、RoboLINE、ADLIB、LoopEngine

- 补齐四个独立论文页和 arXiv v1 归档，区分仿真、真机演示、训练成本和推理时延。
- 固定 LoopEngine 公开仿真源码，加入可核对的运行时序及 CPU 验证边界。

## [2026-12-05] ingest | 收录 USDCraft v2、冻结 VLM 主动感知与 ABot-World-0.5

- 区分仿真资产功能验证、主动感知问答正确率与视频世界模型物理一致性；各关联固定源码。

## [2026-12-05] ingest | 收录城市视频推演、智能体几何感知与 EviPilot

## [2026-12-05] ingest | wiki/formalizations/inverse-kinematics.md — 核对机械臂伸直奇异、纠正退化方向并补离线轨迹验收

## [2026-12-05] ingest | sources/papers/cats_arxiv_2611_38632.md — 收录 CaTS 的示范阶段编译与本地触觉监督

## [2026-12-05] ingest | 收录视觉智能体递归自我改进综述：区分任务内适配、持久资源更新与更新器改进；官方仓是文献索引。

## [2026-12-05] ingest | wiki/entities/paper-poolbot.md — 更新官方训练代码、策略权重与整局复现入口

## [2026-12-05] ingest | 复用 VFlash 节点并更新 NVIDIA 公开实现

- 固定 Eagle Embodied 源码，补运行时序和权重状态，注明模型时延与仿真成功率口径。

## [2026-12-05] ingest | 收录 Anthropic 前沿模型能力测量与节奏治理

- 归档官方文章及三张图的比较口径，补充独立详情节点。

## [2026-12-05] ingest | 收录 Science Robotics 2026 机器人重大挑战综述

- 独立归档十周年全文与十项挑战，并区分 2018 年前序论文。

## [2026-12-05] ingest | 复用 Holosoma，收录安全条件化跟踪、EMR 与 EgoCo

- 补齐三篇论文各自的一手资料归档与独立详情，注明仿真与真机口径。

## [2026-12-04] ingest | 更新 RoboPSer 项目页索引、v2 论文与演示证据边界

## [2026-12-04] ingest | 收录 Sunday Memo 家庭 Beta 部署并更新 ACT-2 评估边界

## [2026-12-04] ingest | 收录 Realtime-Venus v3 全双工交互与异步委派系统

## [2026-12-04] ingest | 收录深蓝具身智能 MuZero 技术解读，补全原始论文及真机规划证据边界

## [2026-12-04] ingest | 收录 DriveStreamBench 驾驶视频流式告警基准，核对论文、数据发布与离线评分

## [2026-12-04] ingest | sources/papers/looptitan_arxiv_2611_34821.md — 收录 LoopTitan 循环 MoE 等预算对照与 17 个模型

## [2026-12-04] ingest | sources/papers/memrsi_arxiv_2611_36706.md — 收录 MemRSI 记忆策略与训练框架共演化，区分系统与递归增益

## [2026-12-04] ingest | sources/papers/pivot_arxiv_2611_36906.md — 收录 PIVOT 双人形机器人受限通道协同搬运，补充移动操作关联

## [2026-12-04] ingest | 收录 LoEI v1：具身智能 L0–L5、部署期匹配对照与公开审计边界，挂载 RSI 纵深路线

## [2026-12-04] ingest | 收录 Atari DQN 两篇原作、GTA V DDQN 论文及深蓝AI 换道教程，升级 HighwayEnv 官方文档与源码入口

## [2026-12-04] ingest | 收录 Xiaomi-Robotics-U1 v2、三视角数据增强评测与官方权重

## [2026-12-04] ingest | World Tracing：核验论文、12 月推理配置及受限权重，挂载 Real2Sim 几何重建

## [2026-12-04] ingest | wiki/entities/paper-solve-sparse-keyposes.md — 固定 SOLVE v1，补齐官方 Agent 榜规则、RoboProbe 与 DROID 对照

## [2026-12-04] ingest | Kiln：在不重做整个网格的前提下局部生成与修复

- 通读 arXiv v1（含附录 A–G），新增独立 Kiln 节点与原文归档，接入仿真场景生成。
- 区分顶点软预算、局部接缝、非流形边率与仿真行为验收；互动样例不等于模型或源码发布。

## [2026-12-04] ingest | 收录 Flexion FUSE 技能后训练与跨本体迁移

## [2026-12-04] ingest | ReHarness：收录严格在线的反思修订、溯源与归一化评测

## [2026-12-04] ingest | SOLE Searching：收录模拟落足监督、G1 真机及网页 ONNX 复验

## [2026-12-04] ingest | RoMA：更新官方 27B 权重、部署与训练配方及 CPU 闭环验证

## [2026-12-04] ingest | RAGFlow：收录 v1.0.0 文档解析、混合检索与引用链路

## [2026-12-04] ingest | SimSure 交互式仿真资产的行为验证与修复

## [2026-12-04] ingest | RAPID：收录黑箱教师蒸馏、干预引导精炼及人形真机评测

## [2026-12-04] ingest | 机器人晨榜两批去重收录：EmbodiVerse、Neso、DuoRT 等 13 项

## [2026-12-03] ingest | SimScale：补齐官方仿真基础设施、公开数据与真机评分口径

## [2026-12-03] ingest | 复用 Real2SimLab 论文节点，核对社区入口与合成 demo，增加独立的 Awesome-Real2Sim 研究地图

## [2026-12-03] ingest | Koshiro KRC-Leg 和滚珠丝杠单腿独立入库，交叉链接已有 KRC Actuator

## [2026-12-03] ingest | 收录具身纪元仿真访谈，核对石冠亚新版 Sim2Real 4.0 配图

## [2026-12-03] ingest | 归档石冠亚 Agentic Sim2Real 原帖，在 Sim2Real 与既有 Cléo 节点补齐开发和运行计算分工

## [2026-12-03] ingest | 收录 TensorOrbit 官方技术博客：动作条件预测、闭环控制程序迭代与真机验收

## [2026-12-03] ingest | 深蓝AI 十篇 RSI 论文一手资料去重入库：研究自动化、改进谱系、记忆技能和缩放定律

## [2026-12-03] ingest | 收录后量子密码迁移联合声明、CIRG 初评与机器人 OTA 迁移边界

## [2026-12-03] ingest | 补齐 Physical AI 总览阅读骨架与原文证据，增补训练、仿真、部署与现场验收接口

## [2026-12-03] ingest | sources/papers/lightningmoba-arxiv-2611-26268.md — 收录动态块稀疏注意力和公开 SM90 路径

## [2026-12-03] ingest | sources/papers/robotmover-arxiv-2502-05271.md — 收录 Spot 大件移动交互链，区分真机移动与人工抓持

## [2026-12-03] ingest | sources/papers/training-only-video-supervision.md — 收录 TOVS v4，区分训练视频监督与部署动作路径；官方实现待发布

## [2026-12-03] ingest | 收录 MOZI 墨子双足机器人：模型、行走与模仿训练及回放边界

## [2026-12-03] ingest | 补齐 BDD / ATDD 概念和关联 SDD 短课原文与验收示例

## [2026-12-03] ingest | 收录 Core Matter 2026 年物理智能产业报告

## [2026-12-03] ingest | 补齐 Watch Your Step 论文通读、足点感知实验与源码时序

## [2026-12-03] ingest | 收录 NavBrain-VLN：动态训练与按需求助的视觉语言导航

## [2026-12-03] ingest | 补齐 Terrain-Grounded Imagination 官方 G1 三维感知分支

## [2026-12-03] ingest | 收录 Voxel51 机器人策略训练数据：覆盖、采集质量与接管

## [2026-12-03] ingest | 收录 RoboHome 全屋仿真与长程移动操作数据

## [2026-12-03] ingest | 收录 LocoMan 全身人形移动操作数据与评测

## [2026-12-03] ingest | 核对 TANGO v2 全文、真实导航评测与公开状态

## [2026-12-03] ingest | 收录 RoboLiveMem：不暂停世界的机器人记忆评测

## [2026-12-03] ingest | 收录 CodingDINO：从渲染反馈学习将图像与视频表示为代码

## [2026-12-03] ingest | 收录 STRING：从多物理交互经验学习可复用的操作图式

## [2026-12-03] ingest | 收录头戴全景相机的鸟类户外行为重建论文

## [2026-12-03] ingest | 收录 LightNav-0.5：程序化环境扩展与通用导航

## [2026-12-03] ingest | 收录 HSI / HOI 人形全身接触控制六条技术路线

## [2026-12-03] ingest | 收录 ζ0：人形世界动作模型的场景与身体联合前瞻

## [2026-12-03] ingest | 收录 Jojo4D：同步多视角动态场景的束调整与点云重建

## [2026-12-03] ingest | 收录 WASD 与 Relate2Act：核对官方论文、实现与评测边界

## [2026-12-02] ingest | 更新 X-Harness 官方参考实现、结果汇总与可复现范围；复用原论文节点

## [2026-12-02] ingest | 收录四足摆线关节一手资料、台架数据与 CAN/FOC 时序

## [2026-12-03] ingest | 收录 RoboEscape、PoolBot 并更新 RoMA：核对官方论文、实现与评测边界

## [2026-12-02] ingest | 收录 FAST-LIVO-RS：逐行曝光几何、自适应克隆与评测边界

## [2026-12-02] ingest | 复核 RoboUniverse-10K 官方评测代码、公开模型与 500 项留出清单

## [2026-12-02] ingest | 收录 WB-RSI：人形全身操作的经验复用、主动感知和视觉预测

## [2026-12-02] ingest | 补齐 ScientistTwo 论文原文、实验分母与公开材料核验

## [2026-12-02] ingest | 收录 Nex-N3-266B-Base 官方架构规格与待发布边界

## [2026-12-02] ingest | 收录古月居强化学习工程实践：环境契约、训练验收与 ROS 2 安全接入

## [2026-12-02] ingest | 收录 HoloMotion-2 技术报告：稀疏至稠密全身执行、可微世界模型后训练与 v2.1 发布边界

## [2026-12-02] ingest | 核读 LADDER 论文与已公开评测仓，更新原有详情与路线；区分 62.0% 总回合与 63.3% 套件等权，并补真机协议与源码时序

## [2026-12-02] lint | 修复 HoloMotion 现有节点健康度：通读初代报告 v2，补齐阅读骨架及 1 / 1.5 / 2 的版本边界

## [2026-12-02] ingest | 收录 HoloMotion-1.5 与三阶段全身跟踪评测口径

## [2026-12-02] ingest | 收录 OpenAI 张量渐近谱的欧几里得几何，区分共享位价格、证明路线及 Lean 形式化范围

## [2026-12-02] ingest | 收录 VLM 记忆综述 v3：四维分类、生命周期、评测边界与具身应用

## [2026-12-02] ingest | LingBot-Navi：收录跨请求空间记忆与场景导航

## [2026-12-02] lint | 修复 LingBot-Map 方法页健康度：补齐已通读一手论文及阅读骨架，校正缓存增长和硬件性能口径，区分初版与 2.0

## [2026-12-02] ingest | 收录 Maco-RL：核对 arXiv v2 全文与官方展示仓库，新增混合任务强化学习详情，区分环境配额、三缓冲区实例采样与评测口径。

## [2026-12-02] ingest | 收录具身探索、动作修正与仿真迁移论文，更新 ATLAS、TGI、MIDAS Hand 和 USB-LiDAR

## [2026-12-01] ingest | 收录 HumiAct：共享全身 VLA 的人形导航与操作

## [2026-12-01] ingest | 收录机器人 Harness²、RoboAgentLab 和 DIY Reachy Mini，更新 Real2Worlds2Real 与 RoboHarness-RL

## [2026-12-01] ingest | 收录 VIRGO 全身视觉运动策略及真机证据

## [2026-12-01] ingest | 新增 SuperNav-1.5，补充 WISER-RL、LEAP、Dobot Nexus 与 Datawhale 的一手资料

## [2026-12-01] ingest | 收录 HanaAgent（OpenHanako），核对个人智能体记忆、会话与后台调度

## [2026-12-01] ingest | 通读 Understand Anything 官方文档与核心源码，完善构图与增量核验

## [2026-12-01] ingest | 收录 EVA 具身智能体自我改进综述，区分虚实冷启动与严格递归验证

## [2026-12-01] ingest | 收录 PINN 原论文、配套预印本与 Burgers 代码路径

## [2026-12-01] ingest | 收录解剖一致超声视频生成：解剖先验、三维潜记忆与回访评测，代码权重待发布

## [2026-12-01] ingest | 更新 WeightCode 论文 v2 署名、匹配预算评测与复现范围

## [2026-12-01] ingest | 收录 DexMimicAnything：手物协同跟踪、局部几何与灵巧手真机工具实验；数据待发布

## [2026-12-01] ingest | 收录 Amazon FAR Holosoma-Tracker 技术报告：核对 Local/Global 控制与 G1 实测，记录公开代码、ONNX 资产与许可边界

## [2026-12-01] ingest | 收录 RoboElo：四个仿真操作基准的共用刻度、留出验证与饱和趋势；拟合源码待发布

## [2026-12-01] ingest | 收录反事实世界模型，核对残差搬运的物理条件、仿真对照与官方代码入口

## [2026-12-01] ingest | ALV：补齐 v1 署名、项目页版权与代码复现入口

## [2026-12-01] ingest | sources/papers/ego2wrist_arxiv_2611_29850.md — 收录 Ego2Wrist 双腕视角、选样自训练与许可边界

## [2026-12-01] ingest | 核读五款并行编码 Agent 工具：复用 Orca，新增 Herdr、Paseo、Happy、Paradev，标注运行与服务边界

## [2026-12-01] ingest | 收录 Nestor 嵌套稀疏 Transformer，核对计算预算、持续预训练与公开实现

## [2026-12-01] ingest | sources/repos/multica-ai-multica.md — 收录 Multica 共享议题调度、运行机和许可边界

## [2026-12-01] ingest | 复核 Awesome Agentic Robots 固定索引 330 条映射及目录健康度，保留逐篇核读边界

## [2026-12-01] ingest | sources/repos/pai_awesome_list_281_awesome-robotics-libraries.md — 升级机器人软件库目录原有节点，核对选型分类与生成链

## [2026-12-01] ingest | 收录 12 月 1 日机器人热榜十项：传感器接入、闭环策略与人形控制，核对实现与真机证据

## [2026-12-01] ingest | sources/papers/worldlatent_arxiv_2611_31209.md — 收录 WorldLatent 统一 4D 潜表示、零样本感知和深度条件重渲染，标明复现边界

## [2026-12-01] ingest | sources/sites/embo-cortex.md — 核对 35B 人形移动操作模型、云端控制及厂商真机评测边界
