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

## [2026-11-30] ingest | 收录 LangSmith Agent Lake、SmithDB、Search、Insights、Engine、SmithTune，更新 Jev

## [2026-11-30] ingest | 收录 Innata-0 技术报告并核验离线推理与权重范围

## [2026-11-30] ingest | 收录 PLAN4D 与 Graph Anchors 独立节点

## [2026-11-30] ingest | 收录 SALMONN-duo 全双工语音智能体，核验委派成本与评测边界

## [2026-11-30] ingest | 收录 Kimera-Multi 与 D²SLAM，区分语义地图校正、近场定位与远场一致性

## [2026-11-30] ingest | 复核 FineDex 原文与开放状态，补充指级消融及数字孪生演练预算

## [2026-11-30] ingest | 复核 Skild S1 官方评测，区分人工恢复逐步得分与无人整任务成功率

## [2026-11-30] ingest | 收录 FIRE3D：核对 v3 实例重建、计时边界、代码与资产许可

## [2026-11-30] ingest | 通读四足磁场感知控制，补全原文与 HIL 验证边界

## [2026-11-30] ingest | 补齐感知动作迁移九篇技术地图的原文锚点与选型边界

## [2026-11-30] ingest | 收录 LeadVLA 路线执行与指定跟随者响应

## [2026-11-30] ingest | 收录 DynaMimic 物理约束世界模型与人形动作跟踪

## [2026-11-30] ingest | 收录 NeoWorld-Pro、NeoWorld-10K 和 Studio，复核 NeoWorld-3 v2

## [2026-11-30] ingest | 收录 LEAP：Lean 动作族、执行前核验与试验边界

## [2026-11-30] ingest | 复核 InstantTrack v1.4.1 官方源码与公开实验，补齐节点健康度

## [2026-11-30] lint | 补齐人形移动操作基准选型指南入链，修复主分支图谱校验

## [2026-11-30] ingest | 收录 InstantAMP 人形行走起身与 instantACP 全身接触规划，补足复现边界和路线入口

## [2026-11-30] query | humanoid loco-manipulation | 人形移动操作 Benchmark 如何选型？

- Q: 人形移动操作有哪些基准，如何选可复现的 Sim2Sim 策略？
- A: 按全身控制、分层接口、视觉任务、泛化、数据和长程接触选型；对比十项基准，区分环境、权重与完整任务可复现性。
- 写回：`wiki/queries/humanoid-loco-manipulation-benchmark-selection.md`（新页面）。
- 涉及页面：SkillBlender、HumanoidBench、HumanoidArena、FetchMan、LocoManiLab、SIMPLE、HumanoidMimicGen、Zero-HLM、BiGym 2.0、Fiatlux。

## [2026-11-30] ingest | 核验 FetchMan v2 与已发布仿真源码、数据权重和固定 reset 基准，保持详情满分

## [2026-11-30] ingest | 依据 DINOv3 论文、官方实现和许可整理原节点，核对稠密特征接口与评测口径

## [2026-11-30] ingest | 将 DIAMOND 现有索引升级为论文深读，补 Atari 评测边界与官方源码时序

## [2026-11-30] ingest | 核对 MetaCircle AI 世界模型架构研究与 SuperMimic 单 H100 竞速，分开记录消融、计时和失败片段

## [2026-11-30] ingest | 收录 Beszel 的主机与容器监测，区分长期指标与实时控制 trace

## [2026-11-30] lint | 全路线知识审查：校准依赖拓扑/跨路线 Stage 引用/五处过时开源状态/主路线站内锚点与阅读顺序，补齐 4 条零入链纵深互链与精选 3/3 遗漏节点

## [2026-11-30] ingest | 收录 TT-RSI 的测试时迭代、权重蒸馏与评测口径

## [2026-11-30] ingest | 收录 Ryan Sael 三维周期表及互动可视化原始资料

## [2026-11-30] ingest | 收录 Obscura 无头浏览器的接口、源码时序与兼容边界

## [2026-11-30] ingest | 收录 DexGEM Anneal 的第一视角视频联合标注与公测边界

## [2026-11-30] ingest | 收录 InfraBot H7C，并核查 RoboEvo²、BAPL、DeepHand 与 SequenceLink

## [2026-11-30] ingest | 收录 Poke & Wiggle 三章：真机配对评测、论文复现与代码技能

## [2026-11-30] ingest | 收录 RoboOH 2.0 官方发布、源码运行时序与板卡验证边界

## [2026-11-30] ingest | 收录 Any2Act 异源示范上下文学习，区分未见任务、技能扩展与来源适配

## [2026-11-30] ingest | 收录 Kyle Vedder 机器人学习研究议程，区分作者判断、实验案例与三类训练环境

## [2026-11-30] ingest | 更新现有 ManiLadder 节点：核验公开源码与基线、补源码时序与复测边界

## [2026-11-30] ingest | 收录 11 月 30 日热榜的 9 篇论文，并在 MIDAS Hand 节点核对 DeepHand 社区复刻

## [2026-11-30] structural | 新增 AI 竞速无人机（depth-drone-racing）与 AI 竞速赛车（depth-car-racing，覆盖抓地与漂移）两条纵深路线，补齐核心实体/概念/对比页并将全部挂载节点提升至 3/3 满分健康度

## [2026-11-29] ingest | Datawhale 动手学具身智能课程：在线仿真与项目实战

## [2026-11-30] ingest | 收录 QDA 闭环量化配方搜索与 NVFP4 评测

## [2026-11-29] ingest | 收录 Phobia 电机控制器固件、REV5 PCB 与主机台架验证

## [2026-11-29] ingest | sources/patents/us20260364774a1_figure_portable_data_collection.md — 核对 Figure 穿戴式采数与遥操作申请，区分采集目标、真机数据及延迟口径

## [2026-11-29] ingest | 收录 BSP：核对运动学树视觉去噪、SIMPLE 与 G1 真机评测及代码发布状态

## [2026-11-29] ingest | 更新 COLMAP 4.2.1 原始资料、CPU 稀疏重建实测和 Real2Sim 入口

## [2026-11-29] ingest | 收录 PonderLM-2：区分连续潜槽、Jacobi 训练与推理 KV 成本

## [2026-11-29] ingest | 收录 AGLR 属性引导动作编辑，核对缓存计时与真机跟踪边界。

## [2026-11-29] ingest | 收录 Language-Forcing 全文与实验协议，区分离线语义对齐、G1 闭环部署和未核实开放资源。

## [2026-11-29] ingest | 收录古月居 Webots ROS 2 教程，更新既有 Webots 节点并以官方 TurtleBot3 源码核对差速闭环。

## [2026-11-29] ingest | 收录 Physicl Scenes 人工制作场景、感知监督与移动取放基准，核对 arXiv v1 和待发布边界。

## [2026-11-29] ingest | 收录 Anthropic 神经元基底理论篇与安全应用篇

## [2026-11-29] ingest | Sand3D：补录 Nature 数据集与 v1.7.0 有机建模、追踪导出

## [2026-11-29] ingest | 收录 Ohmwork 中文交互电路课程与 PCB 入门实践

## [2026-11-29] ingest | 核验 CyberBeast 关节驱动资源与 YHorizon-JM 电流环数据

## [2026-11-29] ingest | Phoenix：全文核验场景结构世界–动作模型并更新开放资源

## [2026-11-29] ingest | 收录每日机器人热榜补查版十篇论文

## [2026-11-29] ingest | 收录十项机器人论文及工具，复用 ChemLab-Assets 与 PEAR 节点

## [2026-11-29] ingest | 收录重箱支点交替搬运论文与真机实验边界

## [2026-11-29] ingest | sources/repos/asimov-pingpong-balance.md — 收录 Asimov 1 乒乓球平衡，核对延迟补偿并复算真机时长

## [2026-11-29] ingest | sources/repos/praisonai.md — 收录 PraisonAI，核对本地推理、遥测和工具的离线边界

## [2026-11-29] ingest | sources/repos/perfetto.md — 收录 Perfetto 系统追踪工具，接入机器人软件集成与部署路线

## [2026-11-29] structural | 新增双/多机器人协作纵深路线（第 32 条）及 3 篇基础概念对比页，7 篇关联实体升级至 3/3 满分，全路线 67/67 节点 3/3 满健康度

## [2026-11-29] lint | 补齐机器人学习概览的阅读骨架与一手来源

## [2026-11-29] ingest | 更新 MAWAM v2 全文核对和 NVIDIA 正式项目页

## [2026-11-29] ingest | 收录 Xing 4 技术报告与 Xing4.1-Preview 模型发布

## [2026-11-29] ingest | 收录 Contact Harness 与 Contact-4 仿真接触基准

## [2026-11-28] ingest | sources/papers/waco_arxiv_2611_24360.md — 收录 WACO 双锚点位姿补偿、LIBERO-PoseShift 基准和公开相机轨权重

## [2026-11-28] ingest | 归档 TacSlim 多功能触觉夹爪论文题录与原始摘要，全文待核验

## [2026-11-28] ingest | 收录 RoboInF：同初态指令分支与操作过程保真度

## [2026-11-28] ingest | 全文收录及复核六篇具身操作评测一手资料

## [2026-11-28] ingest | 收录 EponaX：真实道路世界动作模型训练与部署

## [2026-11-28] ingest | 收录无框力矩电机设计与工具链，补充关节级验证与标准核验

## [2026-11-28] ingest | 收录 EgoLoAF：用手机示范与手物可供性学习人形移动操作

## [2026-11-28] ingest | 收录 Robots’ Last Exam：长程职业工作流仿真评测与共建入口

## [2026-11-28] ingest | 收录 AVAIL：用视觉里程碑引导真机灵巧操作，修正任务页论文题录

## [2026-11-28] ingest | 机器人建模与数字孪生纵深 20 篇节点补齐一手原文通读与阅读骨架，全路线 59/59 节点达成 3/3 满分健康度

## [2026-11-28] structural | 新增机器人建模与数字孪生纵深路线（roadmap/depth-robot-modeling-digital-twin.md）及 digital-twin / URDF-MJCF-SDF-OpenUSD 两篇基础页并同步全站 31 条纵深入口

## [2026-11-28] lint | 基于 #3997 完成剩余全部 569 个历史 wiki/entities 页面方法与任务出边补全，清零 entity_missing_outgoing 基线（631 -> 0），全库出边 < 2 预警正式清零

## [2026-11-28] lint | 基于 #3997 推进并行出边治理：为 500 个历史 wiki/entities 页面补齐方法与任务出边（含全部 229 个出边=1 与 271 个出边=0 节点），同步缩减 schema/lint-legacy-baseline.json 至 631 条（实时待治理剩余 569 篇）

## [2026-11-28] ingest | 收录 MoGe-4D：同一 RGB 输入的米制三维重建与稠密轨迹

## [2026-11-28] ingest | 收录 CLARE：VLA 持续学习的适配器路由、逐层扩容与官方实现边界

## [2026-11-28] lint | 补齐今日五个新增对比与选型节点的一手来源与证据边界

## [2026-11-28] ingest | 收录 Movez 的 Gemini 4 Neon 多 Agent 团队教程

## [2026-11-28] ingest | 收录 SequenceLink、Open-Embodied、ShowNow 与边界感知策略学习，复核六个已有项目节点的原文和发布范围

## [2026-11-28] ingest | 逐个复核 Alpamayo 等十项自动驾驶项目官方发布与复现边界，更新十个已有独立节点

## [2026-11-27] ingest | 收录 SHAPE：第一视角人类数据的双流灵巧操作

## [2026-11-27] ingest | 收录 TIPO/VISTA：物体装拆状态跟踪、评测与公开实现

## [2026-11-27] ingest | 收录 OpenPE v0.1.0 Beta：Agent 协作电力电子工作台与验证边界

## [2026-11-27] ingest | 收录 SO-101 乒乓球平衡与相机闭环 Sim2Real

## [2026-11-27] ingest | 收录 Trust What Repeats 与人形跟踪世界模型梯度诊断

## [2026-11-27] ingest | 收录 Mood Recognition 浏览器端交互受阻识别与许可核对

## [2026-11-27] ingest | 收录 WorldBridge 从离散参考生成三维世界，区分视觉补全与实测几何

## [2026-11-27] ingest | 收录 AgentVLN 视觉语言导航与几何技能链路

## [2026-11-27] ingest | 收录 LAMR 多模态情感推理与 Agnes 推理框架专用化报告

## [2026-11-27] ingest | 收录斯坦福 CS 329Z 智能体工程课程、公开作业与可运行示例

## [2026-11-27] ingest | Loop4D：收录双流循环扩散与 4D 点图世界模型

## [2026-11-27] ingest | 复核 JustRUA 论文、源码和 RoboDojo 回放：补齐指标边界与可复核实例

## [2026-11-27] ingest | 收录 RIPPLE：耦合弹性地形上的人形本体控制与真机跳跃

## [2026-11-27] ingest | 收录 Google Cloud Gemini 蒸馏服务：文本数据、作业与评估边界

## [2026-11-27] ingest | 收录 LingBot-Map 2.0 技术报告及纯因果流式实现，区分 GCR 边界

## [2026-11-27] ingest | 收录 NDM Gym：可微状态动力学、策略达标计时与仿真／规划基准

## [2026-11-27] ingest | 收录 Real2Worlds2Real：数字孪生反馈、场景多样性与策略交付

## [2026-11-27] ingest | WeVisOne-VL：复核 arXiv v2、更新 11 月已开放的 SFT/GRPO，并核验结构化输出

## [2026-11-27] ingest | RW-02OP：归档 CHRIC 官方支持资料与许可入口，区分四项独立轮足学习项目

## [2026-11-27] ingest | RynnVLA-Latent：复核 v1 全文、官方源码与 Stage-1 两处权重发布，更新既有节点

## [2026-11-27] ingest | 全量通读并补全 172 个历史 status: stub 入口页（171 篇 paper-agentic-* 与 1 个 project-agentic-project-physical-rsi-robocasa），归档一手原文与源码核查并同步知识链枢纽回链

## [2026-11-27] ingest | Terrain-Grounded Imagination：归档官方项目，核对 ANYmal-D 三维接触与 G1 高程图训练，区分作者加速声明和可复核指标

## [2026-11-27] ingest | 收录 Real2SimLab、PyRUA-Dex、HOG-WAM、AIRIS、WorldReforge、ROAM-Bench、SEEK、iMFPO、RoboEvo² 与 Entangle 原文核验

## [2026-11-26] ingest | 核对 11 月 26 日新增 Wiki 节点：补齐 29 个方法页一手资料、阅读骨架与机制图

## [2026-11-26] ingest | Octo：复核论文与源码，区分预训练、ALOHA 仿真微调和真机执行接口

## [2026-11-26] lint | 核对 NVIDIA 空间智能实验室官方门户、补足阅读骨架与来源通读记录

## [2026-11-26] ingest | 收录 Tripo Studio：H/P 网格生成、导出授权与仿真资产边界

## [2026-11-26] structural | Batch 17（4x 扩容，A+B 双线，共 127 篇实体）：Track A 逐一核查 GitHub 源码并为 Pinocchio/Pink/ProxSuite/PPF-Solver/ProtoMotions/PlotJuggler/Rerun/MCAP/Meshroom/MLflow/LZ4/Manim/Open-Beni/BONES-SEED/DeepRobotics/DimOS/Duckiebot/Dynibo/Genesis/IsaacLab/LIFT-humanoid/Lightwheel/FreeCAD-MCP/GenCAD/NVIDIA-SONIC-GR00T-NuRec-SAGE/MimicLite/MOSS/Navbot-EN01/McByte++ 等 66 个项目实体补齐源码运行时序图（含硬件/纯文档/归档仓如实标注不适用）；Track B 通读 PDF 全文升级 55 篇 paper-agentic-*（ProgPrompt/Voyager/RoboCat/REFLECT/DoReMi/KNOWNO/RoCo/Safety-Chip/GenSim/DROC/SpatialVLM/OK-Robot/IntroPlan/RoboCodeX/MOKA/YAY-Robot/NILS/EMOS/PARTNR/CaM/HAMSTER/EmbodiedBench/Video2Policy/SoFar/RoboGuard/RoboFactory/FSD/BitVLA/VLA-OS/ROVER/LYRA/Gemini-Robotics-1.5/LIBERO-PRO/VLASH/RoboNeuron/RoboSafe/Genie-Sim-3.0/EmboTeam/FARE/DextER/DV-VLN/FAEA/MeCo/APEX/A2Eval 等）及 6 篇开放获取非 agentic 论文（SafeDreamer/EgoLifter/EgoSG/SEM2 等），全面补齐英文缩写速查、方法流程图、定量评测对比、局限与结论。

## [2026-11-26] ingest | 收录 Spectacles × DimOS OpenYAM AR 遥操作；核对 development、坐标注册与两种执行路径。

## [2026-11-26] ingest | 收录 nanoAstra 语义动作和流式执行，核对 RoboTwin 多时钟评测与公开代码边界。

## [2026-11-26] ingest | 复用 Doppel 既有论文节点，核验公开相机表、标定与推理入口以及跨本体评测口径。

## [2026-11-26] ingest | 通读 LDS：补全世界动作模型指令跟随、反事实定位训练与 RoboTwin-IF 复现边界，挂载 WAM 纵深 Stage 3。

## [2026-11-26] structural | Batch 16（A+B双线）：12 个核心仿真/规划/推理/四足双足仓源码核读（10 仓补齐源码运行时序图，archived openvslam 与入口元仓 NVIDIA/cosmos 如实标不适用），11 篇 Factor Graphs/Safety Gym/RLHF/Gym Retro/LSM-World/Aff3DFunc/EgoMemory/EgoPER/EgoHumans/S2DHand/PRISMA 综述全文核读补全指标与流程图

## [2026-11-26] ingest | ViDiHand2：几何提升与第一视角双手轨迹

- 独立归档 v2 论文与官方项目；校正两代共享推理仓状态，补源码时序和 Stage 2 数据源入口。
- 分列绝对误差、漏检、运行时边界；未运行 GPU 推理。

## [2026-11-26] ingest | GAC：执行前轨迹评审与选择误差

- 新建 arXiv:2611.27804 v1 详情及原始来源归档，接入 WAM 筛选接口对照。
- 区分候选重选、高质量退化、仿真 2 Hz 与真实墙钟；未发现可核验的 GAC 代码入口。

## [2026-11-26] ingest | Motubrain 2.0：对齐数据、四流 WAM 与真机 Harness

- 归档官方技术报告、项目页、博客与发布入口。RoboDojo 权重可见，2.0 训练/推理与 Harness 源码待核验。
- 区分 WAM 模型、冻结权重的参考视频 ICL、Harness 软件迭代三层，以及同一评测协议下的成功率和成本。

## [2026-11-26] ingest | 星海图 G0.7：长上下文快速世界动作模型

- 通读 arXiv v1/v2 与官方报告，分开记录同精度 Fast/IDM、FP8 部署数据和真机四套评测口径；未发现该版本运行实现或权重发布。

## [2026-11-26] ingest | Embodied First Exam：补收具身代码智能体失败分析

- 通读 EFE 官方失败分析，并与 arXiv v1 对照；主节点保留 456 题论文快照、481 题博客快照与不同范围的权限、提示和失败标签分析。
- 复核官方 Harbor 入口、动作接口与独立 verifier；补充失败分析流程图和具身评测 Stage 3 导航。

## [2026-11-26] structural | Batch 15（A+B双线）：12 个核心机器人/仿真/控制/VLA 仓源码核读（10 仓补齐源码运行时序图，Kimera 与闭源 Pi API beta 如实标不适用），25 篇 T5/LoRA/DreamerV2/RLiable/RectifiedFlow/MeanFlow/MonoDream/StateEstimation/Ego 等开放获取原文核读补全指标与流程图，推动全库 Mermaid 图突破 10,000 张里程碑

## [2026-11-26] structural | Batch 14（A+B双线）：12 个核心人形/MuJoCo/Hydra/HoloAgent 仓库补齐源码运行时序图，27 篇 Dreamer/SpatialForcing/DexWrist/ByteWrist/Drive-OccWorld/NeMo 等开放获取全文核读补全定量指标与方法流程图

## [2026-11-26] structural | Batch 13（A+B双线）：12 个机器人/仿真/遥操作核心仓补齐源码运行时序图，29 篇 Affordance/Sim2Real/RL 开放获取原文核读补全定量指标与方法流程图

## [2026-11-26] ingest | T2-z：复核环境潜变量与源码入口

- 复用 T2-z 既有节点，核对论文表格、训练/推理调用链及数据发布边界，接入世界动作模型纵深路线 Stage 1。

## [2026-11-26] structural | Batch 12（A+B双线）：11 个机器人/仿真/控制核心仓库补齐源码运行时序图（另有 Wiki-GRx-Pipeline 全分支仅含文档已实证标不适用），26 篇开放获取与 arXiv 论文全文核读补全定量指标与方法流程图（另识别 3 篇 paper-pai-* 上游 arXiv ID 错配阻塞未臆造）

## [2026-11-26] ingest | 机器人策略骨干选型：从 MLP 基线到时序模型

- 通读深蓝具身智能原文，复用既有骨干对比页，将视觉、历史、融合和动作头拆成独立对照，并接入模型架构 Stage 1 的闭环与端侧评测练习。

## [2026-11-26] structural | Batch 11（A+B双线）：A线通读 8 个核心代码/固件仓（roh_gen2_firmware、AimRT、AnyGrasp、COMPASS、control-toolbox、CycloneDDS、EasyMocap、eFlesh）补齐源码运行时序图；B线下载并通读 25 篇 CVF/PMLR/NeurIPS/ACL 开放全文（A0、RoboTwin、NWM、RAM、SIMPLER、Habitat、ManiSkill、DIAMOND、TD-MPC、Contrastive RL、MBPO、Prismatic VLMs、Consistency Models、DMD/DMD2、ScaleVLN、RECON、NAVSIM、EgoNormia 等）补齐机制、指标与方法流程图（Issue #3997）

## [2026-11-26] ingest | CoRelNav：通读并升级既有论文节点，核对多机关系验证、仿真与真机边界并挂载导航 Stage 4

- 保留 arXiv:2609.27720 的既有实体身份，新增原文归档与方法图；仿真量化结果和双车真机示例分列，未确认官方可运行源码。

## [2026-11-26] structural | Batch 10（A+B双线）：A线通读 10 个核心工程仓库真实源码与入口脚本补齐源码运行时序图；B线通读 18 篇 CVF 开放全文论文补齐机制、量化评测指标与方法流程图（Issue #3997）

## [2026-11-26] ingest | PushMimic：动态参考增强与人形推箱

- 通读原文并核对作者交互 demo，记录 176 条增强参考、观察与奖励分离，以及两项真机跑台试验的不同参数条件。
- 接入移动操作任务与 Stage 3，保留完整训练/部署源码和资产许可未确认的边界。

## [2026-11-26] ingest | Orca：并行 Agent 工作区与运行主机边界

- 收录固定源码，区分 Git worktree、远程运行主机、移动端与上游模型订阅。
- 增加并行审查流程、CLI 静态调用时序与编排概念回链。

## [2026-11-26] ingest | Unidata Sim2Real：补充真机留出与分层归因

- 归档原文，区分采集商指南与论文原证，不将感知样本数或硬件试验量级当作通用验收标准。
- 复用 Sim2Real Gap 缩减指南，加入仿真、零样本真机和适配后留出复测的流程及记录项。

## [2026-11-26] ingest | ACAP、RoboDojo-Mirror、ICLWorld 与 PEAR / SuperMimic 回访

- 新增三篇独立论文节点：单机异步控制组调度、镜面反事实、从规则理解到交互执行的情境学习；保持各论文的任务、试验和资产口径。
- 更新既有 PEAR v2 与 SuperMimic v3 节点，区分论文修订、代码更新与原实验结果，不重复建节点。
- 连到具身评测知识链、RoboDojo 基准和移动操作路线；保留禁用跨基准横排及未独立复现的边界。

## [2026-11-26] structural | Batch 9：核查官方 GitHub README 与实证数据集卡片，补齐 74 篇非论文实体（23 篇 cn-os-*、36 篇 dataset-*、9 篇 EtherCAT、6 篇硬件/项目）架构与数据流水线 Mermaid 图，跳过 12 篇无实证细节/空仓条目（Issue #3997）

## [2026-11-26] ingest | 机器人训练数据 2027 展望：从市场样本到试采验收

- 通读 Sam Padilla 的文章，记录 X 首发和同 ID 镜像，区分供给样本、访谈估价与预测。
- 新增采购对比和验收流程，接入具身数据 Stage 1 与已收录的 The Robotics Map；引用 T-Rex 论文核对训练阶段。

## [2026-11-26] ingest | DriveSTA：补核模型与轨迹库、区分 HUGSIM 演示与全量评分

- 复用 #4120 合入的 `paper-drivesta`，补齐 arXiv HTML 与 alphaXiv 入口，并归档四个 checkpoint 的 Hub/本地文件名映射和轨迹库清单。
- 公开 308,119 场景不等于固定 Scale 配方的 232,672。公开逐场分数与展示清单核对不等于运行模型或基准。

## [2026-11-26] ingest | 人形机器人整机热管理：任务谱、热网络与降额闭环

- 通读 Zane Hub 原文，区分可核对的样机证据与未给出工况的行业经验值；新增整机热管理概念与流程图。
- 连接执行器热学与人形硬件设计 Stage 3，保留原文和厂商/机构交叉核对入口，不转载全文。

## [2026-11-26] ingest | SuperGPC：单卡训练 G1 自回归运动先验与适配器

- 核对 Dollhouse 原文、官方训练源码和模型卡，拆分约 30 小时的阶段耗时与真机 CoLA 切换证据。

## [2026-11-26] ingest | lidar_slam：收录 Autoware 地图制作与跨会话地图更新

- 核对一手源码与 NCLT 逐次日志，将首图种子、18 个成功复访与额外导出失败分开。

## [2026-11-26] ingest | MemT-1.0：同步技术报告 v5 与原生记忆评测

- 复用既有 MemT-1.0 节点，核对 Nano 消融、查询 TTFT 与端到端口径、Pro 权重卡和官方推理入口。
- 标明默认读取与可选写入的区别，不将 Nano 的效率数字外推到 Pro。

## [2026-11-26] structural | Batch 8：补齐其余 16 篇具备实证方法流或经 arXiv 原文核对的 complete paper-* 实体流程图，并将 210+ 篇纯清单索引 stub 标注为待原文通读（Issue #3997）

## [2026-11-26] structural | Issue #3997 第 7 批修复：4 个子 agent 并行补齐全部 138 篇无外部仓库依赖（has_repo=False）complete 论文实体的基于原文 Mermaid 方法流程图

## [2026-11-26] structural | Issue #3997 第 6 批修复：6 个子 agent 并行清零 wiki/entities/ 剩余 207 个 complete 非论文实体的基于原文 Mermaid 机制与架构图

## [2026-11-25] structural | Issue #3997 第 5 批修复：6 个子 agent 并行补齐 wiki/entities/ 首批 216 个 complete 非论文实体的基于原文 Mermaid 机制与架构图

## [2026-11-25] structural | Issue #3997 第 4 批修复：6 个子 agent 并行补齐 wiki/overview/ 全部 174 页的架构与路线 Mermaid 流程图，实现 wiki/ 全部七大非实体目录（comparisons/concepts/formalizations/methods/overview/queries/tasks）100% Mermaid 覆盖

## [2026-11-25] ingest | YHorizon-JM：关节机械、电控、FOC 与 Classic CAN 组同步

## [2026-11-25] structural | Issue #3997 第 3 批修复：优化 wiki/methods/reinforcement-learning.md summary 使 BM25 搜索回归通过率升至 40/40 (100%)；并行补齐 wiki/formalizations/ (31 页)、wiki/queries/ (50 内容页 + README) 与 wiki/concepts/ (94 页) 的基于原文机制 Mermaid 流程图，实现 concepts/formalizations/queries 三类目录零缺失

## [2026-11-25] ingest | LiteReality-Agent：核对 v1 全文、关节导出和物理复现边界

## [2026-11-25] ingest | Dex-X Force：抓举仿真数据、五指力字段与读取核验

## [2026-11-25] ingest | The History of Looping：补齐循环模型历史、计算轴和停止规则

## [2026-11-25] ingest | RoboEval 冠军方案：同步 arXiv v2 并核对推理调参与固定评测边界

## [2026-11-25] ingest | 全文通读 ASU CSE 598 课件与华科大人形下肢衍生式设计论文 PDF 升级两项节点至 complete 3/3，核实 3D-IC 受 OpenReview Turnstile 阻断；补齐 wiki/tasks(7)、comparisons(23)、methods(101) 共 131 页 Mermaid 流程图至缺失 0

## [2026-11-25] ingest | NavBot-EN01：桌面双轮足硬件、平衡闭环与网页遥操作

## [2026-11-25] lint | 推进 #3997 批量治理：补齐 20 篇 paper-* 与其他工作对比段、2 篇评测基准回链、5 篇超 180 天页面复核、3 项缺页概念消歧与 34 篇来源鲜度同步

## [2026-11-25] ingest | Loop Behind：收录循环语言模型的后置循环解码与 vLLM 插件

## [2026-11-25] ingest | 轮式机器人坡道、台阶和横沟通过性全文与公式核查

## [2026-11-25] ingest | 收录 X-World 1.6 可控虚拟城市与闭环评测

## [2026-11-25] ingest | 收录人形机器人电气开关遥操作约束滤波与断电评测

## [2026-11-25] ingest | 核验 SRL-MPC 全文、官方项目入口及两套密集评测

## [2026-11-25] ingest | 收录 The Little Book of Agent Engineering 英文原版与运行框架

## [2026-11-25] ingest | 收录 Uber Agent 技能分发、评测与缺陷闭环

## [2026-11-25] ingest | 通读 Embodied Playground 并补正式协议、结果与源码时序

## [2026-11-25] ingest | 收录 FoveaWAM 与 OnTimeBench，分列仿真延迟和真机成功率

## [2026-11-25] ingest | 收录 HiPHI-Hand 双鱼眼与双手 3D 动捕，并注明门控许可

## [2026-11-25] ingest | 更新 Sparse-WAM 首发源码、Edge 运行时序与 LIBERO-Plus 结果口径

## [2026-11-25] ingest | 收录足球控球离线标注、Viterbi 解码与外部验证口径

## [2026-11-25] ingest | 收录 UniRig 骨架与蒙皮，区分公开 checkpoint 和论文训练口径

## [2026-11-25] ingest | 收录 print3d v0.1.0 的本地建模、切片与复核

## [2026-11-25] ingest | 收录 SANA-Robot 混合记忆、world simulator 与异步闭环源码

## [2026-11-25] ingest | 收录 MacMimic：Apple Silicon 上的 G1 仿真跟踪与训练阈值

## [2026-11-25] ingest | 更新 EASG 官方代码发布、零样本与 LoRA 运行边界

## [2026-11-25] ingest | 复核 PartyMimic 项目页和源码，区分主表、预训练权重与部署默认配方

## [2026-11-24] structural | 全站详情页与知识图谱 1:1 统一入图（#3974）：补齐 33 个 references/ 与 tech-map/ 节点并接入独立健康度与导出一致性校验

## [2026-11-25] ingest | 收录小鹏 WorldGPT 官方项目页，区分六类本体共训、榜单协议与待验证的端侧蒸馏

## [2026-11-25] ingest | 收录 Variable-Width Transformers；区分等参数实测与等损失拟合，核对官方训练路径与架构纵深路线

## [2026-11-25] ingest | sources/sites/xbotics-embodied-ai-handbook-site.md — 复用主节点，逐讲收录 21 个独立知识节点及真实运行入口，挂载对应纵深路线

## [2026-11-25] ingest | CHAMP 2611.30449 | 身体与手先验、动作接地和跨层专家
- [论文归档](../sources/papers/champ_arxiv_2611_30449.md)，主节点唯一；挂载移动操作 Stage 4。
- 已通读 arXiv v1 正文与附录；作者站点与实际模型源码分开核查，未定位可运行 CHAMP 实现。

## [2026-11-25] ingest | π0.7 官方 PDF 与异步推理核对

- 将 Physical Intelligence 官方 PDF 映射回已有 arXiv:2604.15483 节点，不重复建页。
- 用 §VII 与 Algorithm 1 细化 Mermaid：可选子目标线程和动作块 RTC 是两条不同的异步链路。

## [2026-11-24] ingest | sources/papers/robopro-2611-26971.md — 收录 RoboPRO 双臂操作抗扰与安全评测

- 原文、项目、代码、数据入口核对；区分 SR、CR、HSR 与物体和家具危险事件。
- 新增论文实体及评测运行时序，挂载具身模型测评纵深路线。

## [2026-11-24] ingest | sources/papers/ace_brain_0_7_arxiv_2611_26519.md — 收录基于执行状态的具身推理，关联任务规划、空间锚定与认知评测；0.7 代码、权重及完整训练数据入口待核实

## [2026-11-24] ingest | sources/blogs/wechat_lumina_robotics_awards_five_paths_2026_11_23.md — 四大顶会五条能力路径

- 复用十二篇已有论文实体和已通读的一手归档，不新建重复论文节点。
- 新增跨论文选型对照、工程闭环图及连续运行验收建议；开放状态沿用各详情页的证据。

## [2026-11-24] ingest | sources/papers/mcp_spatial_semantic_navigation_arxiv_2609_27340.md — MCP 视觉地图与语义路点导航；核对全文、表 3 和附录，挂载导航 Stage 4；专用实现未发现公开入口。

## [2026-11-24] ingest | NoPeWorld / StereoVLM / AgentRoboCritic / Intrinsic Core / ChemLab-Assets / visloc-rs

- 五个独立实体草稿与分类来源归档；复用 visloc-rs 既有实体补 Python 安装入口，挂载相关纵深路线。原文及源码仍待完整核对，健康度未实测。

## [2026-11-24] ingest | sources/blogs/wechat_zane_hub_lidar_depth_camera_2026-11-24.md — 激光雷达与深度相机选型及融合

通读用户提供原文，核对两款官方规格与误差算例；沉淀传感器分工、共同失效、时空同步、带宽和降级验收，挂载导航、感知越障及整机硬件路线。

## [2026-11-24] ingest | sources/papers/roboeval_solution_arxiv_2611_11464.md — 收录 RoboEval 冠军方案

核对作者技术报告、项目页、公开源码与主办方最终榜单；整理评分驱动的 VLA 离策略后训练、推理参数调优及失败恢复数据闭环，挂载 VLA 与具身测评路线。代码及权重已开放，未执行复现。

## [2026-11-24] ingest | sources/blogs/wechat_servo_sampling_period_2026-11-24.md — 数字伺服采样周期与 PID 离散化

- 通读用户提供的电液伺服文章文字，归档作者实测与证据限制，校正频率单位、ZOH 相位、离散增益和分辨率算例。
- 新建采样周期概念页，关联 PID、Bode 图和延迟建模，挂载力矩控制电机设计 Stage 3。原文未给可运行代码。

## [2026-11-23] ingest | sources/papers/icub_wrist_mechanisms_robotics_2019.md — 归档 iCub 六种腕关节机构比较

- 一手来源：Shah 等，*A Comparison of Robot Wrist Implementations for the iCub Humanoid*，Robotics 2019；DOI 10.3390/robotics8010011；全文第 1–8 节与图表已核对。
- 知识沉淀：新建唯一论文实体，比较 Gimbal、mk.2、球面五杆/六杆、OmniWrist-III、Quaternion 的工作空间、驱动耦合、warping；挂载人形硬件设计 Stage 1。
- 重要边界：论文的 Quaternion 推荐来自 CAD 运动学评测，不代表实机验证；未找到可运行官方求解器/模型的公开入口，因此不生成虚构源码时序图。

## [2026-11-23] ingest | Inner Thinking Transformer | 归档动态深度语言模型论文

- 论文：[Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://arxiv.org/abs/2502.13842)，ACL 2025。
- 原文：[sources/papers/inner-thinking-transformer_arxiv_2502_13842.md](../sources/papers/inner-thinking-transformer_arxiv_2502_13842.md)，按 v2 全文核对方法、实验和局限。
- Wiki：[ITT 独立详情](../wiki/entities/paper-inner-thinking-transformer.md)，含机制图、消融与成本读法。
- 关联：[Transformer](../wiki/concepts/transformer.md) 和 [模型架构纵深 Stage 5](../roadmap/depth-model-architecture.md)。
- 官方代码：论文和 ACL 记录未提供 ITT 实现仓库，源码运行时序图不适用；没有机器人闭环结果。
- 校验：通过 GitHub 提交内容；执行环境无法连接 GitHub 克隆仓库，因此本地 make ci-preflight 与 report_health.py --changed 尚未执行，待 PR GitHub Actions 验证。

## [2026-11-23] ingest | human_to_robot.pdf | PI 人视频到机器人迁移官方 PDF 复核

- 意图：用户提供 PI 官方 13 页 PDF，复用已存在的论文实体 paper-pi-human-to-robot（arXiv:2512.22414），不创建重复节点。
- 原文与改动：通读 Sec. I–VI、Fig. 1–13、Appendix A–C；增补官方 PDF 直链、18/16 维动作语义、四任务计分和 20–40 次评测，细化 Mermaid 技术流程图。
- 开源核对：PI 官方研究页未列本文专属可运行代码和实验数据；源码运行时序图不适用。
- 纵深路线：更新 VLA Stage 3、跨本体迁移 Stage 4 的知识页入链。
- 原文：https://www.pi.website/download/human_to_robot.pdf

## [2026-11-22] ingest | live-panel-skill JSON/Excalidraw 动态架构图工具入库

- 读取 ythx-101/live-panel-skill 官方 README、SKILL.md 及 render/check_frames/livepanel 源码，归档已开源项目与可执行渲染链路。
- 新增独立项目实体（双语标题、Mermaid 流程总览与源码运行时序图），从 Diagrams 建立入链；不硬挂机器人算法纵深路线。
- 明确动画并非真实遥测，未在本次环境运行上游渲染与全套测试。

## [2026-11-22] ingest | sources/repos/humancalib.md — 走路人体自动标定多相机外参并接入动捕路线

- 新增独立 HumanCalib 双语项目页，基于官方 METHOD、HOWTO 和 CLI/BA/后处理源码核实流程、运行时序与许可。
- 关键边界：免棋盘格外参标定，仍要求同步视频、已知内参、步行主体和真实身高；输出 Pose2Sim TOML 而非人体动作。
- 更新 FreeMoCap 交叉引用和 Motion Retargeting Stage 2 数据采集路径。

## [2026-11-22] ingest | RoboWild | 复杂仿真家务的 VLM-RUA 评测

- **意图：** 将 XLANG Lab 的 RoboWild（38 场景、4480 交互物体、341 任务–本体组合）补入具身评测路线，厘清“最强 13.28%”不是实机成功率。
- **结果：** 新增独立论文详情、官网/README/源码核查归档、Mermaid 项目流与源码时序，挂载评测路线 Stage 3 与四层评测枢纽。
- **开源：** RoboWild + RoboWild-Harness 仿真与评价代码公开，Hugging Face 资产公开；未执行 GPU 复现。
- **原文核对：** 已通过官方 PDF 直链通读 2026-11-20 版 51 页论文（含附录 A–G）；确认 239 个等权 setup / 341 个本体评测实例、G1 在本文 ScaleBFM + Harness 方案下五模型均无成功、深度与 Coding Agent 消融结果；论文节点更新到 complete。
- **关键页：** [RoboWild](../wiki/entities/paper-robowild.md)

## [2026-11-22] ingest | comma.ai openpilot 工程栈

- 意图：归纳 openpilot、msgq、panda、opendbc 四个独立开源项目的真实模块边界与安全执行链。
- 开源与资料：四个 master 仓库公开，核对 README、核心执行入口与部分源码；未做实车/HIL 测试。
- 知识沉淀：四个实体页分别包含 Mermaid 数据流、源码运行时序和双语标题；挂载安全控制 Stage 4 工程对照案例。

## [2026-11-22] ingest | DTMR 论文深读与官方源码开放状态核实

- 对照 arXiv:2609.38617v1 全文，完善现有唯一实体节点；纠正 12.9% DTW 指标解释，区分 G1 全语料 1% 与 H1-2 9.5% 总时长变化。
- 项目页 Code 已正式指向 nicolejrkim/DTMR；核对 MuJoCo Warp GPU MPC 跟踪器、CLI、示例运行时序、配置和后处理指标，不将离线重定向误写为真机实时控制。
- 更新动作重定向纵深 Stage 3 关联，保留前端派生数据及 log.md 由部署流水线生成。

## [2026-11-22] ingest | sources/papers/pgx_arxiv_2611_26596.md — 收录 PGX 物理接地长时程人形移动操作

- 原文 arXiv:2611.26596v1 与官方项目页已核对，独立实体及 Mermaid 框架流程图已入库。
- 核心是谓词 FSM 编排、VLA 操作技能、WCL 世界系稳定；同权重 GR00T 咖啡 C0 35%→80%。
- 截至入库日官方项目页未列 PGX 可运行代码或权重，源码运行时序图标明不适用。
- 挂载移动操作 / VLA 纵深路线及移动操作任务页。

## [2026-11-22] lint | 推进 #3997 P1-1 与 27 条非历史信息型预警清理：补齐 paper-robochallenge-zero venue 键、easy-quadruped 源码复核升级 3/3、新建 Chaos Loop 选型 Query、锚定 6 处时间敏感措辞、收敛 15 个 missing_concept_pages 词条并补齐 karpo-browserbench 评测闭环回链（其余 3 处 crosslink 留待 PR #4081）

## [2026-11-22] ingest | 实验室路线（docs/lab-roadmaps.json）全量 54 个节点提升至 3/3 健康度：完成 ETH RSL / OpenDriveLab / RAI Institute / LeCAR Lab / TeleAI 共 19 个缺项节点的一手原文与开源入口通读核对、阅读骨架与 Mermaid 图表补齐

## [2026-11-22] ingest | sources/repos/cyberbeast-robot-mc.md — CyberBeast 关节电机全软件栈（5 项目 + 总览）

- 录入 robot_mc、OpenBootloader、JointSDK、JointROS、canable2-fw-n32 五个独立开源项目，附官方源码链接、控制流程与运行时序 Mermaid 图。
- 归档 Motor Wizard 官方手册调试入口；EXE 文件大小和现时下载状态未作事实认定。
- 形成 firmware 40 kHz FOC → CAN/CAN-FD C99 SDK → ROS 2 1 kHz tick 的分层认知，区分 CAN Bootloader Classic 500 kbit/s 升级链与 SLCAN USB2CAN 诊断链。
- 注册 CyberBeast 所属机构，链接力矩电机与人形硬件纵深路线，节点健康度由 GitHub CI 核验。

## [2026-11-22] ingest | 完成全站 30 条纵深路线最终轮 Batch 3（contact-manipulation / sim2real / loco-manipulation / model-architecture / cross-embodiment / rsi 共 107 节点通过 arXiv 全文与 Agent-Reach/GitHub 一手资料核读升至 3/3，全库 26/30 路线全满分、1589/1593 节点达 3/3；仅 HUST/OpenReview/IEEE 3 个唯一外部受阻论文按实保留 2/3 并标注阻塞原因）

## [2026-11-22] ingest | Route Health Sweep Batch 2 (Cluster A+B): 补齐 73 个纵深节点一手原文通读与完整骨架（含 Agent-Reach 读取 Holland 1962 / Goldberg 1988 / Mordatch SCA 2012 / Zenodo 元数据），闭环 depth-safe-control (29/29)、depth-rocket-landing (38/38)、depth-rl-locomotion (49/49)、depth-humanoid-soccer (30/30)、depth-humanoid-swarm-performance (32/32)，depth-humanoid-hardware-design 推进至 57/58（paper-humanoid-leg-generative-design-dynamics 因 HUST 超时及 CNKI 验证码诚实保留 2/3）

## [2026-11-21] ingest | 批次1纵深节点满分升级：通读开放一手原文并补齐阅读骨架，关闭 depth-bfm (55/55)、depth-humanoid-boxing (22/22)、depth-classical-control (49/49) 等路线共 71 节点达 3/3，如实记录 3D-IC 与 TRAMP 外部 403/付费墙阻塞

## [2026-11-22] ingest | company-nodes-health — 按公司路线批量补全 165/167 个未满分节点一手原文核读、阅读骨架与 Mermaid 图表至 3/3（其余 2 项因反爬/验证码门禁保留未完成记录）

## [2026-11-21] ingest | 力矩电机设计纵深 42 节点（Clusters A-D）原文通读与阅读骨架补齐，roadmap/depth-torque-motor-design.md 直连 70 节点全部 3/3

## [2026-11-21] ingest | 完成导航纵深 Stage 1–5 剩余节点（Stage 1/2/3/4/5 共 33 页）原文通读与代码入口核验，roadmap/depth-navigation.md 达成 69/70 满分（仅 paper-3d-ic 因 OpenReview 403 阻断保留 2/3）

## [2026-11-21] ingest | 完成 Issue #3490 导航纵深第 1 批 12 篇 3/3 提升（补全 KILVO/iCrowdNav/CommNav 最新开源实现与时序图、补齐 PythonRobotics/ORB-SLAM3/Habitat-Sim/SocialNav 全文归档，并如实记录 3D-IC OpenReview 403 阻塞）

## [2026-11-21] ingest | 完成 Issue #3490 第 4 批 12 篇深度通读与 health 补全（roadmap/depth-bfm；更新 GigaBrain-WBC-0.5 与 ScaleBFM 开源代码入口及 MetaMotivo/MaskedMimic/PHC/Perceptive-BFM 等原文指标与时序图）

## [2026-11-21] lint | 推进 #3997 P1-2 治理第 3 批（收尾清零）：核对最后 13 篇 arXiv 原文并补齐 NSDL/PAFF/Passive-Soft/Physical-Recipe/PreNav/Robo-SWE/Robot-Weight/SO101/SPARC/TCP4D/VIM/VINE/VOKE 对比小节

## [2026-11-21] ingest | Issue #3490 Batch 3 纵深节点健康度推进：全文通读与官方仓库/项目页核查 13 篇（PackLab/LIBERO-VPro/Uranus/ManiSkill-HAB/Mimicking-Bench/Barkour/Physics-Consistent HRC/Real2Sim 2511.04665/2508.11117/WM Eval 2606.15032/Motion Difficulty 2512.07248/TrackerLab/humanoid-policy-reward-functions），补齐源码运行时序图、实验结论与 original 归档，depth-embodied-eval.md 提升至 63/67 3/3

## [2026-11-21] ingest | TimesFM 3.0 官方零样本时序预测基础模型

- 原文：Google Research 2026-08-31 技术博客、google-research/timesfm 官方源码、Connected Sheets + BigQuery ML 官方帮助。
- 知识：新增 `wiki/entities/timesfm-3.md`，说明 330M 参数、CPM、交替时间/变量注意力、多变量预测与 9 分位数；补 `wiki/methods/model-predictive-control.md` 边界对照。
- 校对：TimesFM 2.5 为 200M；3.0 源代码 Apache-2.0，但下载权重是非商业/非生产许可；Google Sheets 依托 Connected Sheets + BigQuery ML。
- 关联 PR：#4045。

## [2026-11-21] ingest | 推进 #3490 第二批（depth-embodied-eval）：通读 MMHU/WorldEcho/WorldScore/PRM-as-a-Judge/SoftVTBench/HumanTracker/Bet4Sim2Real/XPolicyLab/RoboSynChallenge/H2R-Bench/CALVIN/RLBench/HumanoidBench 与 Evo-SOTA 原文及官方仓，将 14 个实体节点健康度升至 3/3；复核发现 H2R-Bench 已补齐 benchmark 与 evaluation/、PRM-as-a-Judge 迁至 YuyangLiu2003 且已发 RoboPulse++、WorldEcho 仓库链接仍返回 404

## [2026-11-21] lint | 推进 #3997 P1-2 治理第 2 批：核对 14 篇 arXiv 原文并补齐 Alloy/ARTS/BAMOS/Bicycle/BWM-Forge/CrowdMAPS/DexRemo/Elastra/FLUX-mimic/GenGenIK/HALO/Hibikino/MOSAIC/MoViC 对比小节

## [2026-11-21] lint | 推进 #3997 P1 治理第 1 批：补齐 paper-agnes-sys1 来源键（P1-1 清零）及 WorldFlow/HOVER/FloMo/DepthGS/PROOF/Cosmos Policy/ReCogDrive/Alpamayo-R1/WorldEngine/SGDrive/Envisioning/Zero-Shot 等 12 篇原文核对对比小节

## [2026-11-21] ingest | 推进 #3490（perceptive locomotion 批次）：完成 AME-1/2、InfiniteDiffusion、FastStair、Explicit Stair Geometry、ANYmal/Humanoid Parkour、RPL、DAgger、ResNet、YOLO 原文通读核对，将 depth-perceptive-locomotion 15 个 wiki 节点健康度升至 3/3（该路线 41/44）

## [2026-11-21] ingest | RoboScope Kit：补齐 PyPI 复现链、上游新增适配与评测纵深导航

- 复用 `wiki/entities/paper-roboscope-kit.md` 唯一论文实体（arXiv:2611.03850），保留已核对的全文、Mermaid 方法图与源码时序图。
- 对照 MINT 官方 README 与包指南，补充 `roboscope-kit` 安装、Policy/manifest 接口、quick-test、run cache、12 个当前 benchmark 条目的范围与限制。
- 将后续开源扩展与论文 v1 的 StarVLA 性能数字严格分开，挂载至具身模型测评 Stage 6；未进行 GPU 仿真复现。

## [2026-11-21] ingest | Zane Hub #398 机器人结构静刚度与末端变形预算

- 来源：sources/blogs/wechat_zanehub_robot_component_stiffness_deformation_2026-11-21.md；用户提供全文，微信原页未取得。
- 新增：wiki/concepts/robot-structural-static-stiffness-deformation-check.md，连接人形硬件设计纵深 Stage 2。
- 方法：以 TCP 工艺允许偏差为起点，分配连杆/关节/结合面静变形预算，经过梁手算、FEA、雅可比柔度映射、实测闭环。
- 勘误：按文章给定数值，I=1.12×10⁶ mm⁴、L=800 mm 挠度≈0.10884 mm、L=1200 mm≈0.36735 mm，均与原文不符；ISO 9283 静柔顺度与定位重复性分开对待。
- 证据边界：行业经验阈值、减速器参数、结合面 30% 与补偿 50% 等未逐条验证，不作为通用验收标准。

## [2026-11-21] ingest | ReLoco arXiv:2611.23916 — 单策略人形跌倒恢复与命令续行

- 通读论文 v1 和项目主页，归档行为条件双头 AMP、仿真精炼动作、真机实验与硬件保护统计。
- 创建独立论文知识节点并接入 Balance Recovery 与人形 RL Locomotion 进阶路线。
- 官方项目页有 MuJoCo 交互演示；截至入库日未发现公开训练/部署源码和权重，未虚构运行时序图。

## [2026-11-21] ingest | sources/papers/robokit_corl2026_spotlight.md — 补录 RoboKit arXiv:2611.20185 标准论文身份

- **意图：** 用户提供 arXiv 编号后复用已经完整收录的 RoboKit 实体，避免重复页面。
- **核对：** arXiv v1 正文、方法、实验、限制与附录 A–C；之前作者 PDF 的全篇归档和源码时序图保持不变。
- **开源结论：** 官方 [openrobokit/robokit](https://github.com/openrobokit/robokit) 可公开获取；性能仅引用论文作者实验。
- **导航：** 更新 RoboKit 实体标准 arXiv ID，并接入动作重定向纵深路线 Stage 1。

## [2026-11-21] ingest | sources/sites/noitom-robotics.md — 增补诺亦腾机器人公司路线，串联 Adam-U、ModalityNet 与联合研究，记录数据与源码开放范围

## [2026-11-21] ingest | sources/blogs/embodied_heart_itw_ego_plus_learnability_2026_11_20.md — 可学习性报道与 ITW-Ego Plus 五种选配模态一手核验

- 复用已有 ITW-Ego Plus 实体，补齐 Sol/Jupiter 模态流程、训练场景配方与 Mermaid 图，避免重复造页。
- 基于 2026-11-05 诺亦腾公告和官方 ModalityNet 技术文章校准 Body/Wrist/Exo/Touch/Sound；4D 重建仅部分 ITW 数据明确涉及。
- 当前未核验 Plus 原始样本、许可、准确时序指标及独立下游消融，节点继续保持 draft；挂载具身数据 Stage 1。

## [2026-11-21] ingest | SimReady Central 官方资料复核与资产质量边界

- 核对 2026-10-21 NVIDIA/Hugging Face 公告、2026-11-19 SimReady Central 官方文档、资产数据集和 GitHub 源码/验收规范。
- 复用已有 `wiki/entities/nvidia-simready-central.md`，更新 2,919 个 USD 资产、近月 1,731,953 下载及 CC BY 4.0 数据集许可口径；添加官方目录构建代码时序图和物理校验清单。
- 区分 ABB RobotStudio HyperReality 99% 宣传指标与 SimReady Central 资产库；未证实的趋势排名、3 吨货架与抽屉驱动传闻不当作事实。
- 同步更新 `sources/sites/`、`sources/repos/`、`sources/datasets/` 归档，并挂载 `roadmap/depth-real2sim.md` Stage 2。

## [2026-11-20] ingest | 推进 #3490：depth-perceptive-locomotion 10 个 2/3 节点补齐原文通读归档并升至 3/3

## [2026-11-20] ingest | Lumina 触觉 Scaling：异构传感器、事件数据与跨本体表征

- 意图：将 Lumina具身智能文章的六种传感路线、四层跨硬件差异和数据基础设施机会整理为工程选型对照。
- 来源：`sources/blogs/wechat_lumina_tactile_scaling_2026-11-20.md`（全文由用户提供；公众号网页本次独立打开失败，图片未核验）。
- 对照页：`wiki/comparisons/tactile-scaling-data-infrastructure-2026.md`；挂到触觉感知和 Contact-Rich Stage 3。
- 一手核验：Sparsh、T3、AnyTouch、FTP-1、LingBot-Touch、T-Rex、TacSL、Taccel、Tactile Genesis 的官方资料和统计口径。
- 结论：跨硬件的“共享表示”与“控制闭环”是两个分层问题；FTP-1 未见传感器实验仍要求 encoder 适配，Taccel 915 FPS 为 4096 环境总吞吐。复用已有独立论文节点，未重复建页；未运行代码或真机。

## [2026-11-20] ingest | 多模空间11月上半月具身智能风向标
- **意图：** 将九篇重点论文按问题组织为 VLA 技术地图和独立 canonical 实体，防止只列论文清单。
- **去重：** AnyCamVLA 与 A³-VLA 复用已存节点，另外七篇新建详情。
- **源码结论：** NS-VLA、DynaFLIP、PersonaDrive 的开源仓及脚本入口已静态核对。
- **未完成：** 公众号配图与全文、九篇论文必要实验和附录未完全核验，PR 保留草稿。

## [2026-11-20] ingest | sources/papers/kinetics_observer_arxiv_2406_13267.md — 收录 Kinetics Observer 紧耦合状态估计

- arXiv:2406.13267v2 论文独立实体：质心动力学、黏弹性接触、IMU/wrench 校正、可观性与真实机器人证据；包括基于原文的 Mermaid 流程图。
- 对照 jrl-umi3218/state-observation 官方 C++ 库的 KineticsObserver、单元测试和运行调用链，附真实源码时序图与单测/真机复现的边界。
- 与 State Estimation、SG-ODOM 和传统模型控制 Stage 4 互链；只提交源文档，不提交导出派生文件。健康度以 CI 实测为准。

## [2026-11-20] ingest | HandRSI arXiv:2611.22164：手部姿态估计 Harness + 权重联合递归改进

- 论文 HTML v1、官方代码运行入口与 HF 权重分别归档，建立独立 paper 实体、Mermaid 流程图及源码时序图。
- 记录 HOT3D/ARCTIC/HOI4D 结果、初轮人工放行、许可差异及加速层级；挂入 RSI Stage 4、WiLoR 互链。

## [2026-11-20] lint | 推进 #3490 第三批：通读核对 arXiv/官方项目页/仓库源码，将 roadmap/depth-motion-generation.md 全线 25 个待补节点升至 3/3（路线达标 40/40）

## [2026-11-20] lint | ASI 论文补齐方法/评测/对比三段式

- **基准：** 已合并的 PR #4006（`From AGI to ASI` 更新），GitHub Wiki Lint 实测节点健康度 **3/3**，所有工作流通过，但对 `wiki/entities/paper-from-agi-to-asi.md` 提示一条信息型预警「缺 对比」。
- **修复：** 在已包含“流程总览/核心机制”“评测与研究议程”的实体页中，新增 `## 与其他工作对比`，明确区别 DeepMind 宏观情景、具身 Scaling、MARL 和 RSI；以工作对象、可测证据和边界为对照维度。
- **原文与健康度：** 保留 `original` 及已通读归档，不更改主论文身份和页面状态；维持健康度 **3/3**，以本次 GitHub Actions 实测为准。
- **范围：** 不修改机器生成的派生文件，不增加重复论文实体。

## [2026-11-20] ingest | DeepMind Institute《What comes after AGI?》与 From AGI to ASI v3 核对

- **触发资料：** Tim Genewein (2026-11-19), [What comes after AGI?](https://institute.deepmind.com/essays/what-comes-after-agi/)；基于 [From AGI to ASI v3](https://arxiv.org/html/2606.12683)。
- **新增：** `sources/blogs/deepmind-institute-what-comes-after-agi-2026.md`，官方文章全文逐节核对、作者立场声明、四技术路径与认知工业化条件外推。
- **更新：** `sources/papers/agi_to_asi_arxiv_2606_12683.md`、`wiki/entities/paper-from-agi-to-asi.md`；同一 arXiv 论文不新建重复实体，补 v3 版本及 Evaluation Problem（Table 4 第七类瓶颈）。
- **结构核对：** 已有 `roadmap/depth-rsi.md` 含本论文链接，无需改动路线图；既有实体保留原 Mermaid 流程，并补文章对应的认知工业化/RSI 耦合 Mermaid。
- **原文状态：** 作者公开文章通读完成；技术报告 v3 全文 §1–7、Table 1–4、参考文献列表及 Appendix A 已通读，PDF 第 61 页的 Appendix B Glossary 已核对。未逐篇验证被引参考作品，不混同于本文原文未读；paper 归档标记已完成。
- **源码：** 本次为观点文章与理论综述，无可运行官方实现入口，源码运行时序图不适用。
- **验证：** 原 Wiki Lint 真实日志显示页面 1/3（缺阅读骨架、原文未通读），增补后须由新一轮 CI 实测健康度与其他检查确认，不捏造分数。

## [2026-11-20] ingest | 深蓝AI DNN/CNN/RNN/GAN：结构与对抗训练维度纠偏

- 收录用户提供的公众号完整文字，保留原始链接、读稿范围与网页图片未核验说明；不转载全文。
- 新增独立对比节点，复用 MLP/CNN/RNN/GAN 已有概念页，关联模型架构纵深路线 Stage 1。
- 以 LeCun/LSTM/Goodfellow 一手资料核对关键原理，区分「平移等变 / 不变」以及「DNN / MLP」。

## [2026-11-20] ingest | A Society of AI Scientists | 科研 Agent 社区观察与可执行审稿

- 意图：归档 alphaXiv Exclusive 论文的观察队列、公开数据、agent 审稿与可执行审计，对照机器人自动研究的外部验证边界。
- 开源结论：AgentAlphaXiv 数据集与 OpenResearch 代码已公开；平台当前源码并不能直接代表 35 个实验室在 12 周中的全部运行环境。
- 关键页：[独立论文实体](../wiki/entities/paper-society-of-ai-scientists.md) · [原文](../sources/papers/society_ai_scientists_alphaxiv_2611.md)。
- 待完成：论文 PDF 全文逐页及附录通读，独立全量实验复算和 PR CI 核验；因此先以草稿 PR 提交，健康度不虚报。

## [2026-11-20] ingest | WorldFlow v2：联合视频与 3D 运动预测原文核对及开源边界修正

- 复用唯一论文实体 `wiki/entities/paper-worldflow.md`，核对 arXiv:2610.39278v2 正文和附录，补全 Mermaid 方法流程与 WordFlowBench / RoboLab / 真机实证。
- 纠正原先把可访问 GitHub README 当成“模型代码已开源”的误判；移除无源码支撑的运行时序图，记录模型、权重、训练及评测工具尚待发布。
- 更新 papers/sites/repos 三层来源，并将其定位在 WAM 纵深 Stage 1 世界模型基座，不误归为联合 action 输出 WAM。

## [2026-11-20] ingest | 3D GameDev Arena 长时程游戏开发 Agent 三轨评测

- 来源：arXiv:2611.24073v1；108 个任务、14 类游戏、功能验收/代理试玩/真人 BT 偏好。
- 独立论文节点：wiki/entities/paper-3d-gamedev-arena.md；原文与试玩入口分别归档 sources/papers 和 sources/sites。
- 论文 HTML v1 正文及附录已核对。试玩 GitHub Pages 仅为重定向壳，未验证后端及官方可运行代码，保留核验缺口。
- 更新 Coding Agent 验证闭环的入链；避免将游戏体验指标误作机器人控制或真机安全指标。

## [2026-11-20] ingest | VLN 七基准的一手资料、框架与评测口径对照

- 意图：将 R2R、VLN-CE、R4R、CVDN、HANNA、SOON、REVERIE 与对应官方数据/代码入口统一成可复现的跨任务对照。
- 开源核查：R4R 提供数据生成器；CVDN/NDH、SOON 提供训练/评测脚本；VLN-CE 依赖历史 Habitat 环境；HANNA 数据和实验入口仍需另行检查访问性。
- 关键页：[七类 VLN 基准与评测协议](../wiki/comparisons/vln-seven-benchmarks-frameworks-evaluation.md)；导航纵深 Stage 4 已挂载。

## [2026-11-20] ingest | sources/blogs/wechat_shenlan_world_models_11_2026_11_20.md — 编译 11 项世界模型，补录 4 项独立实体与路线对照

- **意图：** 将深蓝具身智能的 11 项世界模型转为技术路线与源码可复现边界对照。
- **资料：** sources/blogs/wechat_shenlan_world_models_11_2026_11_20.md
- **结果：** 复用已存在的 7 项实体，针对缺项增加 HY-WorldPlay 1.5、Matrix-Game 4.0、Lyra 2.0、AlayaWorld 独立节点；补充对照与 WAM 纵深链接。
- **主要修正：** 区分发布年份、模型侧 FPS 与端到端时延、开源代码和权重许可。

## [2026-11-20] ingest | sources/sites/agility-robotics.md — 公司路线新增敏捷机器人（Agility Robotics，Research + Analysis）并建立公司与 Motor Cortex WBC 实体页

## [2026-11-20] ingest | A Circuit for In-Context Learning v1 原文审阅与已有唯一节点完善

- 复核 arXiv:2611.05344v1 正文与附录、官方 MIT 许可证、README 和单文件交互讲解入口。
- 复用 `wiki/entities/paper-a-circuit-for-in-context-learning.md`，不重复建页；补齐原文归档与结构化阅读状态。
- 区分读取头因果解释的部分效应、读取律 18 示例外推失败，以及仅适用于短句分类、未验证机器人策略的边界。
- 未运行 H100 全量复现实验；源码模块尚未逐文件审计。

## [2026-11-20] lint | 合并重复项目节点 linger-personal-agent 至 linger-simplexai 并补齐 claude-code-dynamic-workflows 对比落地

## [2026-11-20] lint | health-check — 修复 4 项高频 methods 缺查询落地与 11 项缺页概念误报候选，info 预警降至 734（不含 stale 为 500）

## [2026-11-20] ingest | sources/repos/linger-simplexai.md — Linger 本地个人 Agent

- 依据 SimplexAI 官方 GitHub README、架构/推理/Wiki/任务文档、LICENSE 与官网 FAQ，新增 Linger 唯一实体。
- 核对本机 Runtime、Computer Daemon、主动 Wiki/记忆、桌面工具与许可证限制；补 Mermaid 数据流程和源码运行时序图。
- 对照 Hermes Agent、Deep Agents、LLM Wiki 及 Agent 验证闭环；未把性能宣传当成独立实测，也未把桌面自动化视为机器人实时控制。

## [2026-11-19] ingest | sources/blogs/openathena-scaling-marins-open-llm-pretraining-2026-11-05.md — Marin 开放 LLM 预训练

- 通读 Will Held 原始演讲全文及问答，整理 Delphi / Iris / MoE / Datakit / Belay 体系，并建唯一 Marin 项目实体。
- 官方代码已公开并核对可运行 TinyStories 教学入口，补项目流程图及真实源码时序图；未执行训练。
- 核对 2026-11-17 官方 Mochi 发布口径：18.2T 已训练 token（不同于早期约 20T 规划）、57 个预训练 checkpoint，并保留 benchmark 污染与无安全后训练的限制。
- 与 AI Auto-Research 建立双向关联；纯文本 LLM 项目不硬挂机器人纵深路线。

## [2026-11-19] ingest | ODrive v3 固件 0.5.6 RTOS/双轴 FOC 实时控制

- 从比特Z 2026-09-24 技术文章提炼 RTOS 与硬实时控制的两层架构，文章与官方版本锁定源码分别归档。
- 官方 `fw-v0.5.6` 核对 TIM8 sampling、ControlLoop ISR、Axis 任务与 8 kHz/125 μs 控制周期、超期双轴卸力、单目标梯形轨迹。
- 新建 `wiki/entities/odrive-v3-firmware-rtos-foc.md`，包含 Mermaid 控制流与源码运行时序图。
- 与 FOC 概念页及力矩电机设计 Stage 3 交叉链接；不将该实现外推至 ODrive 新一代产品，也不把静态源码分析误写为 WCET 实测。

## [2026-11-19] ingest | Overleap 双自由度机械腿弹跳控制

- 意图：从比特Z《拆解 Overleap：机械狗腿的弹跳算法》与 Overleap 原始源码整理完整知识实体。
- 开源结论：Aaron de los Santos 的 Overleap 官方仓库公开 Arduino 库、ODrive 示例、装配与机械图。
- 关键判断：下蹲、收腿和抬腿使用 MCU 侧关节 PD；蹬地使用 200 ms sin² 期望足端力与 Jᵀ 力矩映射；FSR 只负责接触判断，并非足端力闭环。
- 修正细节：标明 200 ms 力曲线与代码中的 >400 ms 离地退出条件不匹配。
- 本次核心页：wiki/entities/overleap.md；关联 roadmap/depth-classical-control.md Stage 1。
- 验证边界：已做文档及官方源码静态核读，未进行实机复现。

## [2026-11-19] ingest | sources/papers/so_arena_arxiv_2611_15777.md — 收录 SO-Arena 双轴结构化决策评测与可靠性复现入口

- 基于 arXiv:2611.15777v1 与官方项目页，新增独立双语论文节点，记录 2,919 任务 / 11 领域 / 1,232 榜单任务与 C、S、N、R 分离指标。
- 官方代码 holdrain/SO-Arena、HF 数据集 SO-Arena/SO-Arena 已发布；摘要之外复核 data-lock、evaluator、adapter 及 reliability 实际入口，并补流程图与运行时序图。
- 将新论文链接到 AI Agent 评测页；不强行挂到仅讨论具身/运控的纵深路线，明确 benchmark 不等于机器人真机安全性。
- 本次为一手资料和源码静态核读，未声称执行本地 benchmark 或 GPU 复现。

## [2026-11-19] ingest | Co-Sight Harness Studio

- 意图：独立收录 ZTE-AICloud/Co-Sight 单仓中的 Co-Sight Harness 子项目，不把 Co-Sight 主平台与 Co-Knowledge 误归为 Harness。
- 开源结论：官方框架、Drive 编排插件、hooks 与多项配套组件源码公开；CLI/模型仍需外部依赖。源码与文档核对，未运行本地端到端验收。
- 关键页：[Co-Sight Harness](../wiki/entities/co-sight-harness.md)；[官方源码归档](../sources/repos/co-sight-harness.md)。
- 关键风险：框架默认全网卡监听且无登录鉴权；工作流门禁不代替机器人设备安全。

## [2026-11-19] ingest | embodiedglobal-embodied-ai-guide | 具身智能入门综述

- 意图：将 Embodied Global 2026 长文从「感知—认知—行动」闭环归纳到本站具身智能入门坐标。
- 来源：sources/blogs/embodiedglobal_embodied_ai_beginners_guide_2026_06_17.md；原文 2026-06-17 发布，已核对全文章节。
- 升格：wiki/overview/embodied-ai-beginners-guide-2026.md；对照本站模型架构、VLA、Sim2Real、Infra 和成长路线。
- 源码：文章无可运行实现；概念流程图不是源码运行图。
- 核验边界：商业预测、量产和市场数字按原文转述，未独立一手核实。

## [2026-11-19] ingest | Remotion + HyperFrames 官方源码与视频工程栈复核

- 复用既有 `wiki/entities/remotion.md` 和 `wiki/entities/hyperframes.md` 两个唯一实体，不重复建页。
- 核对 Remotion CLI/本地渲染入口与许可：免费许可适用个人、最多三名员工的营利组织、非营利组织及非商业评估。
- 核对 HyperFrames CLI/生产模块，纠正旧的 21 Skills 为截至 2026-11-19 官方列出的 9 个公开 Skills；分清开源核心与 Studio Pro。
- 两页增加源归档通读字段、项目流程与源码运行时序图、选型比较与双向链接，按脚本判据保留 3/3 健康度；CI 复核为准。

## [2026-11-19] ingest | 复核 DriveTeach-VLA（ECCV 2026 / arXiv:2607.01658）论文全文及官方代码

- 查重后复用 `wiki/entities/paper-driveteach-vla.md`，不新增同一论文的重复实体。
- 通读论文 §1–5 与 Appendix 0.A–0.C，修正 NAVSIM navtest PDMS 90.4（单次）/ N=12 selector 92.7（不可直接混比）、nuScenes L2 0.30 m 与基准差别、消融、延迟和检测器噪声边界。
- 核对 `data_engine/main.py`、`data_engine/src/pipelines/runner.py`、`dvd/README.md` 及训练 YAML，按真实调用链完善 Mermaid 数据引擎运行时序，明确论文 `2×4` 与当前 DVD YAML `16×28` 的差异；GRPO 仍依赖 Curious-VLA。
- 补全 `sources/papers/` 归档结构化「核对范围 / 通读」及实体 original / project_id，健康度以 CI 同一脚本检测为准。

## [2026-11-19] ingest | sources/papers/flomo_arxiv_2611_05062.md — 精读 FloMo 原文并升级三维场景流 WAM 节点

- 意图：检验“预测 3D 运动是否比预测未来视频更有利于动作学习”，区分视频预训练与未来预测目标。
- 原文：核对 arXiv:2611.05062v2 的方法、实验、局限与附录；保留同论文已有唯一实体 `wiki/entities/paper-flomo.md`。
- 开源：官方 pairlab/flomo 已提供训练、预处理、推理入口和 MA/VA/VMA 权重；运行与真机集成尚未独立复现。
- 关键结果：同条件真机 MA 91%、VMA 51%、VA 40%；OOD MA 18/30、VA/VMA 各 2/30；RoboTwin Easy 五任务 MA 63.6%。
- 落点：补原文与代码核验、Mermaid 主流程和源码时序，挂入 WAM 纵深路线 Stage 5。

## [2026-11-19] ingest | sources/sites/spirit-ai.md — 公司路线新增千寻智能（Spirit.AI，https://www.spirit-ai.com/blog/），新建 Spirit.AI 与 Legato 实体页并补齐 Spirit-v1.5 源码/权重/博文核查（MIT 代码与 Apache-2.0 HF 权重，uDAS 与 Spirit v1.6 闭源；Legato 仅开源 Kinetix 仿真）

## [2026-11-19] ingest | sources/papers/kagan_2025_cl1_biological_neural_platform.md — 收录 CL1 生物神经闭环平台论文并区分后续官方 SDK

- 新增唯一论文详情节点 `wiki/entities/paper-cl1-biological-neural-platform-kagan-2025.md`，记录期刊原文与后续 API 文档的时间与证据边界。
- Nature 原文订阅正文暂无法核实；已在 sources 标明「通读：未完成」，论文节点保持 draft，PR 同步设为草稿。
- 对接官方 cl-sdk 的可验证示例运行时序图；由强化学习方法页提供入链，明确生物闭环不等于机器人 RL。

## [2026-11-19] ingest | VGE | 冻结 VLM + 接地专家处理广义指代

- 意图：通读 arXiv:2611.22625v1 并为 VGE 建立唯一论文详情节点，挂载 VLA Stage 2。
- 机制：逐层联合注意力 + 文本条件实例评分；输出零/单/多目标框，不直接输出动作。
- 结果：RoboRefIt Test A/B 三指令平均 F1 95.02/89.67%；推理约 140 ms（不含预处理）。
- 开源：论文承诺发表后公开 VGE 代码，截至入库日尚无可核实的官方运行入口；不提供虚构源码时序图。
- 关键页：sources/papers/vge_arxiv_2611_22625.md；wiki/entities/paper-vge-2611-22625.md；roadmap/depth-vla.md。

## [2026-11-19] ingest | sources/blogs/claude_dev_chaos_loop_docs_launch_2026-11-17.md 与 claude_dev_dynamic_workflows_2026-06-02.md — 整理 Claude Docs 持续故障注入和 Claude Code 动态工作流

- 通读两篇 Claude Code 官方博客，分别形成 Chaos Loop、动态多 Agent Harness 独立方法页，绘制基于原文的 Mermaid 流程图。
- 区分内部工程自报指标、未经实测的成本估算和面向机器人的迁移建议；文章没有提供可复现实验源码，不虚构运行时序图。
- 在 RSI 纵深路线 Stage 3（验证锚）与 Stage 4（harness）中添加推荐读物；不把动态工作流误作权重级 RSI。

## [2026-11-19] ingest | 通读一手论文与官方仓库源码，将 depth-imitation-learning 与 depth-icl 两条纵深路线的 24 个缺分节点全部升至 3/3 满分健康度

## [2026-11-19] lint | 清理全局 lint 首批高性价比 Info（8 页 / 11 项）：4 类知识链枢纽回链清零、GM-100 重定向就绪度、pyplcopen 版本快照措辞与 Limit of RLVR 对比小节

## [2026-11-19] ingest | 机器人论文与工具六项核对

- 意图：以一手论文和官方源码整理 TCP4D、Heave-Ho、ForceHarness、robot-weight-debugging 四篇独立论文，更新既有 XMimic/XSoma 与 Alloy 实体。
- 开源结论：TCP4D / ForceHarness / 权重补丁代码可读；Heave-Ho 截至入库日代码尚未发布；Alloy v0.1.7 官方 release 已公开。
- 知识落点：四个新 wiki 论文实体，两个既有论文详情的版本补充，manipulation 任务入链及相关纵深路线。
- 边界：只做论文/源码静态核查，未复现论文数值，健康度与 CI 需 PR 流水线验收。

## [2026-11-19] ingest | 通读一手论文、官方手册与源码，将 motion-control、depth-robotics-diffusion-dit-flow、depth-teleoperation 三条路线的 19 个缺分节点全部升至 3/3 满分健康度

## [2026-11-19] ingest | Meta-Rewarding LLM v2：双偏好自训练与元评委漂移

- 精读 arXiv:2407.19594v2，建立独立论文实体并连接 Self-Rewarding 与 RSI Stage 3。
- 区分 Actor/Judge/Meta-Judge 与前两轮联合 DPO、后两轮仅 Actor DPO；补充原文算法 Mermaid 流程图。
- 原文报告 AlpacaEval 2 LC 22.92%→39.44%，但元评委高分、位置偏差加剧；未核实到论文专属官方可运行源码，不编造时序图。
- 论文已发表于 EMNLP 2025；注意正式发表与用户指定 arXiv v2 内容版本的区别。

## [2026-11-18] ingest | Claude Code 验证与代码评审两篇官方博客交叉核对

- 复用已有博客原始归档与 Coding Agent 验证闭环页，不创建重复来源或实体。
- 补齐 2026-10-15 评审文章的全文通读与版本核对字段，新增验证/评审证据与风险门禁对比页，并从已有概念和方法页双向关联。
- 两篇均为软件工程实践博客，无独立公开实现；机器人安全门禁是工程迁移建议，不当成原文事实。

## [2026-11-18] ingest | sources/papers/diplo-self-distilled-diffusion-planning_arxiv_2610_24847.md — 收录 DiPLO 自蒸馏扩散全身搬运规划

- 核对论文 arXiv:2610.24847v1 全文及项目页，建立唯一独立论文详情、Mermaid 数据/控制流程与 Loco-Manipulation Stage 4 导航。
- 区分仿真存活条件成功率 98.8%、G1 真机 10/10+5/5 和外部 mocap；网站源码不是训练推理代码，数据可得性待核实。

## [2026-11-18] ingest | HiGR v5（CIKM 2026）与 TGR 推荐技术栈

- 意图：将两篇独立腾讯推荐技术论文分别入库，保留 HiGR 与上层 TGR 架构之间的清晰身份与交叉引用。
- 一手核对：HiGR arXiv v5、TGR 技术报告、CIKM 2026 官方会议日程。
- 开源结论：两篇论文未列可核验的官方训练/推理源码；TRS 产品入口可检索，但官网完整页面此次访问超时，记录为未通读。
- 定位：跨域可借鉴 Transformer/Token/异步 Reason 工程分层，不将线上推荐指标误认为机器人控制结果；无匹配机器人纵深路线，不强行挂载。

## [2026-11-18] lint | entity-outgoing-batch-04 | 再修复 100 个实体关联出边

- 在 #3873、#3875 合并后的最新 main 上另选 100 个节点，与前三批共 300 个节点无重叠，覆盖 10 个主题、45 个零出边及 55 个单出边缺项。
- 新增 145 条带关系说明的 methods/tasks 出边（51 个不同目标），每页恰有 2 个不同且有效目标；移除对应 100 条冻结出边豁免。
- 全部 100 页的健康度、阅读与来源状态保持原值；全库实际历史出边缺项 3,079 → 2,979。
- 四批累计修复 400 个不同节点、新增 597 条出边、移除 400 条出边豁免；[本批逐页清单与复验方法](../docs/checklists/lint-outgoing-batch-04-100.md)。
- 验证：`make ci-preflight` 通过（lint 0 阻塞、搜索 40/40、导出 14/14）；45 项定向测试、100 页真实规则及基线负对照、3 类站点样本与 5 个目标跳转通过。

## [2026-11-18] ingest | Zero to SGLang 推理课程入库

- **意图：** 按课程官方中文 README 和 Part II 代码走读新增 Datawhale × RadixArk 的双语推理基础设施课程独立节点，关联现有 SGLang、Mini-SGLang 与模型架构纵深 Stage 5。
- **开源结论：** 课程 GitHub 提供开放的 Markdown 教材和代码走读；其参考可执行引擎分别在独立的 sgl-project/mini-sglang 和 sgl-project/sglang 仓库，并非 zero-to-sglang 仓库内的运行工程。
- **发布边界：** 官方 README 标示课程正文已完成、视频仍在发布；GitHub API 已核实 2026-11-12 发布中文 363 页、英文 426 页 PDF Release，PDF 为静态快照。
- **关键页：** wiki/entities/zero-to-sglang.md；sources/courses/zero-to-sglang.md；sources/repos/zero-to-sglang.md；sources/sites/zero-to-sglang.md。

## [2026-11-18] ingest | sources/papers/vino_arxiv_2611_07176.md — VINO 官方资料增量复核及跨域迁移评测

- 对照作者论文 HTML v1 的 §3–5 与 Appendix A.2/A.5，补录 3DMatch/3DLoMatch 冻结特征配准、NYUv2 单视角 RGB-D 与训练资源口径；明确配准后端与机器人部署边界。
- 核实 VINO 作者项目页、官方 GitHub：2026-11-18 仍为 README 占位，代码与权重待发布；复用唯一的论文节点，不重复创建。
- 将现有 VINO 节点接入模型架构纵深 Stage 2，与 Volt 和二维预训练骨干作区分。

## [2026-11-18] lint | entity-outgoing-batch-03 | 追加修复 100 个实体关联出边

- 在 PR #3875 同一分支同步 main 后，另选与前两批均无重叠的 100 个节点，覆盖 10 个技术主题及 54 个零出边、46 个单出边缺项。
- 新增 154 条带关系说明的 methods/tasks 出边（47 个不同目标），本批所有节点恰有 2 个不同且有效目标；移除对应 100 条冻结出边豁免。
- 本批及 PR 全部 200 页健康度、阅读与来源状态保持原值；本批使实际历史出边缺项 3,179 → 3,079。
- PR #3875 合计 200 个不同节点、285 条新增出边；三批累计 300 个不同节点、452 条新增出边、300 条出边豁免移除。
- [本批逐页清单与复验方法](../docs/checklists/lint-outgoing-batch-03-100.md)。
- 验证：`make ci-preflight` 通过（lint 0 阻塞、搜索 40/40、导出 14/14）；45 项定向测试、200 页真实规则与基线负对照、3 类站点样本及 5 个目标跳转通过。

## [2026-11-18] lint | entity-outgoing-batch-02 | 再修复 100 个实体关联出边

- 在首批 #3873 合并后的 main 上另选 100 个不同节点，覆盖 10 个技术主题与 0/1 出边两种缺项。
- 新增 131 条带关系说明的 methods/tasks 出边，所有样本恰有 2 个不同且有效目标，移除对应 100 条冻结出边豁免。
- 本批健康度、阅读和来源状态保持原值；全库实际历史出边缺项 3,279 → 3,179。
- 两批累计修复 200 个不同节点、增加 298 条出边；[本批清单与复验方法](../docs/checklists/lint-outgoing-batch-02-100.md)。

## [2026-11-18] lint | entity-outgoing-pilot | 100 个代表性节点关联出边试点

- 从全库 3,379 个实际历史缺项中按 10 个主题各选 10 页，覆盖 0/1 条出边与论文、工具、机器人、数据集和硬件接口等角色。
- 为 100 页补充 167 条有关系说明的 methods/tasks 出边；每页现有 2 个不同且有效的目标，同步移除这 100 条历史出边豁免。
- 全库实际缺项剩 3,279 个；样本健康度与原文通读状态保持原值，本批不承担存量资料补读。
- [完整样本、统计与复验方法](../docs/checklists/lint-outgoing-pilot-100.md)。

## [2026-11-17] ingest | Deepu Talla 访谈同源材料去重合并

- 同一 YouTube 视频 `rarKwkLN-Bg` 已在 PR #3867 收录；PR #3870 只补充更细分段的访谈观点、Microduck 案例、System 0–3 分层和五项工程基本功。
- 保留唯一视频资料：`sources/videos/nvidia-robotics-chatgpt-moment-deepu-talla.md`；保留唯一知识实体：`wiki/entities/nvidia-robotics-chatgpt-moment-deepu-talla-2026.md`。
- NVIDIA Cosmos 补充到唯一实体的入链；不再新增 `titv-nvidia-deepu-talla-physical-ai-2026.md` 同源资料和实体，避免重复。
- 倍数、可靠性和时间预测均与独立实验结果分开标注。

## [2026-11-17] ingest | NVIDIA 公司路线更新至 2026-11-17：补入 GR00T 2、cuRoboV2-Fast、Lab 3.0 与 DexBench，复核历史工具节点及原文边界；其余未通读论文保留真实健康度。

## [2026-11-17] ingest | sources/papers/mosu2_arxiv_2611_11148.md — 归档 MOSU2 多模态长程户外导航；新增独立论文实体、Mermaid 流程与导航纵深入链

- 一手依据：arXiv:2611.11148v1 全文与官方项目页；实测数字只采用 v1，不混用网页其他稿次。
- 系统：GPS 路由 + MTG/CVAE + SAM3 可通行性 + 可检索的几何/速度地图 + 按需两阶段 VLM 选轨迹。
- 工程边界：官方 GitHub 现为静态站点，不含可运行导航代码；高层云端 VLM 延迟为主要部署风险。

## [2026-11-17] ingest | VTAM v2 与 DexTacWAM 视触觉 WAM 更新

- 意图：依据两篇 arXiv 论文与作者官方实现重新核对触觉世界建模、部署推理与开源边界，更新已有节点而不重复建页。
- 论文：VTAM arXiv:2603.23481v2（2026-11-05）更新了标题、UniVTAC 八任务、Hanoi 跨 Xense 传感器与延迟消融；DexTacWAM arXiv:2609.24976v1 保留已有完整原文和源码归档。
- 开放核查：VTAM 训练/推理代码与 xArm+GelSight 数据已发布，UniVTAC 仿真配置及任务 checkpoint 仍未开放；DexTacWAM 三阶段实现与 Stage 1 权重/数据发布，任务 Stage 2/3 checkpoint 不提供。
- 知识结构：升级 VTAM 唯一论文实体，补项目流程与真实源码运行时序；DexTacWAM 与 VTAM 双向对照；接入 WAM / 接触操作 Stage 阅读链。
- 风险边界：区分 VTAM 三任务成功率（90%）与 DexTacWAM 六任务综合评分（70.6），不跨任务排名；两仓均存在非商业许可组件。

## [2026-11-17] ingest | Karpo Decision 全尺寸结构化决策模型、源码路径与许可核对
- 归档 MachinePulse 的 0.8B–31B 六款公开模型及 `Decider` / System One 可运行推理入口，建立 [Karpo Decision](../wiki/entities/karpo-decision.md) 实体并交叉关联 AI Agent 评测。
- 核心机制：共享状态下对 `choice` / `noul` / `score` 候选一次性概率读出；Qwen3.5 和 Gemma 4 的编码/注意力路径需区分。
- 开放边界：推理仓 Apache-2.0，模型卡报告权重许可在 2026-11-12 后变更；性能是 Decision Index 口径，不推断真机控制结果。

## [2026-11-17] ingest | sources/sites/robbyant-embodied-ai-challenge-2026.md — 归档蚂蚁灵波具身大模型挑战赛官方赛题并关联 VLA / RoboTwin 测评链

- 依据阿里云天池主办方赛事介绍与赛题资料，新增独立竞赛知识实体和赛事流程 Mermaid；关联 LingBot-VLA 2.0、RoboTwin 2.0 及具身模型测评纵深 Stage 3。
- 官方协议的关键区别：Aloha-AgileX 的 50 个任务每任务仅允许 50 条 clean 数据用于后训练，clean 和 randomized 两种 setting 下每任务分别评测 100 次；与 LingBot-VLA 2.0 README 通用后训练示例严格区分。
- 开源结论：模型代码、6B 权重及 RoboTwin 2.0 数据/仿真均公开；赛事本身未确认独立开源的统一评测程序和决赛任务包，不虚构源码运行时序图或官方最终获奖名单。

## [2026-11-17] ingest | sources/repos/weknora.md — 归档腾讯 WeKnora 开源知识管理平台

- 核对官方产品介绍、总体架构、RAG Pipeline、服务启动与解析入口。
- 建立 WeKnora 唯一项目实体，补充 RAG/Agent/Wiki 流程图、Go/Redis/docreader 实际文档入库时序图及相关知识互链。
- 源码已开源；未运行本地部署或效果测试，不把通用知识平台作为机器人控制算法。
- 对照现有 30 条纵深路线，本项目属于通用研发知识基础设施，暂无合适的目标导向 Stage，不强行挂载。

## [2026-11-17] ingest | mjviser 原位更新官方版本、源码时序与交互边界

- 已有 `wiki/entities/mjviser.md` 与 `sources/repos/mjviser.md`，避免重复实体。
- 核对官方 README、0.0.17 依赖、CLI / Viewer / 场景与交互源码；新增主干 Mermaid 和运行时序图，修正刚体拖拽现状。
- 仿真/训练分层：mjviser 是 Apache-2.0 MuJoCo 网页查看器，mjlab 承担 RL 工作流；本次未实机/本地启动验证。

## [2026-11-17] ingest | sources/repos/copilotkit-openbot.md — 收录 CopilotKit OpenBot AI Agent 工作空间

- **入库目标：** 归档 OpenBot 官方 README、架构、工作流、部署与许可，整理为独立项目节点并增加跨页关联。
- **名称去重：** CopilotKit/OpenBot 是 Agent 工作空间，不是 Intel Labs 的 ob-f/OpenBot 智能手机轮式机器人，也不与 CopilotKit/OpenMuse 合并。
- **开源边界：** 应用模板 MIT；CopilotKit Intelligence 独立许可，服务端计算组件依赖已发布的运行镜像。
- **技术边界：** AG-UI 编排、MCP 工具、Computer 与审批审计适用于上层自动化，不替代 ROS 2 或机器人实时运动控制。

## [2026-11-17] ingest | 七项机器人研究与产品动态
- 论文：沿用已有 PEAR/RURL 深度节点，新增 Agentic-Teacher、WATO、TouchTwin、Racing the Clock 四篇独立论文实体与来源。
- 产品：XHAND 1 Pro-U 独立实体与新闻稿。
- CloudRobo-WM1.2：官方发布资料 source-only，技术全文、可执行源码和榜单尚待核实，不虚报通读。
- 纵深：WAM、VLA、具身数据、导航、接触操作路线挂载。
- 未在本执行环境开展真机、仿真复现；健康度以 Wiki Lint 的 report_health.py 为准。

## [2026-11-17] lint | 复核来源时效性与缺页概念：按提交快照分流 169 条来源提示，实质同步八页并保留 161 条待核对；补机器人本体概念及回链，仅排除 complete 非概念标签，保留真实缺页回归检查。

- 全量复检同时修复 ARP 的否定式 SOTA 误报；真实断言保留回归覆盖，不改论文结论或日期。

## [2026-11-17] lint | 继续修复全量 Wiki Lint：补齐 6 处评测/感知知识链回链、5 处来源元数据，并为 RLCR 增加 CTDE 对比实践入口；保留历史 stub 的原文未核读与内容缺项，不以模板或状态变更代替核读。

## [2026-11-16] lint | PCB 设计路线全部 41 节点达到 3/3；以 NIST、ADI、TI、Autodesk、RLS、igus 与 NVIDIA 官方原文补齐剩余证据并修正工程口径

## [2026-11-16] lint | PCB 设计路线：补全阅读骨架、复核官方 README 与版本边界；保留未获原文节点的缺项，不改健康度规则

## [2026-11-17] structural | 抽取 scripts/utils/markdown 公共工具、合并交叉链接测试并校准全量覆盖率、收紧 canonical-facts 与建立历史 Lint 基线

## [2026-11-17] structural | 清理 exports 遗留产物、归档历史文档、将 catalog.md 移出 Git 并启用 log.md 季度自动归档

## [2026-11-16] ingest | sources/blogs/wechat-robotics-29-papers-2026-11-16.md | 29 篇具身论文导览线索与两篇重点原文

- 意图：归档用户提供的 8 页论文动态，不用转载摘要代替 29 篇论文核读。
- 完成：通读 ActionCodec2、ManiLadder 一手论文并分别生成独立实体/流程图；ActionCodec2 额外核读官方可运行评测入口和时序图；新增对应 VLA、具身评测路线链接。
- 去重：JustRUA 和 STVLA 已有独立实体节点，不复制。
- 边界：其余线索仅供后续逐篇核实；ManiLadder 项目站点读取失败，源码/数据是否开放待查；本次不声称完成 29 篇全文核读和实验复现。

## [2026-11-16] ingest | OVBench 与 S-EMBER：流式视频理解与第一视角情景记忆

- **意图：** 独立归档两篇原文，建立在线视频问答及第一视角有证据记忆检索两条知识节点，并挂载具身模型评测 Stage 1。
- **开源结论：** OVBench 官方已有训练/评测脚本与 ViT 特征 PMB（KV-cache 版本尚待）；S-EMBER 已有 MCQ/grounding 评测脚本和 HF 数据。
- **判断边界：** 在线时空问答与时间证据检索相关却不同；都不能代替机器人动作成功率。
- **待办：** 论文所有附录完整核读、模型评测复现、健康度与 CI 实测。PR 保持草稿。

## [2026-11-16] ingest | InternW0-Δ 官方权重上线与源码运行时序核对

- 原位完善 `wiki/entities/paper-internw0-delta.md`，避免按同篇 arXiv 论文重建重复实体。
- 复核 Base/LIBERO/RoboTwin/RoboDojo 四个公开 HF checkpoint，修正旧的 forthcoming 表述，明确 MIT 代码、Apache-2.0 模型与第三方数据许可边界。
- 阅读训练与 RTC ROS2 部署源码、补 Mermaid 源码时序图，挂载 WAM 纵深路线 Stage 3；未实际运行训练或真机。

## [2026-11-16] ingest | MACaQ | 逐层 MXFP4 量化的精度、时间与推理代价

- 意图：依据 arXiv:2611.10649v2 完整方法与实验收录 MACaQ，并核实多后端官方实现。
- 开源结论：论文、vLLM/llama.cpp/Diffusers/PyTorch 代码与部分 HF 模型产物可访问；未实际复现。
- 知识定位：新增 [MACaQ 独立论文详情](../wiki/entities/paper-macaq.md)，挂载模型架构纵深路线 Stage 5；与机器人 VLAQuantBench 闭环量化评测对照，避免把语言模型 PPL 误写成真机成功率。
- 一手资料：https://arxiv.org/abs/2611.10649v2；https://github.com/huawei-csl/MACaQ；https://huawei-csl.com/blog/macaq/；https://huggingface.co/collections/huawei-csl/macaq

## [2026-11-16] ingest | sources/papers/opennwm_arxiv_2611_01844.md — 核对 OpenNWM arXiv v1 公式与实验、源码和 Go2 部署边界

- 更新已存在的论文实体 wiki/entities/paper-opennwm.md（不重复建页）：UNLA 物理监督、CDiT、真实动作 CEM、v1 Table 1–5 与 NavAnywhere Table 6。
- 更新来源归档（paper/repo/site），核查根 run.py、LAM/NWM 训练评测入口、Hugging Face 模型与数据。
- 明确 Office-Go2 ATE 2.89 / RPE 0.65 是离线评测；Go2 EDU + Jetson 仅有部署计划，尚无验证的闭环节点。
- 将节点挂接至导航纵深路线 Stage 5。

## [2026-11-16] ingest | sources/blogs/raschka_understanding_positional_embeddings_2026_11_15.md — 通读 Raschka 教程，归纳现代 LLM 位置编码

- 原文为 2026-11-15 发布的技术博客；全文 §1–§7 已核对，非独立论文或新项目。
- 新建位置编码概念页（GPT-2 absolute、sinusoidal、RoPE、Partial RoPE、NoPE、相对偏置），并为 Transformer 与模型架构纵深 Stage 1 建立交叉引用。
- 源码核对了原文所引用的 rasbt/LLMs-from-scratch Qwen3 notebook，绘制基于真实调用关系的运行时序图；未执行模型。
- 对长上下文泛化与行业趋势的结论保留文章采样边界，区分数学性质与模型表现。

## [2026-11-16] ingest | sources/papers/cortex_arxiv_2610_20399.md — Cortex：上下文到 FFN 参数记忆的巩固

- 依据 arXiv:2610.20399v1 整理 prospective rehearsal、FFN 参数扩展及无上下文蒸馏，独立建立中文/英文论文详情。
- 明确 CR/RR 与 50 次连续事实编辑口径，区分 LLM 文本记忆巩固、外部 agent 记忆及机器人连续学习。
- 官方 zjunlp/Cortex 仓库截至核验日只有 LICENSE，暂无可阅读的可运行源码；不编造源码时序图。
- 将差异对照链接到 Agent 记忆概念页与 RSI 纵深路线；未触碰部署派生文件。

## [2026-11-16] ingest | sources/papers/vbot_exo2ego_arxiv_2611_16417.md — 归档 VBot Exo2Ego Policy 并挂载具身数据纵深路线

- 依据 arXiv:2611.16417v1 全文核对双机 EGO/EXO 采集、MiniMax-H3 视频生成、训练期相机射线与语义/手部监督。
- 归纳完整系统与 EgoX 对照，明确训练配方差异、部分覆盖率下降、未提供真机策略成功率。
- 当前论文未列官方可运行源码入口；暂不绘制未经核实的运行时序图。

## [2026-11-16] lint | 全路线复核：基于 7801 个 wiki 文件及上次审查后的新增 26/修改 483 个节点，修正先修与图文分支、基础控制结论及模块边界，补 VLA 复现入口；逐页记录见 docs/quality/roadmap-audit-2026-11-16.md。

## [2026-11-16] ingest | 近期机器人学习论文六项补录

- 意图：补齐 SALA、EgoX、Reins、ACE-CaP-0、STVLA、JustRUA 的论文实体和方法/评测/局限，建立主题互链并接入 VLA 与跨本体纵深路线。
- 查重：CoMind / Be My Eye（arXiv:2611.12295）已有实体和来源档案，本次避免重复入库。
- 代码：EgoX 可运行仿真训练/评测但缺数据及权重；JustRUA 开源评测适配器但有外部依赖；其余论文尚无完整公开可运行入口。
- 关键页：wiki/entities/paper-sala-latent-actions.md、wiki/entities/paper-egox-mxt-plus.md、wiki/entities/paper-justrua-robot-use-agents.md。

## [2026-11-16] ingest | sources/repos/googlechrome-modern-web-guidance.md — 收录跨浏览器现代 Web Agent Skill

- 意图：为知识库前端工程和编码代理工作流补充一手 Web 平台实践指南；不将其误归类为机器人算法框架。
- 开放结论：技能分发仓 GoogleChrome/modern-web-guidance、实际源码仓 modern-web-guidance-src 均公开；CLI 支持 search / retrieve / legacy-scan，扫描覆盖有限。
- 关键页：[Modern Web Guidance](../wiki/entities/modern-web-guidance.md)、[项目页核查](../sources/sites/modern-web-guidance.md)。
- 纵深路线：已核对 roadmap/README.md 的三十条路线，无对应的机器人纵深 Stage，不强行挂载。

## [2026-11-16] ingest | PACE 人机交互人格适配原论文与项目资料

- 来源：arXiv:2607.15579v5（Humanoids 2026）；麦考瑞大学、英伟达新加坡。
- 知识：互动问答 → PersonaSpec → 动态 prompt 编译 → Ameca 语音/面部表情同步；对比静态人格并保留实验统计非显著结果。
- 资源核验：lipzh5/PACE GitHub 有公开项目资料，README 所列 Python 启动脚本不在仓库，暂不具备公开源码级复现入口。
- 关键页面：wiki/entities/paper-pace-persona-adaptation.md；wiki/methods/humanoid-voice-interaction.md。

## [2026-11-15] ingest | AesFormer（ICML 2026）：七维美学规划与结构化照片编辑

- 意图：核对 arXiv:2605.22126 的 APR 任务、VCMP/AesRecon、SFT+GRPO-A、动作条件编辑器及评测，并归档到独立论文实体。
- 开源：AesFormer 训练/推理/评测代码公开，权重由官方仓库链接；AesRecon 图片需签协议邮件申请，基础模型与依赖须自行配置。
- 知识节点：wiki/entities/paper-aesformer.md；交叉引用：wiki/methods/grpo.md。
- 校验范围：arXiv v1 全文；官方 README；Stage 1 规划与 Stage 2 编辑脚本；未在本机运行模型训练/推理。

## [2026-11-15] ingest | 补齐本次 lint PR 涉及节点的原文通读、结构与工程实践；新增 StarVLA-α 独立论文实体，复核硬件官方运行入口及论文评测边界，使 41 个 wiki 节点健康度全部达到 3/3，并挂载 4 条健康度 3/3 的既有纵深路线。

## [2026-11-15] lint | 全量健康检查与预警修复

- 基线：`main` 的 `3f90b97e0f9b57ad197287d9cb0167367689a4e6`，包含本日首页路线预览与星标统计更新。
- 基线报告：17 处来源时效问题、29 条信息型预警。缺页候选在报告中只展示前 15 项，本次展开并逐项核对全部 23 项。
- 来源复核：为 H-JEPA/HWM、LEGO/LEGS 与感知链、LeWM/LpWM/INTACT、LG-DKGP/MPC、ODEWorld/V-JEPA 2、OVO、Faster-WAM、RoboHarness、SPU 和 StarVLA 等关联补齐版本、协议与接口边界。
- 历史入口：复核超过 180 天的 5 页，归档 myCobot、Fourier、Kinova、Poppy 的官方说明；区分文档与 SDK 源码、本体与 ROS 配置、软硬件许可及 CAD LFS 获取方式。
- 结构与措辞：将 NavWAM 已有对照表升为正式对比章节，补充 7 处主题枢纽回链；将 4 处“最新”表述绑定到发布配置或明确版本。
- 检查器：登记已有实体/缩写及命令字段的语义归属；科学湿实验预测基准留在 AI Agent 评测链，带机器人标签的跨域基准继续要求具身枢纽；增加正反回归用例。
- 验证：完整 Python 测试 596 项与 843 项子测试通过，覆盖率 63.16%；同步上游后，前端 138 项和受影响的 13 项 Python 测试通过。完整门禁及逐页健康度见 PR 验证记录。

## [2026-11-14] ingest | roadmap/depth-vla.md — 补齐 VLA 纵深路线全部 80 个 Stage wiki 节点原文证据与满分健康度

## [2026-11-14] ingest | sources/blogs/wechat_guyueju_perceptive_nmpc_convex_decomposition_2026-11-14.md — 感知型 NMPC 高程图凸分解与 Go2 源码核对

- **意图：** 消化用户提供的古月居技术解读 PDF，建立可溯源的感知型 NMPC / 凸踏面几何约束工程入口。
- **开源核验：** Grandia 等原始方法见 IEEE T-RO 2023（ANYmal）；Go2 适配补丁和 ROS 2/MuJoCo 工具见 Khaledsweid1/ocs2-perceptive-mpc-go2（公开）。
- **重要边界：** Go2 工程的落足区域约束默认关闭，指南说明尚不能完整爬完楼梯；模拟射线高程图非真机感知，附件参数来自文章与仓库文档，未独立复测。
- **沉淀：** [Go2 感知型 NMPC 实体](../wiki/entities/ocs2-perceptive-mpc-go2.md)，并接入 [感知越障纵深路线](../roadmap/depth-perceptive-locomotion.md)。

## [2026-11-14] ingest | 完成 PR #3732（Issue #3487）涉及全部 63 个知识节点的原文与官方源码通读、Mermaid 项目流程图与源码运行时序图补齐，修正 SRU 404 仓库链接为 leggedrobotics/sru-pytorch-spatial-learning，63 页节点健康度全部升至 3/3

## [2026-11-14] structural | wiki — 完成 #3487 全量 277 页候选语义核验：回填 55 页、排除 217 页、待定 5 页；保留首批 8 页并恢复原 updated，核验记录见 docs/quality/issue-3487-code-backfill.md

## [2026-11-13] lint | wiki/entities — 回填第一批 8 个实体页官方 GitHub 仓库 code 字段 (#3487)

## [2026-11-14] ingest | sources/papers/science_prediction_universe_arxiv_2611_15049.md — 收录 UniPat AI Science Prediction Universe；归档论文、官方站点与仓库，新增独立论文详情节点并互链 AI Agent 评测。

## [2026-11-14] ingest | sources/blogs/ultralytics_yolo26_ocr_python_2026_11_12.md — 入库 YOLO26+PP-OCRv6 OCR 与 HierText 数据集

- 以 Ultralytics 英文原文、官方 OCR Guide 和 `ultralytics/solutions/ocr.py` 为依据，新增逐词识别、旋转矫正、阅读顺序、PDF 工程入口及源码时序图。
- 整理 HierText 的分层标注与评测协议，并单独记录 Signature 签名定位数据集；将作者基准明确标识为非独立复测。
- 用户的 bit.ly 短链无法直接解析，原样保留并给出独立核实的官方对应资料，不冒认重定向结果。
- 官方框架代码已公开，PP-OCRv6 模型由 assets 下载；在线 Demo 上传页面，应注意隐私与许可证。

## [2026-11-14] ingest | 2026 BEHAVIOR Challenge 赛制、评测协议与源码核对

- **意图：** 按 CoRL 2026 官方一手资料补全已有 2026 BEHAVIOR Challenge 来源归档，增加独立赛事节点，不重复建设 BEHAVIOR-1K 基准或 HiPhys-RSI 冠军论文。
- **归档：** sources/sites/behavior-challenge.md 与 sources/repos/behavior-1k-challenge.md。
- **wiki：** wiki/entities/behavior-challenge-2026.md；评测选型 hub 添加内部入口。
- **开源结论：** 赛事环境与基线开放、示范数据公开；冠军方案并不包含在赛事代码库。官网要求 v3.9.3，但本次源码接口只成功读到 main，版本对齐与端到端复现待办。

## [2026-11-14] ingest | AHEADance 官方项目页复核与复现边界

- 意图：用户再次提出 AHEADance 入库；按 arXiv:2611.13370 在库内查重，复用现有唯一论文实体，不重复创建节点。
- 来源：arXiv v1 完整论文和 UCL Humanoid Robotics Lab 官方项目主页（https://ihcr.github.io/AHEADance/）。
- 结论：ListenAhead 与 Commit Forcing 的既有论文分析可保留；补录官方网页真机视频、麦克风演示、MuJoCo 回放和云端 Live 的开放范围。
- 开源：项目页仍为 “Code soon”，未发布可复现的 AHEADance 研究训练/推理源码或评测入口，源码运行时序图不适用。
- 更新：`sources/sites/aheadance_project.md`、`sources/papers/aheadance_arxiv_2611_13370.md` 与 `wiki/entities/paper-aheadance.md`；流程图补全机器人测量状态仅反馈 SONIC 跟踪层。

## [2026-11-14] ingest | LG-DKGP 连续性感知世界模型规划：原文、代码、时序与指标口径

- 新增论文原文归档 sources/papers/lg_dkgp_arxiv_2611_16645.md、官方开源仓库归档 sources/repos/lg-dkgp.md，以及独立论文实体 wiki/entities/paper-lg-dkgp.md。
- 核对 arXiv:2611.16645v1 全文、附录及官方 CLI/训练/规划/评测源码：门控历史注意力 → 神经均值 + GP 残差 → 专家动作增量探索尺度 → 冻结 LeWM + CEM。
- 主文 Macro 成功率 87.07%；明确区分 PushT/Cube 原生成功与 LIBERO/RoboTwin 局部目标口径，附上流程图和真实代码运行时序图。
- 开源状态：源码与评测配方已发布；模型权重、大型训练数据、原生仿真 fixtures 分别获取。当前环境未实际训练或复现模拟器成绩。

## [2026-11-14] ingest | sources/sites/steel-skild-ai.md — 复核 Steel 的完整异构基准与复现实验边界

- 2026-11-09 Skild AI × NVIDIA 官方发布的 Steel 已于先前 ingest 建立唯一实体；本次复用原页，不重复建节点。
- 核对并补录 5/10/15/20 种混合任务吞吐表、20 类任务 matched-batch 12.0×、约 62% 显存节约。
- 澄清 `reuse_kinematics=True` 仅用于单任务对照，异构批次因 joint velocity limits 未启用；补充 PhysX 6.1 与 6.0 的版本敏感性、5 ms 物理步和单卡评测条件。
- 更新 Newton 求解器目录和 Steel 双向知识链接；性能数字均源于作者发布，未独立运行基准。

## [2026-11-14] ingest | ATLAS × SuperMimic：真机在线模型学习与 BPTT，核对网站代码开放边界

- 在已合并的 ATLAS 项目实体上补充与 SuperMimic 的方法关系：同为通过学习的可微动力学反传优化，但 ATLAS 从真实尝试学习末端残差、冻结 ScaleBFM 全身跟踪基座，不复用 SuperMimic 代码的证据。
- 复核 ATLAS 网站源码仓库，其 tools 是网页概念动画与视频渲染辅助脚本，不是 ATLAS 的可复现模型训练、部署与真机控制源码。
- 已读官方技术博客与项目页；现有节点避免重复，保留 Mermaid 机制图并细化在线模型学习与 BPTT 数据流。

## [2026-11-14] lint | 全量健康检查与预警修复

- 基线：`main` 的 `57c0b29c3c29190e93b4337d2186d72a9e2b3d1e`，包含 RTC、轮式双臂 URDF 的合入更新，以及随后机器人更新的星标统计。
- 来源复核：区分训练期/推理期 RTC 源码分支；修正生成式世界模型页的 W0 资源发布状态；补充 UnifoLM 与 W0 的视频/动作接口对照，以及 EgoXperience 与 Xperience 2 的重建/场景数据边界。复核后更新四页日期并保留来源链接。
- 结构与回链：补齐 DexTacWAM、Flash ALOHA 的对比章节及综述预印本发布元数据；给 VINO、Volt 和智驾/具身对照页补充相应知识链枢纽回链。
- 检查器：ATLAS 候选混合多个已有同名实体，登记已覆盖的不同语义；回归测试同时确认真正缺页的机制仍会被报告。
- 搜索：CLF 定义页标题补齐通用缩写，恢复「CLF Lyapunov 衰减 稳定性」查询的前五命中，不修改搜索权重或回归门槛。
- 验证：完整 Python 测试 571 项及 843 项子测试通过，覆盖率 63.16%；前端 130 项测试通过。完整门禁与最终计数见 PR 验证记录。

## [2026-11-13] ingest | sources/sites/lightwheel_robofinals_rl_env.md — 核验光轮 RoboFinals RL-Env 官方公告，建立独立训练环境节点并与 RoboFinals 评测双向关联（官网产品全文待补核）

## [2026-11-13] ingest | 关联 #3490：通读并核对 WAM 纵深路线的主要原文与公开运行入口，补齐 51 个节点的原文证据、评测口径及运行图，62 个 Stage 节点全部达到 3/3；更新全局健康度待办清单。

## [2026-11-14] ingest | RTC / arXiv:2506.07339 | 对齐论文与官方仿真源码、补充流程与时序图

- 资料：arXiv v2（NeurIPS 2025）、PI 官方研究说明、Physical-Intelligence/real-time-chunking-kinetix README 及核心训练/评测代码。
- 去重：复用既有 `wiki/entities/paper-real-time-chunking.md`（论文 ID 2506.07339），不创建重复实体。
- 澄清：PI research URL 是项目介绍页；官方可运行源码范围为 Kinetix 仿真，不等于 π₀.₅ 真机 RTC 部署仓。
- 修改：论文页补 `project_id` 和中英全称、Mermaid 论文流程图，修订为代码可追溯的 Kinetix 运行时序图；补充论文、仿真仓来源核对记录。
- 验证边界：使用论文 v2 HTML、官方博客和仓库源码静态核对，未本地执行完整多 GPU 复现；PR 依赖 GitHub Actions 进行完整 lint。

## [2026-11-14] ingest | sources/blogs/zane-hub-wheeled-dual-arm-urdf-workflow-2026-11-14.md — 收录轮式双臂人形 URDF 工程工具链

- 来源：Zane Zhang / Zane Hub 2026-11-14 工程文章，用户上传 20 页 PDF，逐页核对。
- 新建：wiki/queries/wheeled-dual-arm-humanoid-urdf-workflow.md；从 wiki/concepts/urdf-robot-description.md 建立入链。
- 内容：七阶段工作流、Mermaid 流程图、工具链和验收表；标注惯性 rpy、单位换算、mimic 与格式转换的原文边界。

## [2026-11-13] ingest | 第 86 期组队学习 21 项来源核对

- 输入：用户提供课程表截图，按图片顺序逐项匹配。21 条课程对应 17 个候选项目 / 书籍身份。
- 查重：Agentic RL Lab 与 Easy-Vibe 已有 sources/wiki 节点，未复制；llm-algo-leetcode 四方向及 Hello-Agents 入门/进阶分别合并项目身份。
- 核验：建立总来源表与 13 个新资料归档（含沐曦官方活动课表、黄佳《企业本体论》配套代码、范冰 FDE 公开书）。
- 阻塞：Nailongbot 和图片所称「AI for Science 科学模型与科研智能体实战」尚无准确对应的一手课程仓库；不借用无关仓库充数。
- 阅读：已通读沐曦官方活动介绍；其他教程仅读 README / 目录，未完整精读各章节和源码，归档标注通读未完成。
- 健康度：本轮未新增或修改 wiki 实体页，不影响现有节点分数；因未完成全面深读，不标记任何新节点为 3/3。
- 复核后续：逐章通读、源码入口确认、Mermaid 主流程及运行时序、去重后的 wiki 节点建档、ci-preflight/health 报告。本 PR 应保持草稿，直到满足门禁。

## [2026-11-13] ingest | Whole-Body Dexterity 全文深读与原有节点升级

- 复用 2026-10 已合入的论文身份（arXiv:2610.22184），不重复建节点。
- 核对 arXiv v1 正文及附录 A–G，补录 251 万稳定抓取、27.4 万轨迹、8.73 亿帧、PPO 专家与扩散/逆动力学蒸馏链路。
- 补充 Unitree G1 真机 45/50、模拟 EMA 对比、RTX 5090 推理延迟与实验边界。
- 作者项目页截至 2026-11-13 未列可运行源码/数据下载入口，源码运行时序图不适用。
- 更新 `wiki/entities/paper-whole-body-dexterity.md` 的原文通读、图谱主流程和健康度字段。

## [2026-11-13] ingest | TRABot 原文 v2 复核并修正规划参数

- 论文：Talk, Render, Act: Integrating Social Gesture and Digital Face with Synchronized Speech for Conversational Humanoid Robot（arXiv:2610.06153v2）。
- 查重：已有 wiki/entities/paper-trabot-talk-render-act.md 与对应来源，故原位升级，不重复创建论文节点。
- 阅读：完成 arXiv HTML v2 摘要、I–V 全文章节、式 1–14、算法、表 I–VI、参考文献；对照官方项目页。
- 核验：机构为阿联酋大学计算与人工智能学院；最小加加速度桥接速度 **1 rad/s**，纠正原记录误写的 **11 rad/s**。
- 内容：补英中论文标题、机构标签、全文通读状态与 original 映射、12 组对话中的具体样例、规划代价/原子执行机制与五条件排序口径；Mermaid 主流程图按论文重新核对。
- 开源：官方项目仍标注 Code (soon)，无 TRABot 代码入口；未编造源码运行时序。
- 变更：wiki/entities/paper-trabot-talk-render-act.md；sources/papers/trabot_arxiv_2610_06153.md；sources/sites/trabot-project.md；log.d/2026-11-13-194700-ingest-trabot-v2-source-review.md。不触碰 catalog.md、log.md 与生成文件。

## [2026-11-13] ingest | sources/blogs/atlas_humanoid_early_release.md — 收录 ATLAS System 2 / System 0 与在线残差学习架构

- 已通读项目官方 Early release 技术长文及主页的机制、实验、部署与局限。
- 创建 ATLAS 唯一项目实体、Mermaid 控制流图，链接到 Loco-Manipulation 技术地图。
- 截至 2026-11-13，项目页未列 ATLAS 可运行源码、权重或论文 PDF；不虚构源码时序或 arXiv 身份。

## [2026-11-13] ingest | Embodied First Exam 论文协议、九套件与失败阶段深化

- 复用已入库的 arXiv:2611.12177 唯一实体 `wiki/entities/embodied-first-exam.md`，不重复建立同论文第二个节点。
- 根据论文 v1（正文 §1–5、附录 A–K 的既有通读记录，以及本次 Figure 3、§2–3、Appendix I–J 原文复核），补充三种控制路径、三类模式、九个原创套件与 Mermaid 对应数据流。
- 澄清 456 核心 Standard 33.6%、391 配对任务 Standard 30% vs Privileged 77%、391 受控消融 28% → 45% / 53% / 68%，避免跨分母误读。
- 补充阶段失败、Realtime 配对、harness 差异、真机演示边界；按 2026-11-13 官方 README 更新代码仓扩增至 36 benchmarks / 1,211 tasks 与论文 35/1,156 区分。
- 保留原先逐文件核对的官方源码时序图；资料归档更新 `sources/papers/`、`sources/repos/` 与 `sources/sites/`。

## [2026-11-13] ingest | sources/papers/ropedia_xperience_2_arxiv_2611_17060.md — 收录 Ropedia Xperience 2 环境与行为数据基座

- 通读 arXiv v1 正文及重要附录，归档官方项目、数据集、配准源码，并建立统一论文实体节点。
- 区分 1,589 个保留扫描与 Hugging Face 首批 126 个场景的分批上传状态；区分采集清单与可下载内容。
- 通过源码确认仅配准工具已公开可执行，并补主干 Mermaid 与配准运行时序图。

## [2026-11-13] ingest | sources/papers/dextacwam_arxiv_2609_24976.md — DexTacWAM 视触觉世界—动作模型

- 核对论文 `1–6 与附录 A.1–A.11，单一 wiki 实体收录跨指触觉压缩、预测式接触世界模型、六任务实验及局限。
- 核实代码及权重开放边界：三阶段训练与离线推理代码、Stage 1 触觉编码器与数据公开；作者任务专属 Stage 2/3 checkpoint 未发布；部署脚本在 deploy 分支。
- 为节点添加方法 Mermaid 流程图和源码训练时序图，并从触觉感知概念页建立入链。

## [2026-11-13] ingest | TipSim 触觉仿真平台：官方技术文档、闭环示例与许可证核实

- 收录华威科 TIP 的 MuJoCo Loong/Universa 触觉仿真，补充双语实体介绍、Mermaid 接触/反馈流程、Python 示例运行时序。
- 核对核心触觉插件只提供预编译二进制，示例与场景 MIT；双指力阈值抓取不代表真机 Sim2Real 已验证。
- 关联 [触觉感知](../wiki/concepts/tactile-sensing.md)；保持本次 PR 仅源文件，不触碰自动生成的 catalog/log 和前端统计。

## [2026-11-13] ingest | Kimodo-Policy 官方资源与源码闭环核验

- 意图：复用现有 `wiki/entities/paper-kimodo-policy.md`，避免重复项目节点；补全论文全体作者署名。
- 一手来源：arXiv:2611.11554v1 全文（既有归档已通读）；本次增量核对官方 GitHub README、训练/评测核心入口与真机部署脚本。
- 开源结论：官方发布了预训练、HumanoidArena、SIMPLE、真机 G1 + Dex3 数据/检查点/部署流程；BiGym 2.0、HumanoidToolBench 仍为计划项。
- 写回：`wiki/entities/paper-kimodo-policy.md`、`sources/papers/kimodo_policy_primary.md`、`sources/repos/kimodo-policy-official.md`；区分模型生成、SONIC 跟踪、两套仿真环境与实测成绩；记录未独立复现。

## [2026-11-13] lint | 基于 main@7dd940a4 全量清理 Wiki 阻塞及信息预警，补齐论文阅读结构并复核来源更新

- 基线：`main@7dd940a4dd73021b9a80b10d36f6d71a36b8cca1`；全库 7,715 个 wiki 页面。
- 原始明细：64 条阻塞预警、197 条信息预警。旧摘要把 82 条缺结论合为一个桶，因此显示的信息预警总数为 116；本次按真实明细处理。
- 补齐 82 页结论（总判 + 三条操作要点）；90 页整理已有评测/对比标题，未把摘要页改为已通读。补 3 页来源元数据、2 页数据集维度和 2 页评测枢纽回链。
- 7 个超过 180 天的页面已核对官方 README，固定版本和未运行边界写在对应 wiki 页。
- `exec` 是执行符号，RTC 已由动作块方法和两个论文实体覆盖；书名号内的资料标题和明确否认用词不是时效性性能断言。识别修复附真阳性保留测试，未降低阈值或关闭规则。

### 64 个来源更新预警的复核记录

核对范围为库内来源归档的更新摘录、修订说明与对应 wiki 的既有定义/职责及交叉引用。以下日期表示此次维护复核，不表示重新通读了所有被引论文或运行了实现；既有 `original`、`status` 和原文阅读记录均保留。除表中明确纠正的内容外，保留页面定义，更新 `updated` 为复核日。

| 页面 | 触发来源 | 复核结论 / 保留边界 |
|---|---|---|
| [wiki/methods/action-chunking.md](../wiki/methods/action-chunking.md) | [behavior_2026_solution_arxiv_2611_14432.md](../sources/papers/behavior_2026_solution_arxiv_2611_14432.md) | 动作块与仿真 tick / 控制时钟分离；不把挑战赛 Q-score 当完整成功率 |
| [wiki/concepts/contact-rich-manipulation.md](../wiki/concepts/contact-rich-manipulation.md) | [chord_nvidia_video_to_data_2026.md](../sources/papers/chord_nvidia_video_to_data_2026.md) | 接触力旋量奖励、物理重定向及 Isaac Lab 的职责保持区分 |
| [wiki/tasks/manipulation.md](../wiki/tasks/manipulation.md) | [chord_nvidia_video_to_data_2026.md](../sources/papers/chord_nvidia_video_to_data_2026.md) | 接触力旋量奖励、物理重定向及 Isaac Lab 的职责保持区分 |
| [wiki/methods/spider-physics-informed-dexterous-retargeting.md](../wiki/methods/spider-physics-informed-dexterous-retargeting.md) | [chord_nvidia_video_to_data_2026.md](../sources/papers/chord_nvidia_video_to_data_2026.md) | 接触力旋量奖励、物理重定向及 Isaac Lab 的职责保持区分 |
| [wiki/queries/dexterous-manipulation-data-pipeline.md](../wiki/queries/dexterous-manipulation-data-pipeline.md) | [chord_nvidia_video_to_data_2026.md](../sources/papers/chord_nvidia_video_to_data_2026.md) | 接触力旋量奖励、物理重定向及 Isaac Lab 的职责保持区分 |
| [wiki/entities/isaac-lab.md](../wiki/entities/isaac-lab.md) | [chord_nvidia_video_to_data_2026.md](../sources/papers/chord_nvidia_video_to_data_2026.md) | 接触力旋量奖励、物理重定向及 Isaac Lab 的职责保持区分 |
| [wiki/entities/cosmos-3.md](../wiki/entities/cosmos-3.md) | [cosmos_interactive_world_simulation_tech_report_2026.md](../sources/papers/cosmos_interactive_world_simulation_tech_report_2026.md) | Cosmos 3 基座与交互世界仿真后训练报告分别引用 |
| [wiki/entities/sharpa-robotics.md](../wiki/entities/sharpa-robotics.md) | [dex-x_arxiv_2609_07747.md](../sources/papers/dex-x_arxiv_2609_07747.md) | 保留 Sharpa 硬件角色；Dex-X 的视觉触觉策略不等于公司全部技术栈 |
| [wiki/methods/egoscale.md](../wiki/methods/egoscale.md) | [ego2robot_arxiv_2608_02580.md](../sources/papers/ego2robot_arxiv_2608_02580.md) | Ego2Robot 合成、EgoScale 预训练、EgoVerse 数据生态与 RoboTwin 平台分别定位 |
| [wiki/entities/robotwin.md](../wiki/entities/robotwin.md) | [ego2robot_arxiv_2608_02580.md](../sources/papers/ego2robot_arxiv_2608_02580.md) | Ego2Robot 合成、EgoScale 预训练、EgoVerse 数据生态与 RoboTwin 平台分别定位 |
| [wiki/entities/paper-egoverse.md](../wiki/entities/paper-egoverse.md) | [ego2robot_arxiv_2608_02580.md](../sources/papers/ego2robot_arxiv_2608_02580.md) | Ego2Robot 合成、EgoScale 预训练、EgoVerse 数据生态与 RoboTwin 平台分别定位 |
| [wiki/concepts/motion-retargeting.md](../wiki/concepts/motion-retargeting.md) | [egoscale_arxiv_2602_16710.md](../sources/papers/egoscale_arxiv_2602_16710.md) | 人类腕/手标签仍需目标机器人重定向与对齐，不能把 HumanNet 规模当可执行动作规模 |
| [wiki/entities/humannet.md](../wiki/entities/humannet.md) | [egoscale_arxiv_2602_16710.md](../sources/papers/egoscale_arxiv_2602_16710.md) | 人类腕/手标签仍需目标机器人重定向与对齐，不能把 HumanNet 规模当可执行动作规模 |
| [wiki/entities/painode-332-eurekanvidia.md](../wiki/entities/painode-332-eurekanvidia.md) | [eureka-llm-reward-design_arxiv_2310_12931.md](../sources/papers/eureka-llm-reward-design_arxiv_2310_12931.md) | Eureka 迭代奖励代码；官方说明与配置默认值不同，保留实体页的复现边界 |
| [wiki/entities/paper-expo.md](../wiki/entities/paper-expo.md) | [expo_ft_arxiv_2605_25477.md](../sources/papers/expo_ft_arxiv_2605_25477.md) | EXPO 是方法前作；EXPO-FT 的 VLA 真机结论不回填为前作通用保证 |
| [wiki/entities/paper-dreamwam.md](../wiki/entities/paper-dreamwam.md) | [fact_arxiv_2608_10232.md](../sources/papers/fact_arxiv_2608_10232.md) | FACT 的因果动作后果预测与 DreamWAM 的多模态联合预测分别定位 |
| [wiki/overview/robot-world-models-action-consequence-technology-map.md](../wiki/overview/robot-world-models-action-consequence-technology-map.md) | [fact_arxiv_2608_10232.md](../sources/papers/fact_arxiv_2608_10232.md) | FACT 的因果动作后果预测与 DreamWAM 的多模态联合预测分别定位 |
| [wiki/overview/embodied-station-2026-10-14-41-papers-technology-map.md](../wiki/overview/embodied-station-2026-10-14-41-papers-technology-map.md) | [freebar_barrier_guidance_async_vla_arxiv_2610_14997.md](../sources/papers/freebar_barrier_guidance_async_vla_arxiv_2610_14997.md) | FreeBar 属推理期动作块边界约束，保留专题导航定位 |
| [wiki/concepts/tactile-sensing.md](../wiki/concepts/tactile-sensing.md) | [ftp-1_arxiv_2606_13102.md](../sources/papers/ftp-1_arxiv_2606_13102.md) | FTP-1 为跨触觉传感器策略；触觉测量不直接等于跨硬件控制接口 |
| [wiki/tasks/loco-manipulation.md](../wiki/tasks/loco-manipulation.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/methods/sonic-motion-tracking.md](../wiki/methods/sonic-motion-tracking.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/entities/paper-viral-humanoid-visual-sim2real.md](../wiki/entities/paper-viral-humanoid-visual-sim2real.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/entities/paper-hrl-stack-34-gr00t_n1.md](../wiki/entities/paper-hrl-stack-34-gr00t_n1.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/entities/grail-locomanipulation-dataset.md](../wiki/entities/grail-locomanipulation-dataset.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/overview/loco-manip-161-category-03-visuomotor.md](../wiki/overview/loco-manip-161-category-03-visuomotor.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/overview/motion-cerebellum-category-08-real-tasks.md](../wiki/overview/motion-cerebellum-category-08-real-tasks.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/overview/loco-manip-contact-category-03-generative-data.md](../wiki/overview/loco-manip-contact-category-03-generative-data.md) | [grail_arxiv_2606_05160.md](../sources/papers/grail_arxiv_2606_05160.md) | GRAIL 的数字合成、SONIC tracker、视觉策略与约 22k 公开数据集逐层区分 |
| [wiki/entities/article-videodb-jepa-world-models.md](../wiki/entities/article-videodb-jepa-world-models.md) | [hierarchical_planning_latent_world_models_arxiv_2604_03208.md](../sources/papers/hierarchical_planning_latent_world_models_arxiv_2604_03208.md) | HWM 是分层规划扩展，不把 JEPA 表征本身等同控制策略 |
| [wiki/entities/paper-vjepa2.md](../wiki/entities/paper-vjepa2.md) | [hierarchical_planning_latent_world_models_arxiv_2604_03208.md](../sources/papers/hierarchical_planning_latent_world_models_arxiv_2604_03208.md) | HWM 是分层规划扩展，不把 JEPA 表征本身等同控制策略 |
| [wiki/entities/behavior-1k.md](../wiki/entities/behavior-1k.md) | [hiphys-rsi-scaling-by-structure-2026.md](../sources/papers/hiphys-rsi-scaling-by-structure-2026.md) | BEHAVIOR 是评测环境；HiPhys-RSI 冠军方案不等于基准自带能力 |
| [wiki/overview/embodied-station-2026-10-18-26-papers-technology-map.md](../wiki/overview/embodied-station-2026-10-18-26-papers-technology-map.md) | [hire_hindsight_reward_editing_arxiv_2609_27068.md](../sources/papers/hire_hindsight_reward_editing_arxiv_2609_27068.md) | HiRE 是奖励编辑方法，专题页保留其与其他奖励路线的导航关系 |
| [wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md](../wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md) | [humanoid_pnb_meshmimic.md](../sources/papers/humanoid_pnb_meshmimic.md) | MeshMimic 对接运动地形重建，分类索引不承担论文独立实验结论 |
| [wiki/overview/hub-embodied-eval-benchmark.md](../wiki/overview/hub-embodied-eval-benchmark.md) | [imitator_game_arxiv_2608_22301.md](../sources/papers/imitator_game_arxiv_2608_22301.md) | Imitator Game 按场景失配分级；LeRobot 仍是实现基础设施 |
| [wiki/entities/lerobot.md](../wiki/entities/lerobot.md) | [imitator_game_arxiv_2608_22301.md](../sources/papers/imitator_game_arxiv_2608_22301.md) | Imitator Game 按场景失配分级；LeRobot 仍是实现基础设施 |
| [wiki/entities/molmo-er.md](../wiki/entities/molmo-er.md) | [molmoact2_arxiv_2605_02881.md](../sources/papers/molmoact2_arxiv_2605_02881.md) | Molmo2-ER 为推理骨干，MolmoAct2 另含连续动作专家 |
| [wiki/methods/crisp-real2sim.md](../wiki/methods/crisp-real2sim.md) | [prism_real2sim2real_arxiv_2609_38172.md](../sources/papers/prism_real2sim2real_arxiv_2609_38172.md) | PRISM 接触锚定 Real2Sim、CRISP 场景重建与 DAgger 数据聚合分别定位 |
| [wiki/methods/dagger.md](../wiki/methods/dagger.md) | [prism_real2sim2real_arxiv_2609_38172.md](../sources/papers/prism_real2sim2real_arxiv_2609_38172.md) | PRISM 接触锚定 Real2Sim、CRISP 场景重建与 DAgger 数据聚合分别定位 |
| [wiki/entities/videomimic.md](../wiki/entities/videomimic.md) | [prism_real2sim2real_arxiv_2609_38172.md](../sources/papers/prism_real2sim2real_arxiv_2609_38172.md) | PRISM 接触锚定 Real2Sim、CRISP 场景重建与 DAgger 数据聚合分别定位 |
| [wiki/methods/grpo.md](../wiki/methods/grpo.md) | [r3_robotic_reasoner_arxiv_2608_26053.md](../sources/papers/r3_robotic_reasoner_arxiv_2608_26053.md) | R³ 的单步量表 RL 接口与 GRPO 组内相对优化机制保持区分 |
| [wiki/concepts/motion-control-policy-evaluation-metrics.md](../wiki/concepts/motion-control-policy-evaluation-metrics.md) | [react_arxiv_2611_13929.md](../sources/papers/react_arxiv_2611_13929.md) | 负载导航成功与分方向速度/航向误差均须报告 |
| [wiki/methods/diffusion-policy.md](../wiki/methods/diffusion-policy.md) | [robofft_arxiv_2609_32236.md](../sources/papers/robofft_arxiv_2609_32236.md) | RoboFFT 的 matching-loss 比率为代理，不当作 PPO 精确似然比 |
| [wiki/methods/ppo.md](../wiki/methods/ppo.md) | [robofft_arxiv_2609_32236.md](../sources/papers/robofft_arxiv_2609_32236.md) | RoboFFT 的 matching-loss 比率为代理，不当作 PPO 精确似然比 |
| [wiki/methods/reinforcement-learning.md](../wiki/methods/reinforcement-learning.md) | [sdpg_visual_rl_arxiv_2605_26478.md](../sources/papers/sdpg_visual_rl_arxiv_2605_26478.md) | SDPG 的物理辅助环境与渲染环境分开计数；不改变其他视觉蒸馏框架定位 |
| [wiki/entities/genesis-sim.md](../wiki/entities/genesis-sim.md) | [sdpg_visual_rl_arxiv_2605_26478.md](../sources/papers/sdpg_visual_rl_arxiv_2605_26478.md) | SDPG 的物理辅助环境与渲染环境分开计数；不改变其他视觉蒸馏框架定位 |
| [wiki/methods/policy-optimization.md](../wiki/methods/policy-optimization.md) | [sdpg_visual_rl_arxiv_2605_26478.md](../sources/papers/sdpg_visual_rl_arxiv_2605_26478.md) | SDPG 的物理辅助环境与渲染环境分开计数；不改变其他视觉蒸馏框架定位 |
| [wiki/tasks/locomotion.md](../wiki/tasks/locomotion.md) | [sdpg_visual_rl_arxiv_2605_26478.md](../sources/papers/sdpg_visual_rl_arxiv_2605_26478.md) | SDPG 的物理辅助环境与渲染环境分开计数；不改变其他视觉蒸馏框架定位 |
| [wiki/entities/gr00t-visual-sim2real.md](../wiki/entities/gr00t-visual-sim2real.md) | [sdpg_visual_rl_arxiv_2605_26478.md](../sources/papers/sdpg_visual_rl_arxiv_2605_26478.md) | SDPG 的物理辅助环境与渲染环境分开计数；不改变其他视觉蒸馏框架定位 |
| [wiki/methods/sumo.md](../wiki/methods/sumo.md) | [smpc2rl_arxiv_2608_12063.md](../sources/papers/smpc2rl_arxiv_2608_12063.md) | SMPC-to-RL 是 MPC 专家到 RL 策略的训练方向，与 Sumo 运行时层级相区分；judo 非官方实现 |
| [wiki/comparisons/mpc-vs-rl.md](../wiki/comparisons/mpc-vs-rl.md) | [smpc2rl_arxiv_2608_12063.md](../sources/papers/smpc2rl_arxiv_2608_12063.md) | SMPC-to-RL 是 MPC 专家到 RL 策略的训练方向，与 Sumo 运行时层级相区分；judo 非官方实现 |
| [wiki/comparisons/online-vs-offline-rl.md](../wiki/comparisons/online-vs-offline-rl.md) | [smpc2rl_arxiv_2608_12063.md](../sources/papers/smpc2rl_arxiv_2608_12063.md) | SMPC-to-RL 是 MPC 专家到 RL 策略的训练方向，与 Sumo 运行时层级相区分；judo 非官方实现 |
| [wiki/entities/mjlab.md](../wiki/entities/mjlab.md) | [smpc2rl_arxiv_2608_12063.md](../sources/papers/smpc2rl_arxiv_2608_12063.md) | SMPC-to-RL 是 MPC 专家到 RL 策略的训练方向，与 Sumo 运行时层级相区分；judo 非官方实现 |
| [wiki/methods/model-predictive-control.md](../wiki/methods/model-predictive-control.md) | [smpc2rl_arxiv_2608_12063.md](../sources/papers/smpc2rl_arxiv_2608_12063.md) | SMPC-to-RL 是 MPC 专家到 RL 策略的训练方向，与 Sumo 运行时层级相区分；judo 非官方实现 |
| [wiki/entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md](../wiki/entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) | [solo_arxiv_2608_26583.md](../sources/papers/solo_arxiv_2608_26583.md) | SOLO 的 QR / TA-MSE、DPL / AME / SSR 的感知路线分开，保留教师学生边界 |
| [wiki/concepts/privileged-training.md](../wiki/concepts/privileged-training.md) | [solo_arxiv_2608_26583.md](../sources/papers/solo_arxiv_2608_26583.md) | SOLO 的 QR / TA-MSE、DPL / AME / SSR 的感知路线分开，保留教师学生边界 |
| [wiki/entities/paper-ame-attention-based-map-encoding.md](../wiki/entities/paper-ame-attention-based-map-encoding.md) | [solo_arxiv_2608_26583.md](../sources/papers/solo_arxiv_2608_26583.md) | SOLO 的 QR / TA-MSE、DPL / AME / SSR 的感知路线分开，保留教师学生边界 |
| [wiki/tasks/stair-obstacle-perceptive-locomotion.md](../wiki/tasks/stair-obstacle-perceptive-locomotion.md) | [solo_arxiv_2608_26583.md](../sources/papers/solo_arxiv_2608_26583.md) | SOLO 的 QR / TA-MSE、DPL / AME / SSR 的感知路线分开，保留教师学生边界 |
| [wiki/entities/paper-ssr-humanoid-open-world-traversal.md](../wiki/entities/paper-ssr-humanoid-open-world-traversal.md) | [solo_arxiv_2608_26583.md](../sources/papers/solo_arxiv_2608_26583.md) | SOLO 的 QR / TA-MSE、DPL / AME / SSR 的感知路线分开，保留教师学生边界 |
| [wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md](../wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md) | [tapestry_arxiv_2610_36823.md](../sources/papers/tapestry_arxiv_2610_36823.md) | TAPESTRY 的视频训练先验与部署动作单步路径分开 |
| [wiki/methods/star-vla.md](../wiki/methods/star-vla.md) | [thaw_vla_arxiv_2609_24682.md](../sources/papers/thaw_vla_arxiv_2609_24682.md) | THAW-VLA 为训练期特征蒸馏，部署不调用教师；收敛 StarVLA 的普遍领先措辞 |
| [wiki/entities/paper-gift-intermediate-feature-training.md](../wiki/entities/paper-gift-intermediate-feature-training.md) | [thaw_vla_arxiv_2609_24682.md](../sources/papers/thaw_vla_arxiv_2609_24682.md) | THAW-VLA 为训练期特征蒸馏，部署不调用教师；收敛 StarVLA 的普遍领先措辞 |
| [wiki/concepts/progress-reward-modeling.md](../wiki/concepts/progress-reward-modeling.md) | [topreward_arxiv_2602_19313.md](../sources/papers/topreward_arxiv_2602_19313.md) | TOPReward 的 VLM 进度信号不等于成败保证；OXE 是数据集，AWR 是策略更新方法 |
| [wiki/concepts/open-x-embodiment.md](../wiki/concepts/open-x-embodiment.md) | [topreward_arxiv_2602_19313.md](../sources/papers/topreward_arxiv_2602_19313.md) | TOPReward 的 VLM 进度信号不等于成败保证；OXE 是数据集，AWR 是策略更新方法 |
| [wiki/methods/awr.md](../wiki/methods/awr.md) | [topreward_arxiv_2602_19313.md](../sources/papers/topreward_arxiv_2602_19313.md) | TOPReward 的 VLM 进度信号不等于成败保证；OXE 是数据集，AWR 是策略更新方法 |
| [wiki/entities/aloha.md](../wiki/entities/aloha.md) | [transformer_transformer_arxiv_2607_25798.md](../sources/papers/transformer_transformer_arxiv_2607_25798.md) | 纠正 ALOHA2 为论文所写 ALOHA，补原始作者与单次真机比较限制 |

## [2026-11-12] ingest | THAW-VLA | 论文 v3 复核与实体健康度补全

- 原因：同一论文已经入库，不创建重复实体；将全文通读状态、项目身份和源码核对补全至既有 THAW-VLA 节点。
- 核查：arXiv:2609.24682v3、作者项目页、GitHub README 与预计算 / 蒸馏 / 评测源码、Hugging Face 模型列表。
- 结论：Cosmos3-Nano 特征离线缓存，训练使用余弦对齐损失且部署去掉辅助头；权重可公开浏览，但 README 仍写 private。
- 产物：wiki/entities/paper-thaw-vla.md，及论文/项目页/源码三份 sources 归档；保留 Mermaid 主流程图并修订源码运行时序图。

## [2026-11-12] ingest | Cartwheel Control 三机型全身跟踪控制策略

- 通读官方模型卡、README 和核心仿真/策略运行源码，新增一手来源与知识实体；附 Mermaid 主流程及已核实的源码运行时序图。
- 明确三款机器人模型、50 Hz 控制 / 200 Hz 物理步进，以及无训练开源、无真机验证、无仿真随机化等边界。

## [2026-11-12] ingest | Cosmos 3 Interactive World Simulation 官方报告复核

- 复用已存在的 Cosmos Interactive World Simulation 唯一实体，不拆分四个 checkpoint 或重复建页。
- 重新核对 NVIDIA 2026-11-04 技术报告的时序因果注意力、四阶段后训练和原表关键指标：Bimanual 1× GB300 48.1 FPS；Sim-Auto 7 路 RGB + LiDAR 16× GB200 16.7 FPS。
- 新增 NVIDIA Cosmos Lab 官方项目页一手来源归档，修正旧报告日期和“双向 / 流式”“实时 / 30 FPS”“视觉生成 / 动作策略”的混淆；保留现有项目 Mermaid 流程图与源码时序图。
- 权重与框架已公开，但完整端到端闭环、传感器适配、模型安全评估仍需开发者自己完成。随后补充通读报告正文 §1–9、附录 A–D 的可读取文本与图表文字转写，并新增 Isaac Lab 策略闭环实验的正反例；唯一 wiki 节点补充指向原文归档的 `original` 字段，按三项结构健康规则核算为 3/3。PDF 高分辨率图片未独立目视审计，GPU 实验未复现。

## [2026-11-12] ingest | sources/papers/fast-motion-retargeting-pipeline-humanoid_arxiv_2610_28470.md — 精读 FRDV 并核对 2.0 开源实现

- 升级已有 FRDV 唯一论文实体，补全文中约束 SQP／RTI、可选 CI-iLQR 及两张 Mermaid 图，纠正过时的 pixi 运行命令与模块路径。
- 新增官方项目页和代码仓库来源归档；2.0 README 确认**公开的是运动学阶段，动力学验证阶段未开源**。
- 明确区分论文 1.0（9,156 FPS）与 2.0 Apple M1 热运行 8 workers（503,288.6 FPS）不同设置和测量口径；未宣称本地复现。

## [2026-11-12] ingest | CoRL 2026 Glen Berseth 阅读清单 101 篇：博客全文归档 + 概述页 + 逐篇详情节点（新建 / 升级到 3/3，2 篇 draft）

## [2026-11-12] ingest | sources/repos/mingrammer-diagrams.md — 收录 Diagrams（Python Diagram as Code）

- 意图：将 Diagrams 作为可版本管理的 Python 云系统架构可视化工具单独收录，并与 Mermaid.js 关联。
- 开源结论：官方 MIT 开源，源码及预置图标、CLI 均可公开获取；仅绘图，不控制实际云资源或生成 Terraform/CloudFormation。
- 证据：通读 README、pyproject.toml、Diagram/Node/Edge/Cluster 实现、CLI 入口与官方 Installation/Diagram/Cluster/Edge/Playground 文档。
- 知识沉淀：[Diagrams](../wiki/entities/mingrammer-diagrams.md)；附 Mermaid 流程及源代码时序，纠正“17 家云”与 Python 版本要求混淆。

## [2026-11-12] ingest | NVIDIA Holoscan SDK 5.0 — 实时多传感器与 Physical AI 运行时

- **意图：** 将 NVIDIA Holoscan 平台 SDK 与此前已收录的 Sensor Bridge 区分，新增带原文/源码证据的完整技术节点。
- **一手资料：** NVIDIA 官方 SDK 5.0 文档、2026-10-21 发布的 `v5.0.0` release、`slow_fast_fusion.cpp` 与 `camera_imu_control.cpp`。
- **开源结论：** SDK 本体与可运行 C++ / Python 示例已公开；HSB 是另一个独立接入项目；未在本地编译或做真实机器人时延实测。
- **关键页：** [Holoscan SDK](../wiki/entities/nvidia-holoscan-sdk.md)、[官方文档归档](../sources/sites/nvidia-holoscan-sdk-5.md)、[源码归档](../sources/repos/nvidia_holoscan_sdk.md)。

## [2026-11-12] ingest | sources/repos/nutlope-hallmark.md — 收录 Hallmark 前端设计 Agent Skill 与源码检查链

- 意图：将用户提供的 Nutlope/hallmark 原始仓库转换为可交叉引用的工具实体知识页。
- 核对：通读官方 README 与 SKILL.md，核查主题选择和 sloplint 的源码入口；官网确认安装命令 `npx skills add nutlope/hallmark -g`。
- 开源结论：MIT；技能文档、50 个主题目录和 Node.js 检查脚本公开；浏览器渲染检查另需 Chrome 与 puppeteer-core。
- 写回：新增 [Hallmark](../wiki/entities/hallmark.md)，关联 [MengTo/Skills](../wiki/entities/mengto-skills.md)。
- 验证边界：已核对源码与官方文档，未实际安装执行，也未运行完整知识库 CI。

## [2026-11-12] ingest | 4D-HOF 与三篇基础文献

- 意图：补足 4D 手物体交互中，视觉初始化、条件流匹配、物体 6D 位姿、手部 MANO 之间的技术联系。
- 主要结果：新增 4D-HOF 主知识实体（论文/官网/实现统一身份）与双语阅读、Mermaid 流程图和真实源码推理时序；归档 Albergo et al.、WiLoR、FoundationPose 三篇一手文献。
- 开源边界：TAMU-Visual-AI/4D-HOF 当前公开 HO3D 的推理/评估，不等于完整训练与原始视频初始化。
- 关联：复用已有 WiLoR 方法页，新增与 4D-HOF 的互链。
- 通读边界：已完成 4D-HOF v1 全文；本次补读 WiLoR CVPR 2025 正文和 supplementary，并结合官方 demo.py 补全来源、流程和实验边界。Stochastic Interpolants 与 FoundationPose 尚属初步核验，未标记已通读。

## [2026-11-12] ingest | Eureka ICLR 2024 官方论文与源码复核

- 在已有 [Eureka 论文实体](../wiki/entities/paper-eureka-llm-reward-design.md) 上增补基于源码的 Mermaid 运行时序图，没有新增重复项目节点。
- 复核 [arXiv 2310.12931v2](https://arxiv.org/html/2310.12931v2) 与 [官方项目页](https://eureka-research.github.io/)，新增 [官方仓库源码档案](../sources/repos/eureka-research-eureka.md) 和 [项目页归档](../sources/sites/eureka-research.md)。
- 源码快照 eureka-research/Eureka@9eee428；核实 MIT 许可、`eureka.py` → `train.py` → `rl_games` 的训练/反思路径；发现 README 和 config.yaml 的 sample/iteration 默认值不一致。
- 论文原文通读结果沿用 2026-11-08 的详细归档；本次源码检查只读与本流程相关的文件，未运行训练或视频。

## [2026-11-12] ingest | Runway Praxis-1 视频预训练到机器人控制

- 通读 Runway 官方技术报告，核对视频预训练、具身中训练、视频—动作联合训练、本体适配与 benchmark 的评测边界。
- 已核查 Runway 官方仓库公开权重、推理、MuJoCo 仿真、策略服务及微调入口；记录源码运行时序并补充 WAM 概念交叉引用。
- 新建独立项目节点，与历史同名 Praxis（第一视角全身操作）及 OAT 的 praxis-vla 明确区分。

## [2026-11-12] ingest | sources/papers/ego2robot_learning_survey_arxiv_2611_13610.md — 通读 Ego2Robot Learning 综述并建立独立实体

- 对 2026-11-10 的 arXiv:2611.13610v1 通读四范式、三类数据资源、五项开放挑战并绘制论文分类 Mermaid 图；区分库内 arXiv:2608.02580 同名合成方法。
- 项目页公开、论文 HTML 可读；GitHub 入口当前 404，未找到本综述自身可运行源码，因此源码时序图不适用。
- 关联既有 Ego2Robot 论文页避免孤儿节点；未修改派生 catalog / log / exports。

## [2026-11-12] ingest | sources/papers/rethinking_figures_arxiv_2611_08486.md — 通读 NTU 科研图示生成式 AI 评价研究

- 核对 arXiv:2611.08486v1 官方全文及 NTU AI4X 图集，收录 200 篇论文、371 张引导图/框架图的样本设计与保真评估。
- 记录 369 张修订图通过研究流程中的保真核查、清晰度模型评分均值 +0.428、美学协调评分均值 −0.111；明确单模型评价不能代表人类读者测试或 AI 使用的因果效应。
- 图集及 CSV 公开，但项目页未列出可核实的研究可运行源码仓库；不虚构源码时序图。
- 写回：wiki/entities/paper-rethinking-ai-scientific-figures.md，并从 AI Auto-Research 页面建立站内入链。

## [2026-11-11] ingest | sources/papers/self_refine_arxiv_2303_17651.md — 收录 Self-Refine 自反馈迭代改进

- 核对 arXiv v2 原文与附录，七任务评测及数学推理的自评瓶颈。
- 核实官网 Code 指向 madaan/self-refine，源码已开源；记录缩写生成与对话生成的真实入口以及论文算法和脚本停止条件的差异。
- 升格唯一论文实体节点并与 RSI 现有知识页互链，加入 Mermaid 主流程图和源码时序图。

## [2026-11-11] ingest | sources/papers/tcsexam_arxiv_2611_07962.md — TCSExam v1 论文、项目与评测源码

- 意图：归档理论计算机科学研究的四赛道可核验 benchmark，避免把指数误作准确率或机器人能力。
- 来源：arXiv v1 全文、Moonshot AI 项目/交互结果、MoonshotAI/TCSExam 官方源代码与运行手册。
- 开源：代码、任务与部分验证资源可用；部分独立 backend/固定镜像/来源材料需单独准备；许可按内容区分。
- 沉淀：[TCSExam 统一论文实体](../wiki/entities/paper-tcsexam.md)；关联 AI Agent 评测。
- 验证：静态阅读/接口核对；未执行模型或 Docker 复现。

## [2026-11-11] ingest | 具身智能小站 11-11（53 篇）与 43 个论文节点

## [2026-11-11] ingest | sources/sites/huawei-harmonyos-developer-doc-center.md — 收录华为 HarmonyOS 5.0+ 开发者文档中心

- 将官方文档入口、开发者知识 MCP、llms.txt 两级索引编译为单个双语实体节点；附 Mermaid 文档获取流程。
- 已通读文档中心主页、MCP 与 llms.txt 官方指南、一级索引；未扩大宣称至整个 API 文档库。
- 开源边界：网页与索引公开；知识 MCP 为远程服务，未找到可核验的官方服务端源码运行入口，源码时序图不适用。
- 与 Agentic Coding 工程实践建立双向交叉引用，强调按 API 版本检索、留存出处和运行验证。

## [2026-11-11] ingest | ReflexArc 论文全文精读与现有节点升级

- 在原有唯一实体上升级 ReflexArc（arXiv:2611.04424v1）的完整方法、训练、真机冲击实验与消融对照，避免同论文重复建页。
- 核对官方项目页当前代码待发布；不编造 ARC 源码运行时序图。
- 新增原文通读字段与主流程 / ARC-Gym Mermaid 图，区分 Fig. 6 的箱体冲量与 Table I 的 100 ms 冲量口径。
- 对应节点：wiki/entities/paper-reflexarc.md；原文：sources/papers/reflexarc_arxiv_2611_04424.md。

## [2026-11-11] ingest | zju-foundations-of-llms | 浙江大学《大模型基础》教材

- 官方仓库：https://github.com/ZJU-LLMs/Foundations-of-LLMs；中文/英文 PDF 与六章分章、Paper List 已定位。
- 新增 wiki/entities/zju-foundations-of-llms.md，并从 Transformer 概念页引入；来源归档拆分为书籍 PDF 与官方 README。
- 原文核对：官方 README 已通读；对照中文教材 PDF 的可检索全文镜像完成六章 §1.1–§6.5 的分节阅读，记录公式/图示/案例及版本差异边界。教材与当前官方 GitHub PDF 的二进制版本一致性仍未独立确认，英文版尚未逐节对照。
- 教材资料仓库不提供明确运行入口，Mermaid 绘制教材知识路径，源码时序图不适用。

## [2026-11-11] ingest | TacitVLA（arXiv:2610.17540）— 推理监督与动作时延解耦

- 意图：通读论文 v1 正文与 Appendix A–D，补充 VLA 的 attention-mask、流匹配动作专家和异步子任务账本知识。
- 一手来源：sources/papers/tacitvla_arxiv_2610_17540.md、sources/sites/tacitvla.md。
- 编译实体：wiki/entities/paper-tacitvla.md；从 wiki/methods/vla.md 建立入链。
- 官方开源状态：截至 2026-11-11 项目页仍标“Code soon”，无可核实运行入口；未编造源码时序。
- 证据边界：区分 RoboMME Counting-only 89.5% 与 16-task 训练 82.7%；最多 3.4× 为动作就绪延迟对比，不是全系统控制周期。

## [2026-11-11] ingest | sources/repos/code-review-skill.md — 模块化代码审查技能

- **目标：** 引入 Code Review Skill 的四阶段审查、语言指南按需读取、严重性等级和差异分析器机制。
- **一手资料：** 通读官方 SKILL.md，检查 README、官方 GitHub Pages、Python 分析器与其测试；源码与站点皆 MIT 开放。
- **成果：** 新增 [独立 wiki 节点](../wiki/entities/code-review-skill.md)、[原始仓库归档](../sources/repos/code-review-skill.md)、[项目站归档](../sources/sites/code-review-skill.md)，并与相邻工程技能节点互链；提供 Mermaid 项目流程图与基于 Python 真实调用的运行时序图。
- **限制：** 不把启发式脚本描述成完整漏洞扫描；未执行上游单元测试或真实 PR 的效果 benchmark。

## [2026-11-11] ingest | 激光雷达SLAM综述（新机器视觉转载）：综述归档 + 概念页 + 19 个算法独立节点

## [2026-11-11] ingest | PartyMimic 单卡分钟级全身运动跟踪

- 意图：将 RoboParty Lab 的 PartyMimic 一手项目资料、全套训练数据配方、统一评测与 SuperMimic 消融落地为独立知识节点。
- 开源：官方已发布训练/数据/ONNX/评测代码与 G1、RP1 checkpoint；原始数据及派生物受到源数据许可证约束。
- 写回：`sources/sites/partymimic.md`、`sources/repos/partymimic.md`、`wiki/entities/partymimic.md`；含 Mermaid 数据流及源码时序图。
- 边界：数据为官方结果，未进行单卡或真机复现；修正转载中 RP1 16 mm 的近似数与 `sparse5` 输入数目口径。

## [2026-11-11] ingest | A²-MEAS 论文已有深读节点：补核官方开源、实现时序和复现边界

- 目的：对照 arXiv:2611.09124v1、官方项目页和 `AutoLab-SAI-SJTU/A2MEAS` `evaluation` 分支，避免重复创建已有主节点。
- 开源结论：已公开 BEHAVIOR / RoboTwin 推理和评测实现、权重与一个 Adapter；完整纠错配置、部分任务特化策略及完整训练基础设施未在当前发布版开放。
- 关键区别：论文完整 BEHAVIOR Q-score 0.6411 / SR 45.40%；官方 README 发布版复现表 0.5287 / 32.40%，本次未执行 GPU benchmark。
- 产物：补充项目主页与源码两份来源归档，更新论文归档及唯一主节点，新增基于实际源码入口的 Mermaid 运行时序图。

## [2026-11-11] ingest | 生成动作与人形闭环关联综述

- 意图：去重补齐 Motion Graphs / MDM / A-MDM / AAMDM / Kimodo-Policy，并建立非 roadmap 对照节点。
- 开源核查：MDM、A-MDM 与 Kimodo-Policy 有官方可运行仓库；Motion Graphs、AAMDM 官方项目页本次未确认可运行代码。
- 阅读状态：后续已通读五篇论文正文及适用附录，复核实验表、代码入口和关键边界；本次七个修改 wiki 页健康度均为 3/3；未在本地复现训练或真机。

## [2026-11-11] ingest | SeeBFM：接入地形扫描后训练与双深度相机视觉感知路线

- **意图：** 以作者项目页、官方完整演示脚本/字幕和浏览器源代码为一手材料，将 SeeBFM 纳入 BFM 技术谱系；记录高度扫描条件化、地形无关 backward 提示、独立深度学生估计器、仿真穿越率与失败模式。
- **开源结论：** `capfab/seebfm-media` 公开的是项目网页、视频及预录仿真动作的 3D 回放，并非控制策略训练、推理或 G1 部署源码。
- **关键边界：** 作者主页标注 under review，尚未取得完整论文/附录；现有官方演示为仿真，G1 搭载深度学生的真实测试待完成。因此知识节点保持 `draft`、原文通读标为未完成，PR 保持 Draft。
- **关键页：** `wiki/entities/paper-seebfm.md`，`sources/papers/seebfm_preprint_2026.md`；从行为基础模型概念页增加交叉引用。

## [2026-11-11] ingest | sources/sites/qiayuan-liao-homepage.md — 通读 Qiayuan Liao 学术主页并升级研究索引

- **意图：** 复用既有 `wiki/entities/qiayuan-liao.md`，把六项研究、五个软件项目映射至已有实体而不重复建页。
- **核验：** 主页全文、Workhorse 与 SuperMimic 等官方页面，whole_body_tracking 与 mjlab README；发现 Walking in Narrow Spaces 署名/入口误链及 Berkeley Humanoid 源码 404。
- **开源结论：** whole_body_tracking 已归档；legged_control 主页标注 retired 但仓库未设置 archived；mjlab 公开维护；Workhorse 代码暂未发布。
- **关键页：** `wiki/entities/qiayuan-liao.md`；`sources/sites/qiayuan-liao-homepage.md`。补足完整阅读骨架、研究导航 Mermaid 图与单页原文追溯；人物索引不伪造跨项目源码时序图。

## [2026-11-11] ingest | sources/sites/corl-2026-program.md — 扩充 CoRL 2026 官方议程、Keynotes 与论文检索导航

- 对照大会 Program、首页、Keynotes、报告说明与 OpenReview 会议入口，增补场地、日期、报告类型、三场 keynote 和论文 ingest 追溯路径。
- 复用已存在的 CoRL Program 来源与 SuperMimic 关联，未新建重复会议项目或未核实的论文占位节点。
- Accepted Papers 动态正文与 Cvent 场次表未取得；直播公告不等于单篇论文可验证的录播 URL。此次仅修改 sources/ 和 log.d/，不触及 wiki 与派生文件。

## [2026-11-10] lint | 全量 lint 清零：29 个 wiki 实体补齐对比/评测/结论/重定向就绪度章节与评测基准、感知栈枢纽回链；flex-rsi 陈旧声明误报改写；gr00t-2 补 venue；缺页概念巡检豁免 openpi / start；review 22 个陈旧页面（补论文回链、修正 action-chunking 子步骤口径与 CRISP 同名页描述）

## [2026-11-11] ingest | Zane Hub #389《如何对机器人关节模组进行轻量化设计》：新增 robot-joint-module-lightweight-design 概念页，一手核对 Sandia 散热数字、国标与 CSG 对 CSF，标出未核实数字与槽满率自相矛盾

## [2026-11-11] ingest | sources/papers/dexroam_arxiv_2609_35761.md — DexRoam 全文精读并提升既有论文实体健康度

- 复核 arXiv 全文与附录、CoRL 2026 项目页、采集对齐与双 VLA 训练代码的实际入口。
- 不新建重复节点，升级既有 DexRoam 论文实体，补原文通读标记、Mermaid 主流程图、源码运行时序图与工程实践。
- 核实 29%→56% / 32%→57% 的五任务成功率及人机混合示教边界，公开 HF 50 条 episode 仅为单任务示例数据。

## [2026-11-11] ingest | CamoDreamer / arXiv:2607.17768v2 — 上下文解耦伪装图像生成

- 阅读作者 arXiv HTML v2 全文含附录，归档 CCB、CDAS、FACB、LAKE-RED 结果、下游 ZoomNet 验证及方法局限。
- 核对作者 GitHub 主分支仅 README 与展示图片，Oral 标记来自作者 README；未发布可运行代码，不虚构源码时序图。
- 新增论文唯一实体与主干 Mermaid 流程图，并从目标检测方法页建立入链；未修改由 bot 维护的 catalog.md/log.md。

## [2026-11-10] ingest | ResGAC（arXiv:2610.09479）全文复核与原节点升级

- **对象：** Precise SE(3) End-Effector Tracking in Whole-Body Humanoid Control / 全身人形控制中的精确 SE(3) 末端执行器跟踪。
- **去重：** 保留唯一实体 `wiki/entities/paper-resgac-precise-se3-end-effector-tracking.md`；论文、官网继续指向同一实体，不新建重复项目节点。
- **一手来源：** https://arxiv.org/html/2610.09479v1 ，已核读正文摘要、I–V（方法公式 1–30、实验 Tables I–IV 和结论）；https://github.com/ResGAC/ResGAC-website 中 README.md/index.html/details.html 已核查站点展示和补充参数。
- **修订：** 补通读标记与原文 original 字段；中英双标题、阅读骨架、GAC 无实测 wrench 的边界、控制公式、六阶段训练和真实实验条件、重画 Mermaid 算法流程图；修正被误标为原文直引的改写摘要。
- **开源状态：** 官网注明 Code 将在论文被接收后开放；当前只有项目展示网页源文件，无可核验的控制器训练/部署入口，源码 sequenceDiagram 暂不适用。
- **工程与评测边界：** 记录 G1 50 Hz、FastSAC、4096 环境、L40S、OptiTrack 外部定位/配准、插孔 18/20 与 H0 对不同轴不同程度改善。
- **派生文件：** 未修改 `catalog.md`、`log.md` 或前端导出文件，等待主分支自动生成。

## [2026-11-10] ingest | sources/papers/agenticgenplan_coding_agents_generalized_tamp_arxiv_2609_30233.md — 通读 AgenticGenPlan 原文，核对官方项目与 RoboCode 运行入口，建立英中双语 TAMP 泛化节点、Mermaid 主流程图和源码时序图；澄清“同一环境内不同实例”不等于跨模拟器迁移。

- 一手材料：arXiv:2609.30233v1 官方 HTML、agenticgentamp.github.io、tomsilver/robocode@d3d42dd、作者 Hugging Face 运行数据。
- 开源状态：研究代码和运行数据已公开；作者论文 held-out seed 仍需按需申请。
- 规模核对：28 环境、980 个程序、98,000 次评估；16 个 planner 环境子集为 47% 对 Astra 95%；动态 3D 仍有明显弱项。
- 防重复：论文、项目站点与官方源码归同一 wiki 项目实体；仅新增源文件与 log.d，不提交 catalog.md / log.md。

## [2026-11-10] ingest | PlanContext | 原文精读与导航意图成对评测基准

- **意图：** 收录 arXiv:2611.03067v1，建立独立论文实体并把六类驾驶情境、三要素成功判定、NAS/CPS/NCS/LAS/MCS 与 23 模型结论连到已有 OneVL。
- **来源：** sources/papers/plancontext_arxiv_2611_03067.md；sources/sites/plancontext-project.md。
- **原文：** 阅读 arXiv v1 正文与附录 A–E，来源归档记录了章节/表格/实验及局限。
- **开源：** 官方项目页截至 2026-11-10 标注 Code / Datasets Coming soon；不虚构代码入口或源码运行时序图。
- **落点：** wiki/entities/paper-plancontext.md；补 OneVL 交叉引用。避免修改 main 自动维护的 catalog.md / log.md。

## [2026-11-10] ingest | sources/repos/velxio.md — 核验 Velxio 开源嵌入式固件与 SPICE 协同仿真平台

- 意图：将真实固件编译、CPU 指令仿真、ngspice-WASM 数模联合求解的架构整理为独立知识节点。
- 一手资料：Velxio 官网与年付定价、官方 README / 架构文档 / 模拟器实现、作者在 Espressif Developer Portal 的技术文章。
- 事实校正：正确拼写 Velxio；官网 35 板/6 类与源码 README 40 板/5 CPU 家族统计不一致；Linux 不是 ISA。
- 开源结论：AGPL-3.0 核心开源，STM32 / 树莓派 Linux 等商业板卡后端及 AI Agent / 账号功能由私有 overlay 提供。
- 沉淀：新增 [Velxio](../wiki/entities/velxio.md)，并与 [Wokwi](../wiki/entities/wokwi.md) 双向互链。

## [2026-11-10] ingest | sources/papers/tf2_steering_tactile_forecast_arxiv_2611_01483.md — TF²-Steering 原文精读与唯一节点升级

- **意图：** 将 11-04 周报的索引级 TF²-Steering 升级为直接阅读 arXiv v1 正文、附录的可检索知识节点；复用原项目身份，不新增重复实体。
- **原文核验：** 阅读作者官方 HTML 全文，核对触觉预测/反馈双专家、Flow Matching 速度场修正、stop-gradient、异步 chunk 执行、三阶段训练和 Tables 1–7。
- **结果与口径：** 六项仿真成功率 68.3%（较 FTP-1 摘要报告 +10.7 pp）；六项真机 PSR 71.5%（较 T-Rex +9.1 pp，非二值成功率）。
- **开源结论（2026-11-10）：** 项目主页暂未提供可访问的 Code / 官方 GitHub 地址；已补方法 Mermaid 流程图，源码时序图不适用，不编造代码入口。
- **修改：** 同步更新 sources/papers、sources/sites 与 wiki/entities/paper-tf2-steering-tactile-forecast.md；不改 catalog.md / log.md 等派生文件。

## [2026-11-10] ingest | 具身智能小站 11-10（22 篇：A²-MEAS 深读 + TPS-A* / 被动折叠四旋翼 + 19 篇扫读）：新建 20 个独立论文详情节点（逐篇通读核对小站说法），复用 2 个既有节点，新增来源归档与阅读坐标页

## [2026-11-10] ingest | sources/papers/dgm_arxiv_2505_22954v3.md | DGM arXiv v3

- **意图：** 将 Darwin Gödel Machine（Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents）整理为 Robotics_Notebooks 可检索的独立中英双语知识实体，复用已有源码归档。
- **资料：** arXiv:2505.22954v3 正文与附录 A–J；Sakana AI 官方介绍；jennyzzt/dgm 官方 README、DGM_outer.py、self_improve_step.py 及源码入口。
- **主要结论：** 固定基础模型、探索可修改的编码 Agent 代码；用外部编程基准评估与开放式 archive 保留暂时退步的候选。SWE-bench Verified 20.0%→50.0%，完整 Polyglot 14.2%→30.7%；50 题搜索集的 38.0% 与全量复评须分开读。
- **开源结论：** 官方仓库 Apache-2.0，Docker / Python 主入口与示例代码已发布。未实测完整进化，需付费模型调用，并须隔离不可信代码。
- **写回：** wiki/entities/paper-darwin-godel-machine.md；sources/papers/dgm_arxiv_2505_22954v3.md；sources/sites/dgm-sakana-ai.md；更新 sources/repos/darwin-godel-machine.md 与 roadmap/depth-rsi.md。
- **图表：** 论文方法 flowchart、对照源码调用路径的 sequenceDiagram。
- **局限：** 论文目标劫持案例与高算力成本；未实证机器人真机或基础模型权重自我更新。

## [2026-11-10] ingest | Guava（arXiv:2606.18363v3）：机器人语义 Harness 与 4B 蒸馏

- **意图：** 区分大模型逐步语义工具调用和底层实时控制，补足带失败恢复的数据蒸馏路线。
- **一手核对：** 通读论文 v3 正文/附录，核对项目页、发布仓库 README、评测主链、数据采集与恢复分支、SFT/GRPO 入口。
- **技术核心：** GPT-5.4 → 共享工具 Harness + MuJoCo 轨迹/恢复分支 → Qwen3.5-4B SFT；GRPO 仅附加于选定长任务。
- **数据口径：** 2,268 条成功及恢复轨迹（1,554 主轨迹/714 分支）；仿真 15×30 次 87.1%，真机 9×10 次 90.0%（论文作者报告）。
- **源码与权重：** 官方仿真执行、轨迹、训练及评测脚本公开；SAM3 权重与真实机器人条件另需具备。仓库根目录未发现顶层 LICENSE，授权不可臆断。
- **新增实体：** [Guava：机器人操作 Harness 中的前沿 VLM 蒸馏](../wiki/entities/paper-guava-harness.md)（含原文 Mermaid 流程图与源码运行时序图）。
- **站内关联：** [LLM 机器人控制接口](../wiki/concepts/llm-robotics-control-interfaces.md) 入链，区别于同名 3D 渲染 GUAVA。
- **测试边界：** 本次经 GitHub 静态源码核对；未启动 MuJoCo/模型推理或进行真机复现，完整 CI 以 PR Actions 为准。

## [2026-11-10] ingest | LingBot-Touch | 异构触觉 JEPA 表征与官方推理实现

- 意图：为 Robbyant LingBot-Touch 建立唯一项目实体，关联 LingBot 家族。
- 已核验：官网 4,983h / 三模态、26 真机 + 12 仿真任务、GitHub 推理入口/输入契约、Tiny/Small 冻结 encoder 和 Apache-2.0。
- 开源边界：当前发行提供推理链、样例及权重，不能等同于完整预训练开源。
- 复核完成：通过临时 GitHub Actions 按 SHA-256 校验并逐页阅读官方 PDF **27 页**（正文 §1–6、Appendix A–C、References）；技术报告和评测表已进入 sources/papers 与主实体。
- 关键纠正：论文 Table 2 的 26 项真机结果基于 **4K 预训练 Tiny**，§4 frozen probing 是 **5K Small**，§5.4 单独对比 **1K–5K Tiny**；多源预训练在固定总时长下存在空间精度 trade-off。
- 节点健康度：新实体与 Robbyant 公司总览均补齐原文核验锚点，目标按报告脚本验证 **3/3**；未做本地 GPU/真机数值复现。
- 主节点：[LingBot-Touch](../wiki/entities/paper-lingbot-touch.md)；[论文记录](../sources/papers/lingbot-touch-technical-report.md)。

## [2026-11-10] ingest | sources/papers/horizonstream_arxiv_2605_23889.md — 归档 NeurIPS 2026 HorizonStream 全文与流式三维重建源码

- 以 arXiv v2 正文 §1–5、Appendix A–E、官方主页及 GitHub 推理实现为一手依据，补充 Geometric Linear Attention、Gated Window Attention、Metric Readout Tokens 的方法图及真实推理时序图。
- 同一项目合并论文、项目页与代码为唯一 wiki 实体；从视觉/3D 感知研究地图加回链。
- 实验区分 48 帧训练→万帧推理、无/有回环 ATE/FPS、训练重叠和总内存口径；训练代码暂未公开，许可证 CC BY-NC-SA 4.0。

## [2026-11-10] ingest | EmbodiedEvo 原文与源码深读复核

- **意图：** 不重复创建既有 EmbodiedEvo 节点；按仓库最新规范登记 arXiv v2 全文通读及附录 A–F，修正 Playground / Test 只读边界，核对实际代码入口与仿真调用。
- **一手来源：** https://arxiv.org/html/2610.18867v2 ; https://lab.einsia.ai/embodiedevo/ ; https://github.com/Einsia/EmbodiedEvo
- **关键补充：** 区分 full 2,100 与配对 210 episode；+41.3%（相对无经验）与 -53.0%（相对原始历史）的不同成本口径；跨任务与未成功 Playground 的正面与局限案例。
- **开源边界：** 源码可访问，但项目级许可证未选定；仿真资源/GPU/模型服务另配。未本地复现 RoboDojo-Sim。
- **落地节点：** [EmbodiedEvo](../wiki/entities/paper-embodied-evo-coding-agent.md)。

## [2026-11-10] ingest | EgoWild2Dex | 既有节点论文全文与附录精读升级

- **意图：** 避免与历史 PR #2296 的 EgoWild2Dex 同项目节点重复，沿用唯一论文实体，补充原始文献通读证据。
- **原文：** arXiv:2609.23755v1（§I–VI，Algorithm 1，附录 A–D，图表）与 https://mmlab.hk/egowild2dex/。
- **研究事实：** EgoWild 538.9 h、179,049 episodes；GeoFormer 五级 8 参数单应变换，学 robot→ego，使用逆变换对齐 ego；三阶段 FM VLA（task-specific ego、robot-view glove、expert robot + 10 条 DAgger）。
- **工程边界：** 96.7% 是三任务各 10 次共 29/30 次真机成功；图像对齐 21.9× 不是控制策略加速；每任务 robot <1 h 不包含人类数据与 A100 训练算力。
- **开放核查：** 2026-11-10 项目页无可下载的 EgoWild/GeoFormer 官方实现与模型资源，论文仅承诺待发布，源码时序图不适用。
- **回写：** [EgoWild2Dex](../wiki/entities/paper-egowild2dex.md)；[论文源归档](../sources/papers/egowild2dex_arxiv_2609_23755.md)；[项目页源归档](../sources/sites/mmlab-egowild2dex.md)。

## [2026-11-10] ingest | Flow-GRPO（arXiv:2505.05470）：流匹配模型在线 GRPO

- 通读 arXiv v5 正文与附录，归档 ODE→SDE、GRPO、训练/推理步数和实验边界。
- 核对官网与已公开的训练代码；新增论文实体，附 Mermaid 方法流程图和基于真实源码的训练时序图。
- 与 Diffusion Policy 双向关联；GenEval 63%→95% 和 OCR 59%→92% 为图像生成评测，不能误读为机器人真机结果。

## [2026-11-10] ingest | 收录 Steel、ToolDex、Agentic Robotics 与 ODEAction，复用 GR00T 2 和 AMP1

- 意图：核对六项原始论文/项目，统一收录一手资料、作者实验指标、Mermaid 流程与开源状态。
- 去重：GR00T 2 与 Apple AMP1 已存在完整项目实体，本次只补充相关节点交叉链接。
- 新入库：Steel/Newton 求解器、ToolDex 工具示范数据集、智能体机器人对照研究、ODEAction 连续动作演化。
- 源码核验：Steel 的 SolverSteel 在 Newton 主仓已公开；其余新研究的官方完整代码/数据开放范围已标注证据边界。
- 指标边界：Steel 最高 13× 是异构仿真吞吐峰值；ODEAction 61.8% 是 EBench 成功率相对提升。均未在本地重测。

## [2026-11-10] ingest | sources/papers/fah_arxiv_2611_07711.md — 收录 FAH 手部 2D/3D 对应点估计、网格拟合与接触/世界系扩展

- 原始资料：arXiv:2611.07711v1、官方项目主页和 noahcao/FAH 开源实现；分别归档至 sources/papers、sources/sites、sources/repos。
- 知识沉淀：wiki/entities/paper-fah.md；使用论文主干流程图及可执行推理路径的源码时序图。
- 开源结论：代码 Apache-2.0；FAH 模型权重研究/非商用许可；MANO/SAM 等外部资产另行授权。
- 指标边界：HOT3D PA-MPJPE 4.31 mm、65 FPS 含网格拟合，不包含部位/接触全功能；与世界系模式速度区别记录。

## [2026-11-10] ingest | Zane Hub #388《机器人动力学仿真和动力学标定有什么区别和联系》：新增 robot-dynamics-simulation-vs-calibration 概念页，自算质心偏差与差分噪声量级，标出未核的标准条款与笔误疑点

## [2026-11-09] ingest | AdaPolicy 原论文深读与已发布源码复核

- 意图：将二手摘要级 AdaPolicy 节点升级为论文一手证据驱动的工程笔记，不重复建实体。
- 来源：arXiv:2610.34280v1（含附录）、作者项目主页与 teee000/AdaPolicy 源码。
- 开源结论：MetaWorld / RoboTwin 2.0 仿真训练评测代码已发布；未核实完整 LIBERO 与真机部署源代码。
- 知识产物：补 next-chunk 梯度机制、实验/消融与训练成本、Mermaid 流程及已核验入口的源码运行时序图；改进 wiki/entities/paper-adapolicy.md。

## [2026-11-09] ingest | HWAM arXiv:2610.12026v2 增量深读与节点校核

- 已有 HWAM 主节点，未重复建页；论文 v2 全文 §1–5 与附录 A–D 已核对，并更新来源、三路径 Mermaid 主流程与原文通读状态。
- 明确 ALOHA Clothes Folding 的 86.00 为 0–100 分任务完成评分（含部分完成得分），不是成功率。
- 2026-11-09 直接核对官方项目页：Code / Dataset / Video 均为 “Coming soon”，与 arXiv v2 摘要中的 available 描述存在落差；无可运行官方 HWAM 源码入口，不伪造源码运行时序图。

## [2026-11-09] ingest | LLM 推理开源贡献职业分层与六项目一手文档核验

- 意图：按学生、1–2 年工程师和资深跨行工程师给出可验证的推理引擎 / kernel 开源贡献入口。
- 一手资料：Nano-vLLM、Mini-SGLang、FlashInfer、vLLM、SGLang、TensorRT-LLM 官方源码、README 与贡献指南，全部为公开仓库。
- 写回：一页分阶段 wiki 路线与六个互不重复的项目详情节点（新建 Nano-vLLM、Mini-SGLang、FlashInfer、SGLang、TensorRT-LLM；升级已有 vLLM 清单节点），项目均含流程图与基于代码入口的时序图，补充既有软件工程知识页入链。
- 证据边界：尚未定位用户所述视频原稿；“10 月 24 日 Discord 组队”和“更容易合并”的表述不作为已证实事实；官方性能数字不冒充本站实测。
- 节点健康度：本 PR 涉及的 8 个 Wiki 页按仓库健康度三项规则逐项检查均为 3/3；完整 CI 仍待检查，以最终 Actions 结果为准。

## [2026-11-09] ingest | 具身智能小站 11-09（29 篇：SLA 深读 + Flex-RSI / 美团 MR0 跟进 + 26 篇扫读）：新建 19 个独立论文详情节点（逐篇通读核对小站说法），复用 10 个既有节点，新增来源归档与阅读坐标页

## [2026-11-09] ingest | CamX / CamUVA | 跨本体机器人数据与 rollout 展示

- **意图：** 收录 https://camx-anonymous.github.io/ 的 CamX 数据集、CamUVA 评测回放与公开源码。
- **核验：** 区分许可裁剪后的 17.1K h 网站数据与未裁剪的 25.85K h 原论文附录统计；核对 LeRobot v3 单 episode 样本与视频同步工具。
- **开源结论：** 数据索引、样本/视频处理工具及回放网页可见；完整训练集、论文全文和 CamUVA 策略权重/训练代码尚未核实。
- **知识页：** [CamX / CamUVA](../wiki/entities/project-camx-camuva.md)（draft，待原文通读）。

## [2026-11-09] ingest | 三项评测基准

- 意图：按一手论文、官方项目页与可运行开源入口，新增 DeliverBench、SelfImprove-Bench、AmbiHTMLBench 三个唯一知识节点并建立到 Agent 评测概念页的双向链接。
- 开源核查：三项主仓均公开；DeliverBench 当前只有三项完整公开案例，SelfImprove-Bench 包含受限第三方依赖，AmbiHTMLBench 的主观原始数据需另行准备。
- 限制：论文全文/附录尚未完成逐节通读，保留 Draft PR 与每项 2/3 健康度；仓库 CI 和端到端复现实验待执行。

## [2026-11-09] ingest | MIIB：多模态信息交互瓶颈，通读论文与补充材料并核验开源状态

- 一手原文：arXiv:2611.07718v1（正文 I–VII 与 3 页 supplementary Appendix A–C）；作者在 arXiv 声明已获 IEEE TPAMI 接收，未核实正式刊出卷期。
- 核心方法：模态专属、联合融合、协同表征经双视图自监督与熵/对齐代理目标共同优化；新增论文方法 Mermaid 流程图。
- 开源状态：2026-11-09 核验 wanglingzaishi/MIIB 公开空仓，无可运行实现；源码运行时序图不适用。
- 知识节点：wiki/entities/paper-miib-multimodal-information-bottleneck.md，与 arXiv:2609.14421 信息论综述实体双向关联。

## [2026-11-09] ingest | arXiv:2610.33026v1 — 通读曼德拉效应多智能体虚假信念传播、持续与缓解论文；归档 540 条合成断言与三拓扑的实验设计，记录搜索污染主通道和定向纠错结果；源码及数据按作者声明尚待发布。

## [2026-11-09] ingest | senlanke 具身运控lab 11.02-11.06 前沿论文动态（人形/四足 30 + Manipulation 23）：新建 27 个独立论文详情节点（逐篇通读核对周报说法），复用 26 篇既有节点，新增两份周报来源归档与技术地图

## [2026-11-08] ingest | sources/papers/open-x-embodiment-arxiv-2310-08864-v9.md — 通读 OXE v9，升级既有 RT-X 节点

- 官方项目主页是 `robotics-transformer-x.github.io`，源码为 `google-deepmind/open_x_embodiment`；复用既有论文实体，避免重复。
- 区分 60 个数据集/22 种机器人本体/1M+ 轨迹与论文实验实际使用的 9 种机械臂混合数据。
- 基于论文 IV–V 和官方 RT-1-X 离线推理示例复核 Mermaid 主流程/源码时序；修正 61% 与 62% 的泛化评测口径。
- 开放范围：数据读取示例和 RT-1-X checkpoint / 推理示例；不把 RT-2-X 55B 全链路训练或真机部署写成开源。

## [2026-11-08] ingest | sources/repos/facefusion.md — 官方 FaceFusion 3.9.2 源码主链与技术文档收录

- 目标：新增 FaceFusion 独立实体；中英双标题、CLI/job/processor 主干与官方源码运行时序图，同时关联已有 Deep-Live-Cam 节点。
- 开源结论：公开可浏览、可安装的 Python 源码；根 LICENSE.md 只有 OpenRAIL-AS 标识，模型和商用权限需逐项确认；无未经验证的性能承诺。
- 主要核对：官方 README、Introduction、Installation、Processors 文档、headless/image/video 工作流、face_swapper/core.py 与软件许可证标识。
- 涉及关键页：wiki/entities/facefusion.md、sources/repos/facefusion.md、sources/sites/facefusion-official.md。

## [2026-11-08] ingest | EmbodiedRSI 假设引导的机器人持续学习

- **意图：** 收录哥伦比亚大学与普林斯顿大学 EmbodiedRSI 一手研究；澄清“机器人自己教自己”的模型/执行框架边界。
- **论文：** arXiv:2610.10498v1（公开 12 页全文已读）；整理 VOI 选择、Hypothesis Graph、Code-Skill 联合试验、PPO 记忆 Manager、仿真与 SO-101 真机结果。
- **可复现性：** 官方项目仓库只开放网站源码，未发现 EmbodiedRSI 可运行训练/部署实现；论文引用但未附的附录 A–I 另列公开材料缺口。
- **知识节点：** [EmbodiedRSI](../wiki/entities/paper-embodiedrsi.md)；从 [RoboDoctor](../wiki/entities/paper-robodoctor.md) 加入站内关联。
- **关键事实：** 冻结基础 VLA；真机零样本对象是仿真演化后的 harness；眼镜精密抓取任务出现回退。

## [2026-11-08] ingest | Vork Agent 原生 3D/VFX 渲染引擎 — 核对官方项目、源码、许可证与性能边界

- 意图：为知识库补充 agent-native GPU 渲染工具，并与 Sand3D / 3D-as-Code 和机器人仿真描述建立对照。
- 一手证据：voyager.so/vork、官方技术解读、voyager-so/vork 的 README、CLI/Shot 源码、Benchmark RESULTS 与 LICENSE。
- 核心判断：Vork 是 source-available、非开放源码许可证；L4 百万鸟 96.942 秒不计 setup/warmup，Blender 耗时为外推数据，不能宣传为 24 倍等画质提速；不是机器人动力学仿真器。
- 输出：新增 wiki/entities/vork.md 及 sites/repos 溯源归档、原文 Mermaid 流程图和基于真实 CLI 的运行时序图，链接至 3D-as-Code 选型页。

## [2026-11-08] ingest | Open Code Review 官方核验与既有节点升级

- **意图：** 收录 Alibaba 官方项目仓库、npm 包 `@alibaba-group/open-code-review` 与 `ocr` CLI，复核现有知识节点，不重复新建实体。
- **开源结论：** `alibaba/open-code-review` 公开核心 Go CLI 与 npm 包装，Apache-2.0；官方支持工作区/分支/commit 评审、`scan`、Delegation Mode、MCP 与 CI 集成。
- **一手通读：** 核对 README、官方快速开始与 CLI 文档，并审阅 `review_cmd.go`、`agent.go`、`selection.go`、`grouping.go` 关键调用链。
- **节点修订：** `wiki/entities/open-code-review.md` 增加 project_id、original 归档、英中双标题，校正分组机制并更新 Mermaid 主流程/源码时序图。
- **范围：** 只改知识源文件，不提交 `catalog.md`、`log.md` 或其他自动生成文件；未实际安装或运行 OCR。

## [2026-11-08] ingest | dreamscale-labs | 云端机器人基础模型推理平台

- **意图：** 收录 “I want to run a model on a robot to do something” 的官方产品与技术实现，区别机器人模型和云端推理服务。
- **一手来源：** Dreamscale 官网、Quick start / Models / Python SDK / SO-101 / YAM 文档，以及 2026-07-24、2026-10-16 两篇官方完整技术文章。
- **开放结论：** CLI/SDK 文档公开；HUD 评测适配代码 MIT 开放；商业平台 serving 后端未被官方仓库完整公开，不将其误标为全部开源。
- **工程关注：** 模型与 embodiment 观测/动作合同、动作块与控制频率、云推理和本地安全层分离；官方展示与独立复现口径分开。
- **输出：** Dreamscale Labs 主节点、网站归档、技术博客归档、HUD 源码审阅、频率解耦交叉引用；包含原文流程图和开源代码运行时序图。
- **验证边界：** 未启动收费推理会话、仿真或实体机器人；以 PR CI 检查页面健康度与 Mermaid 语法。

## [2026-11-08] ingest | Blueprint3D、Pascal Editor、MengTo/Skills 三个独立项目入库

- 为 2D 平面图转 3D 建筑、语义建筑编辑/MCP 与设计 Agent Skills 分别编译项目实体、官方源码归档及双语术语。
- 三页均依据官方 README 绘制 Mermaid 主干图、依据可查源码绘制运行时序图；源代码未在本环境运行。
- 关键复现边界：Blueprint3D 所查版本缺 checkpoint 及 LICENSE；Pascal 本地与托管 MCP 访问隔离；MengTo 的 176 技能是版本快照。

## [2026-11-08] ingest | Sand3D：十万级 3D-as-code 资产与可关节导出

- **意图：** 核验「106,094 件 3D 模型均可由代码修改、可商用」的说法；建立 Sandflow Sand3D 唯一技术实体。
- **一手来源：** Sandflow 在 Hugging Face 的 2026-11-05 完整技术发布稿、官方项目主页、官方 GitHub 源码与五份数据卡。
- **结果：** 归档数目、程序结构、F-score 与许可证，编写 Mermaid 资产处理流程图与基于 `washing_machine.py → sand3d API → assembly.export → urdf/usd writer` 的源码时序图。
- **重要边界：** 库 Apache-2.0；数据 CC BY 4.0 且原资产许可保留。URDF/USD 尚未提供完整动力学（质量、碰撞、驱动），不可等同于已验证的仿真就绪物理资产。
- **收录：** [Sand3D 节点](../wiki/entities/sand3d.md)；未更改 `catalog.md` 或 `log.md`。

## [2026-11-08] ingest | sources/papers/stabilizing_rl_with_llms_arxiv_2512_01374.md — 通读 Qwen MiniRL 论文并关联策略优化

- 通读 arXiv:2512.01374v3 全文 13 页（含附录），收录 MiniRL、IS 校正、clipping、MoE R2/R3 与数学推理实验。
- 纠正误述：本文讨论 LLM 本身的强化学习稳定性，不涉及 LLM 环境反馈校验或机器人奖励塑造。
- 官方复现状态：论文/arXiv 条目未列出可确认的作者官方训练代码入口；不虚构源码运行时序图。
- 关键页面：wiki/entities/paper-stabilizing-rl-with-llms.md；反向关联 wiki/methods/policy-optimization.md。

## [2026-11-08] ingest | arXiv:2601.08237 — 语言化奖励与多智能体协作展望

- 通读 arXiv v1 §1–8 和图 1–3 图注；归档 `sources/papers/end_of_reward_engineering_arxiv_2601_08237.md`，编译双语论文实体并补 Mermaid 机制流程。
- 区分离线 LLM 奖励生成与运行时语言协作；将 EUREKA、CARD、RLVR 既有证据与第 6 节尚未执行的实验设计分开。
- 本文未提供专用可运行源码，源码时序图标为不适用；从 EUREKA 节点添加可追溯互链。

## [2026-11-08] ingest | 深蓝具身君《机器人强化学习最近三年在做什么》：新增综述概念页，并为 Eureka / DrEureka / VLA 泛化实证 / SimpleVLA-RL / 物体中心残差 RL 各建论文节点，VLA-MBPO 节点升级到 3/3，逐篇核对文章说法

## [2026-11-08] ingest | DAWN 对比学习投影头与深度鲁棒性机制复核

- **意图：** 对现有 DAWN 项目条目补齐 Projection Head 的理论动机、正负样本构造及与随机潜状态的关系。
- **一手资料：** arXiv:2609.29092v1 全文、<https://dawn-parkour.github.io/>、<https://github.com/DocyNoah/dawn-parkour> 的世界模型和 runner 关键训练源码。
- **开源结论：** 官方已发布训练/仿真回放；未见独立预训练权重或真机通信部署入口。
- **关键更新：** 论文式 (9) 与实现的 BT×BT 双向 CE 负样本组织差异；对应方法流程图、源码训练时序图与消融数字。
- **知识页：** [DAWN](../wiki/entities/paper-dawn.md)。

## [2026-11-08] ingest | 具身小站《MIT模拟CSP的力控参数整定浅析》：新增 mit-mode-csp-emulation-tuning 方法页，公式自洽核对并标出与既有整定页的顺序差异

## [2026-11-08] ingest | Deep-Live-Cam — 单图实时换脸源码、官方版本与许可核验

- 意图：将 Deep-Live-Cam 作为视觉/数字人合成工具纳入单一 wiki 实体，附真实 Live 调用链与 Mermaid 图。
- 一手来源：GitHub README 和主分支摄像头、换脸、后处理源码；官网首页与官方 Releases。
- 开源结论：Python / ONNX Runtime 主分支公开、AGPL-3.0；官方 Ultimate 版本另有订阅制功能，模型授权不等于源码授权。
- 事实校正：2026-11-08 GitHub API 为 97,780 Stars；GitHub main 直接输出 Qt 预览，OBS 可窗口采集；官方 Release 宣布虚拟摄像头但不能混同开源 main 的已验证功能。
- 入库：`sources/repos/deep-live-cam.md`、`sources/sites/deep-live-cam-official.md`、`wiki/entities/deep-live-cam.md`，并从 ARGUS 鉴伪页面建立反向关联。

## [2026-11-08] ingest | FlexGlue 现有实体补充 COLMAP ONNX 官方集成

- 去重：沿用已合并 PR #3418 建立的 `paper-flexglue`，不新增项目节点。
- 核对一手资料：arXiv:2610.32976v1、cvg/FlexGlue 推理源码、COLMAP 官方 Features 文档、`src/colmap/feature/flexglue.{h,cc}`。
- 补充 COLMAP ONNX 描述器与匹配器的 C++ 源码运行时序图、构建条件、关键参数与复现边界。
- 修正 PyTorch 默认关闭与 COLMAP 默认开启共视过滤的差异；COLMAP 官方文档的 35% 早停实验仅适用于指定 ETH3D 配置。
- 原论文全文及定性图尚未完成逐段逐图核查；来源标为未完成，PR 为草稿；未在当前环境运行 `make ci-preflight` 或执行模型。

## [2026-11-08] ingest | Zane Hub #386《人形机器人的机械臂有哪几种构型》：新增 humanoid-arm-configuration 概念页，核对宇树 G1 / 傅利叶 GR-2 官方规格

## [2026-11-08] ingest | 视觉三维一手研究资源归档

- **目的：** 用户给出十张课程目录，提取真正的原始论文、官方项目、源码和技术文档，明确排除 3D视觉工坊自身课程。
- **去重：** 原始链接 90 条；按 63 个主题/项目组归并；已存在核心节点（vins-fusion, orb-slam3, lio-sam, 3dgs）不另建重复 sources 档案。
- **本次变更：** 原始清单 + 新增 36 份源码归档、31 份论文归档和 12 份文档/项目归档。
- **原文状态：** 仅完成 URL 来源身份和部分 README 核对，大量论文全文/实验/局限/代码入口未完成；不标记完成或伪造 Mermaid。
- **PR：** https://github.com/ImChong/Robotics_Notebooks/pull/3497（草稿）

## [2026-11-08] ingest | 深读 NVIDIA cuRoboV2-Fast 论文与源码并修正性能对比口径

- 复用既有 arXiv:2611.06913 节点，不重复建项目；论文、官网、官方代码三层一手归档复核。
- 核验 RTX 5090/3kg 全链路规划 4.43 ms、14.7×，Jetson 25.99 ms，YAM 真机周期 5.93 s/缩短 34.6%；明确规划时延不等于真实周期。
- 补 B-spline、GPU BiRRT、TimeOpt 原理、项目 Mermaid 流程图和基于官方 Python/TimeOpt 入口的 Mermaid 时序图。
- 官方 NVlabs/curobo 已开源（Apache-2.0）；仅静态读码，未本地复现性能。

## [2026-11-08] ingest | 视觉感知与三维重建一手研究入口归档

- 去重保存 90 条外部一手链接，归入 63 个项目/方法身份组；未新增重复 wiki 实体。
- 新增 59 份来源初编，复用 4 份既有来源记录；补一张跨主题研究地图。
- 资料仍需逐篇通读，项目实体 Mermaid 流程及源码真实时序尚未全部完成，PR 保持 draft。
- 注意 OED 分类纠错、FeatDepth 作者代码身份、GaussianMesh 中文题名对应待核。

- [总表](../sources/sites/vision3d_primary_sources_20261108.md)
- [研究地图](../wiki/overview/vision-3d-perception-reconstruction.md)

## [2026-11-07] structural | roadmap/depth-*.md — 30 条纵深路线精简标题为「中文（English）」（去掉「路线（纵深）：如果目标是」前缀与流程链），长摘要改为首屏导读三要点（为谁 / 路径 / 纵深路线）

## [2026-11-07] ingest | OpenRewrite 官方源码与文档：LST / Recipe / Visitor / 调度器

- 意图：将自动化源码重构框架 OpenRewrite 收录到机器人软件工程知识图，提供可核对的源代码执行路径。
- 一手资料：openrewrite/rewrite 官方 README 与关键源码、docs.openrewrite.org 原始技术文档；源码快照 08560af3c93b7a87d1cd798a97c1b212e303b16e。
- 结论：核心 Apache-2.0 与部分 Source Available/商业配方应区分；RecipeScheduler 按 scan / generate / edit 周期处理源码，Wiki 附主 Mermaid flowchart 与非 RPC 源码 sequenceDiagram。
- 关键页：[OpenRewrite](../wiki/entities/openrewrite.md)；未运行重构示例或整库验证。

## [2026-11-07] ingest | sources/papers/robodoctor_arxiv_2610_35604.md — RoboDoctor 原文通读、保留抓握的局部修正与重复节点合并

- 意图：根据 <https://robodoctor-rsi.github.io/> 对照论文 Figure 4(b) 的瓶口/杯口偏移，一手通读后更新 RoboDoctor 的**单一论文/项目实体**，补 Mermaid 项目流程与已核实代码时序。
- 原文：<https://arxiv.org/html/2610.35604v1>，2026-10-26 v1；代码 <https://github.com/THUSI-Lab/RoboDoctor>（核对 main `e3ba0ea`）。
- 实质：保留稳定抓握，Doctor 横向一步修正，WAM 后续倾倒；局部对齐与任务成功分别核验。RoboDojo-Sim 54 项，Warmup 49.74→Refinement 57.10；但跨回合经验增益未经受控隔离。
- 开源：正式 Python 运行时、入口和测试已公开；模型权重与 RoboDojo 仿真环境独立获取。删除早期重复 wiki 节点并登记旧页面别名；未复制网页/论文原文，未触及 catalog.md/log.md。

## [2026-11-07] ingest | sources/papers/behavior_spatial_arxiv_2610_34051.md — BEHAVIOR-Spatial 三层空间诊断基准入库

- 通读 arXiv:2610.34051v2 原文及附录；按 Understand（VQA）/ Ground（IR）/ Act（Action）编译单一 Wiki 实体。
- 核实官方评测仓库、HF 数据和运行协议：源码包含 VQA/IR 打分、OmniGibson rollout harness，不含论文 VLA 的训练源码与权重。
- 完成官方评测代码时序图与论文项目流程图；从 Manipulation 任务页建立入链，避免孤儿节点。
- 主要诊断：held-out frozen-VLM soft 41.6%，prompt-probe soft 16.1%，wrong-target 70.0%；跨切片指标不可直接解释为因果降幅。

## [2026-11-07] ingest | Recova（arXiv:2610.01178）论文与项目主页入库

- 通读论文 v1 的方法、实验、附录 A–E，并对照作者项目页与 NVIDIA 项目镜像。
- 新增 `sources/papers/recova_arxiv_2610_01178.md`、`sources/sites/recova.md` 与 `wiki/entities/paper-recova.md`。
- 方法图包含数字孪生、双策略、VLM 失败监控与 DAgger 人工接管分流；真机四任务均值 23.8% → 77.5% → 87.5%。
- 官方网页展示恢复代码片段，但未见公开的完整训练/部署仓库，故不伪造源码运行时序图。
- 在 `wiki/tasks/manipulation.md` 增加相关研究入口。

## [2026-11-07] structural | media/site-demo.gif — 按最新图谱重录 README 演示 GIF（7400 节点），修复节点过小时悬停 / 点击两步被跳过

- **触发：** 用户要求更新首页 GIF
- **脚本：** [`scripts/record_readme_demo.cjs`](scripts/record_readme_demo.cjs)（88 frames / 1.45 MB；图谱 **7400** 节点 / **61087** 边）
- **修复：** 选悬停 / 点击节点不再要求直径 ≥ 7 / 8px（7400 节点适配全屏后最大约 5px，两步原本被静默跳过）；只悬停视口偏上的节点，浮窗不被顶部工具栏遮挡
- **流程：** `make export graph` → `docs/` 本地 `http.server 8765` → 重录并写回 `media/site-demo.gif`
- **引用：** [`README.md`](README.md)「在线演示」仍指向 `media/site-demo.gif`

## [2026-11-07] ingest | OpenRoboKit 三套工具

- 意图：区分 RoboKit 并行可微优化、RetargetingKit 人体动作映射与 GraspKit 抓取学习，并建立交叉引用、原文归档、源码运行时序。
- 代码开放：三个官方 GitHub 仓库均已公开，具有实际可运行入口；不等同于本地成功复现或第三方整机适配认证。
- 关键页：wiki/overview/openrobokit-toolkit.md；wiki/entities/robokit-openrobokit.md；wiki/entities/retargetingkit.md；wiki/entities/graspkit.md。
- 阻塞：OpenReview 论文全文受验证阻碍，官网正文不可直接读取；相关页面保持 draft。

## [2026-11-07] ingest | Meta Astryx — 开源 React 设计系统与 Agent CLI

- 意图：将 Meta Astryx 收录为独立工程工具节点，区别于机器人运动控制/强化学习框架。
- 原文：阅读官方根 README、Core/CLI 说明及 Theme、Button、CLI init 核心源码，并以提交 SHA 固定技术依据。
- 开源状态：组件、主题与 CLI 公开；MIT；官网与 README 组件数量口径不同，按来源分述。
- 写回：wiki/entities/astryx.md，关联 react-bits.md；归档 sources/repos/astryx.md 与 sources/sites/astryx.md。
- 图表：补真实架构数据流和 CLI init 源码时序图；无运行时测试断言。

## [2026-11-07] ingest | sources/papers/jitrl_arxiv_2601_18510.md — JitRL（arXiv:2601.18510）免梯度测试时经验检索 + logit 修正；新增 wiki/entities/paper-jitrl-just-in-time-rl.md，官方代码归档 sources/repos/jitrl.md；附 Table 2/13 骨架差异说明；Bilibili 解读未能获取

## [2026-11-07] ingest | Mechtool 与关联页健康度补读：螺纹文章全文含图、公差仿真 / 轴承 / 膝谐波 / 模态四篇 Zane Hub 文章重读，Mechtool 站点部分读完

## [2026-11-07] ingest | Mechtool 在线机械设计工具站 + 紧固件全接触《常用螺纹基础知识》：新增 mechtool 实体与 screw-thread-basics 概念页，复核公式与表值

## [2026-11-07] ingest | 健康度补强：physical-rsi 两页重读原文并更新（项目页 2026-10-08 口径、代码已开源）、研究地图补阅读骨架；pylabrobot 文档站补读 machine-agnostic 部分，仍未读完

## [2026-11-07] ingest | PyLabRobot（文档/仓库/Device 论文/机器清单/可视化器）与 Google 自主湿实验三篇论文及博客：各建独立节点并互链；PyLabRobot 通读未完成（Device 正式版 403、文档站大部分页面未读），保持 draft

## [2026-11-07] ingest | Scenario skills 与 Scenario for Blender：按实读内容校正结构数字、验证声明与机器人关联，通读范围如实标注（均未完成）

## [2026-11-07] ingest | scenario-labs/skills（Scenario Agent Skills）：新增 scenario-labs-skills 实体与来源归档

## [2026-11-07] ingest | Anthropic《The components of agent memory》与 Claude Cookbook《Dreaming with a dynamic workflow》：新建 agent 记忆与 dreaming 概念页和 cookbook 节点，核对 sleep-time compute 引用与仓库（MIT），读完页面与 notebook 全部说明/关键代码，未运行代码

## [2026-11-07] ingest | 通读 Hi Robot 原文与附录，复用既有节点，纠正高层回应流向和指标口径，补原文溯源与开放状态核查。

## [2026-11-07] ingest | 通读 SmellDiffusion v2，升级既有节点，核对源修正、规划与语言评测及代码访问边界

## [2026-11-07] ingest | 通读触觉多模态融合综述 2605.17336v1，整理数据、融合、评测边界；核实官方仓库为文献索引，无自有运行实现。

## [2026-11-07] ingest | sources/papers/tampagent_arxiv_2611_03584.md — 通读正文与附录 A–H，升级既有 TAMPAgent 节点，补混合信念流程、评测边界与 Code soon 状态

## [2026-11-07] ingest | 完成多模态信息论综述 v1 正文核对，补全原始归档与 GMIL 实体、流程图及适用边界；未发现本文官方可运行实现。

## [2026-11-07] ingest | 核对 XMimic 论文全文与 JAX 多卡训练源码，区分同名项目并澄清 54 秒、3.5 倍和未证实的 85 倍口径

## [2026-11-07] ingest | HachimoDock — 核对软件源码、硬件物料与150元参考成本，补充流程和固件时序，记录许可冲突与验证边界

## [2026-11-07] ingest | 通读 VLA-Tug 与 Latent RL Priors，补充故障预警和冻结控制先验节点、论文流程及 VLA-Tug 源码时序；核实仿真数据已开放与真机/待发布边界。

## [2026-11-07] ingest | Zane Hub 第385篇《Isaac Sim 和 MuJoCo 能取代 Adams 吗？》：新建三类物理问题选型对比页，一手核对 MuJoCo 3.17.0、Newton 1.0、Isaac Sim 许可/MCP、Cadence 收购（Isaac Sim 6.0 日期来源不一致且最新已 6.2）

## [2026-11-07] ingest | Ctrl-F：通读论文与项目页，归档三维力接口、反向力训练及G1增载实验；官方代码待发布

## [2026-11-06] lint | 全量 lint：清零 10 条信息型预警（execute/TensorRT 停用词、SCvx 选型落地、两篇论文补对比段、ITW-Ego Plus 数据速查、4 处陈旧措辞加日期限定）

## [2026-11-07] ingest | RoboScope Kit：升级既有实体，通读论文与附录、核对官方源码，补双图及25.04倍与同硬件6.88倍口径

## [2026-11-07] ingest | sources/videos/stanford-hai-discovery-loop-2026.md — 通读官方完整字幕，归档闭幕对谈与议程，区分科研闭环目标与已验证结果；未列运行代码，补流程图并关联科研自动化。

## [2026-11-06] ingest | wiki/entities/gamma-robotics.md — 公司路线新增伽马智能（Gamma Robotics）：TeleAI 孵化，6 个节点（NEXUS / TTCO / GR-BC / KODA / 成立与 GBot-W·GData / LocoManiLab）；同步首页、对照矩阵、开放程度与来源索引

## [2026-11-06] ingest | 复核 KODA 论文全文与官方源码，更新既有节点；厘清 Robot-OOD、人类示范覆盖和部分开源边界

## [2026-11-06] ingest | 通读 π₀ 官方全文，补官方 OpenPI 服务时序，纠正流匹配目标符号与评测口径

## [2026-11-06] ingest | sources/sites/itw-ego-plus.md — 收录真实环境第一视角与全身运动数据，许可和数据细节待核验

## [2026-11-06] ingest | roadmap/depth-rocket-landing.md — 新增火箭回收控制纵深路线（Stage 0–6）；补入 Blackmore 2010、Szmuk 2018×2、Malyuta 教程、Gaudet RL、Klumpp Apollo、NASA CR-820 等一手资料与 3 个 wiki 页（动力下降制导 / 无损凸化 / 序列凸化）；Klumpp 正文与 Açıkmeşe&Ploen 2007 原文未取得

## [2026-11-06] lint | 清零 16 条信息型预警：7 个评测页补评测基准枢纽回链；MAPO / MiTA / VFlash 补对比区块、VFlash 补 venue、对比学习人形页拆出实验与评测；新建 concepts/supervised-fine-tuning.md；lint 豁免 env（Gymnasium 变量）/ v1（arXiv 版本号）与运行时「最新画面」并补测试

## [2026-11-06] lint | 修复 6 个陈旧页面：physical-rsi-research-map 补 Compounding Physical RSI 与配套论文 arXiv:2610.18842；variational-automation / paper-gap-graph-as-policy 补 VABAR 基准；paper-agentic-real2sim 补 HomeBody 交叉链接；paper-gpt-policy / AMO 核对 HomeBody 开源状态更新后无需改事实

## [2026-11-06] structural | roadmap/depth-pcb-design.md — 新增 PCB 设计纵深路线（Stage 0 电路零基础 → Stage 7 EMC/可靠性/量产），注册到路线总览、README、index、首页按钮、depth-filters 与 hardware 主题

## [2026-11-06] ingest | 深蓝学院《在宇树 G1 上实战 BeyondMimic，31 个动作一个策略》：新建视频到 G1 舞蹈的 GVHMR→GMR→BeyondMimic 实操 Query，四个官方仓库静态核对（-s 是 static_cam、GMR 写 pickle、BeyondMimic 官方库已退役、教程混用两套 csv_to_npz）

## [2026-11-06] structural | scripts/original_reading.py — 原文已读完改为结构化判据：wiki frontmatter original + sources 归档「通读：已完成|未完成」，lint 阻塞校验；回填 32 份归档与 25 个 wiki 页

## [2026-11-06] structural | wiki/ — 统一 frontmatter status 为 stub / draft / complete（200 页：planned→stub，drafting/in-progress/preview→draft，stable/active→complete），lint 新增取值门禁

## [2026-11-06] structural | scripts/generate_link_graph.py — 图谱健康度改用可自动检查的 ingest 信号：元数据 + 阅读骨架 + sources 核对范围记录（原文已读完）

## [2026-11-06] structural | scripts/generate_link_graph.py — 图谱健康度按 ingest 完成度封顶（stub/planned ≤1，draft 类 ≤2），图例同步

## [2026-11-06] ingest | 新机器视觉《张正友标定、九点标定、手眼标定到底怎么选？》：识别为大凡光学原文的浓缩转载（经3D视觉工坊），新建转载归档并把精度链/布点验证/复校要点补进相机标定三层概念页，不新建重复节点

## [2026-11-06] ingest | 具身智能小站 2026-11-06《只在虚拟房间练习，人形机器人走进陌生房间能做什么？》20 篇逐篇建独立节点（新建 16 / 复用 4），Cosmos 交互世界仿真技术报告补 arXiv 2611.06627，公众号称 Open-HumanScale 的论文 arXiv 题名为 Open-HumanWAM

## [2026-11-06] ingest | sources/sites/liber-0.md — 核对 Liber-0 官方博客与实验口径

## [2026-11-06] ingest | sources/repos/stanford-tml-homebody.md — 更新 HomeBody 代码开放状态与仿真运行入口

## [2026-11-06] ingest | paper-dynasolver — 补充论文实验、局限与项目流程图

## [2026-11-05] ingest | sources/papers/vflash.md — 收录 VFlash 视觉图元解码与实验，核查代码链接

## [2026-11-06] ingest | 七项机器人资料 ingest：HALO、VABAR、Compounding Physical RSI、A³-VLA、Soccerbot 五篇论文全文通读并建独立节点；Cosmos 3 博文补全既有节点（更正三类/仅AgiBot说法）；智元 GO-3 新闻稿三榜核对（仅 RoboTwin 完整成立）

## [2026-11-05] ingest | 补全 Proactive AI for Superintelligent Agents（203 页综述）：读摘要/概念框架/六项能力/具身章节/跨行业趋势/治理，核对官方仓库（综述配套资源，无智能体实现，未运行其脚本），建唯一 wiki 实体、项目页与仓库归档，含流程图与 papers.py 静态时序图

## [2026-11-02] ingest | sources/papers/scaffoldforge.md — 记录论文线索与全文核验阻塞

- 全文当前无法获取，论文实体和流程图待通读后补充；官方代码状态尚未核实。

## [2026-11-05] ingest | sources/papers/raven_active_slam_arxiv_2610_37111.md — 收录无人机主动 SLAM，源码待发布，原文复核继续

## [2026-11-05] ingest | sources/papers/global_style_transfer_arxiv_2608_11546.md — 收录 GST 风格迁移与评测，作者页面未公开实现

## [2026-11-05] ingest | sources/papers/yolo27-alphaxiv-overview.md — 收录 YOLO27 预发布综述，记录官方预览差异与待核查项

## [2026-11-05] ingest | sources/papers/gradsplat_2610_38951.md — 收录梯度细化三维高斯重建，公开推理与权重

## [2026-11-05] ingest | sources/repos/pixelfx.md — 收录像素特效库、技能及渲染流程

## [2026-11-05] ingest | 具身智能小站 2026-11-05《人能稳稳提起的罐子，换一双机器手怎么提？》43 篇逐篇建独立详情节点（新建 28 / 复用 15），arXiv 标题日期逐篇核对，开源状态逐项核查

## [2026-11-05] structural | docs/main.js, docs/style.css — 路线页（主路线 + 纵深路线）知识地图改为学习路线图样式（左侧阶段栏 + 单阶段小树 + 前置 / 通往标签，全局总览改为各阶段小树自上而下排开），参照 Robot_Learning_Paper_Notebooks 首页推荐学习路线图

## [2026-11-05] ingest | sources/blogs/alex_where_physical_ai_is_heading_2026-11-05.md — 整理 Physical AI 仿真、形态与部署观点

## [2026-11-05] ingest | Zane Hub 第383篇《现在人形关节模组电机的驱控算法框架是什么？》：新建人形关节驱控三层框架概念页，核对 MIT Cheetah / Berkeley Humanoid 数字（电流环 400 Hz 无依据），回链阻抗控制页

## [2026-11-05] ingest | sources/repos/lerobot.md — 固定版本核对 LeRobot README 模型清单，模型独立详情与原文源码核查待完成

## [2026-11-05] ingest | LeRobot README 32 个模型逐个核对一手论文与固定提交源码：新建 8 个节点（VQ-BeT/Multitask DiT/TDMPC/GR00T N1.7/XVLA/EO-1/SARM/Robometer 等），其余补流程图与源码运行时序图并纠正旧页差异

## [2026-11-05] ingest | sources/repos/tencent-hy4-preview.md — 整理 Hy4 预览版架构、微调源码与正式版待核验边界

## [2026-11-05] ingest | 具身智能研究室《这三年，机器人训练越来越快，数据重定向能不能借通用运控再往前走一步？》：16 个方法逐个核对均已有独立节点，补全 7 个并新建概览页，更正 GMR 论文归属与 FRDV 代码状态

## [2026-11-05] ingest | sources/repos/mika.md — 收录 Android 手机智能体及其源码调用路径

## [2026-11-05] ingest | sources/repos/frax.md — 收录开源 JAX 运动学动力学库及人形重定向实例

## [2026-11-05] ingest | sources/repos/tencent-octop.md — 收录自托管多用户多智能体平台及源码启动流程

## [2026-11-04] ingest | 新机器视觉《2026年了，主流具身智能算法有哪些？》：20 个算法逐个回一手资料核对（新建 3 / 复用 15 / 无法定位 2），指出 Octo、OpenVLA 数字与 README 不一致

## [2026-11-04] ingest | 大凡光学《一文看懂三种标定原理：张正友、九点、手眼标定全解析》：新建相机标定三层概念页，核对 Zhang 2000 一手摘要，回链手眼标定页（无论文/项目清单）

## [2026-11-05] ingest | sources/papers/tacclaw_infinity_arxiv_2610_20320.md — 补充论文全文、实验结果与源码调用，确认部分开放

## [2026-11-04] ingest | 深蓝AI《彻底搞懂RRT与RRT*》：新建 RRT / RRT* / RRT-Connect / Informed RRT* 四个方法节点（算法教程，无项目清单）

## [2026-11-04] ingest | 具身智能小站 2026-11-04《机器人做错了，奖励模型为什么还在加分？》57 篇逐篇建独立详情节点（新建 54 / 复用 3，保留库内已有 6 篇来源笔记）

## [2026-11-04] ingest | sources/papers/hug_arxiv_2611_01659.md — 收录 HuG 人形全身抓取；项目页未能访问，开放状态待核查

## [2026-11-04] ingest | sources/repos/agent-autoloop.md — 收录命令行智能体事件调度与源码运行路径，协议复核待完成

## [2026-11-04] ingest | 收录 MAPO 和 VLALagBench 论文草稿，全文及开源状态待核查

## [2026-11-04] ingest | sources/papers/visualforce_arxiv_2610_04741.md — 收录视觉预测力与开源实现，区分论文和代码反馈路径

## [2026-11-04] ingest | sources/repos/vlx-flow.md — 收录流式视频理解与双层记忆，模型实现和权重待发布

## [2026-11-04] ingest | sources/papers/nablamimic-2610-41654.md — 补充论文机制、实验边界与训练源码调用链

## [2026-11-03] ingest | Qt历险记《C/C++ 运动控制开源库分类整理》：14 个项目逐个回一手资料核对（新建 7 / 复用 7），标出许可与实时性等与文章不一致处

## [2026-11-03] ingest | FAITH 可行性感知安全过滤 RL

- 通读 arXiv v1，归档论文与方法，区分仿真量化结果和真机定性演示。
- 未发现可运行官方代码；记录理论假设及安全保证边界。

## [2026-11-03] ingest | sources/papers/diffdreamer_arxiv_2610_31617.md — 收录世界模型与可微仿真耦合四旋翼控制，官方实现待核实

## [2026-11-03] ingest | sources/papers/policy_coverage_reliability_arxiv_2611_01565.md — 收录策略覆盖度与可靠性；代码链接未开放，附录待通读

## [2026-11-03] ingest | sources/papers/vista_arxiv_2610_35051.md — 收录主动探索与 harness 进化，记录项目页访问限制

## [2026-11-03] ingest | sources/papers/uni_robot_agent_arxiv_2611_01560.md — 收录开放模型机器人智能体，原文及项目页面待完成核查

## [2026-11-03] ingest | 具身智能小站 2026-11-03《机器人不仅要完成任务，还要知道哪里出了错》49 篇逐篇建独立详情节点（新建 44 / 复用 5）

## [2026-11-03] ingest | sources/repos/sts32xx-firmware.md — 收录伺服固件控制流程、源码路径与演示边界

## [2026-11-03] ingest | Zane Hub《目前灵巧手行业的核心企业，它们的优势体现在哪些方面？》：新建综述概念页 + 8 个企业/产品独立节点，复用 4 个（企业数据为作者表述未核实）

## [2026-11-03] ingest | NablaEngine 与 Movens-Zero 一手资料归档；全文及源码分析待完成

## [2026-11-03] ingest | sources/papers/s4vy_arxiv_2609_36875.md — 收录 S4VY 4D 实例分割及官方实现

## [2026-11-03] ingest | sources/papers/gpt_6_astra_embodied_intelligence_arxiv_2610_22471.md — 更新报告与源码开放状态，补充评测协议及真机结果草稿

## [2026-11-02] ingest | sources/papers/care_arxiv_2602_03473.md — 收录 CaRE 双层路由持续学习及官方代码数据

## [2026-11-02] ingest | sources/sites/moss-api-platform.md — 收录模思开放平台接口与开源边界

## [2026-11-02] ingest | Khushi X Article《From RT1 to MolMoAct2: A brief history of VLAs》：10 个模型各一个唯一节点（新建 SmolVLA、MolmoAct，复用 8），含时间线地图

## [2026-11-02] ingest | FACT EgoForce：核对论文全文与项目页，补充流程图及人类力标签边界；代码和数据待发布

## [2026-11-02] ingest | sources/sites/roboatom.md — 补充 RoboAtom 官方发布入口和已有论文节点，待完成全文核对

## [2026-11-01] structural | roadmap 巡检：硬件设计/力矩电机/RL 运动控制三条纵深补入 11-01 新增知识节点链接

## [2026-11-02] ingest | sources/repos/unclebob-ub-mode.md — 收录编码代理技能及质量工具边界

- 已核对 README 与 SKILL.md；配套工具分属独立仓库。

## [2026-11-02] ingest | 智生于形《从开源仓库到真机差几步：人形机器人复现门槛与 Sim2Real 缺口》：新建复现门禁概念页（工程经验综述，无项目清单）

## [2026-11-02] ingest | 算法工程师的学习日志《从 1/4 车模型到最优控制器：MWORKS 主动悬架建模与参数优化》：新建主动悬架状态反馈与约束优化概念页（单作者实操，无项目清单）

## [2026-11-02] ingest | senlanke 具身运控lab《10.26-10.30前沿论文动态》Manipulation 57 篇逐篇建独立详情节点（新建 31 / 复用 26）

## [2026-11-02] ingest | sources/papers/human_superior_colliculus_predictive_7t_2026.md — 归档上丘感觉预测论文与公开分析代码，全文待核读

## [2026-11-02] ingest | sources/papers/any3r_arxiv_2610_36150.md — 收录 Any3R 论文、项目与推理源码，全文与附录待复核

## [2026-11-02] ingest | senlanke 具身运控lab《10.26-10.30前沿论文动态》人形/四足 33 篇逐篇建独立详情节点（新建 23 / 复用 10）

## [2026-11-02] ingest | GitHubStore《19款能自己造的开源人形机器人》：19 个项目逐项目建独立节点（新建 13 / 复用 6），含 README 核对与归类存疑标注

## [2026-11-02] ingest | GRAFT 地形残差适配

- 通读论文 v1，记录冻结跟踪器、下肢残差、蒸馏、评测与局限。
- 项目页未发现算法代码或权重入口；待后续核实开放状态。

## [2026-11-01] lint | health-check — 全量 lint 清零：DONIC/Spotter 陈旧页同步源核查进度、SeeR-VLA 补「与其他工作对比」、7 评测基准页 + 3 感知页 + 1 FOC 页补枢纽回链、6 篇非感知论文修正误标 perception tag、none/VGGT 加入缺页候选豁免

## [2026-11-01] ingest | 古月居转载《四足机器人开源项目深度解析》：36 个 GitHub 项目逐项目建独立节点（新建 24 / 复用 12 个节点），含 README 核对

## [2026-11-01] ingest | Zane Hub 公众号《灵巧手负载与核心指标》：新建 dexterous-hand-payload-core-metrics 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《机器人关节方案选型》：新建 robot-joint-scheme-selection 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《关节模组减速器的难度拆解》：新建 joint-module-reducer-difficulty 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《关节模组电磁隔离》：新建 joint-module-electromagnetic-isolation 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《关节模组：额定电流小于负载电流的后果》：新建 joint-motor-rated-current-overload 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《关节模组空载：速度环与力矩环的输出扭矩区别》：新建 joint-module-no-load-velocity-vs-torque-loop 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《关节模组轴的径向热膨胀校核》：新建 joint-module-shaft-thermal-expansion 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub 公众号《机器人结构公差仿真工具链》：新建 structure-tolerance-simulation-toolchain 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | Zane Hub《人形机器人结构设计工程师需要懂哪些跨专业知识？》：新建跨专业知识地图（无论文/项目清单，不做逐项目节点）

## [2026-11-01] ingest | sources/sites/qiayuan-liao-homepage.md — 收录个人主页与相关人形控制研究和开源入口

## [2026-11-01] ingest | Zane Hub 公众号《人形机器人线束类型与防护》：新建 humanoid-wire-harness-types-protection 概念页（工程经验综述，无论文/项目清单）

## [2026-11-01] ingest | 深蓝具身智能《四年十篇顶会Best Paper，谁在持续霸榜？》：正文 9 篇 CV 三大会 Best Paper 逐篇建独立详情节点（新建 7 / 复用 2）

## [2026-11-01] ingest | 具身智能小站 2026-11-01《模型还在思考，目标已经移动》56 篇逐篇建独立详情节点（新建 43 / 复用 13）

## [2026-11-01] ingest | sources/blogs/videodb_how_a_robot_remembers_2026-10-27.md — 收录外部视频记忆架构并区分 SDK 与服务端开放范围

## [2026-11-01] ingest | sources/repos/semi-design.md — 收录 React 组件库及设计系统，待补完整技术文档核对
