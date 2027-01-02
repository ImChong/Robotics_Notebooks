# 视觉-语言-动作模型（VLA）

**首屏导读**：

- **为谁**：想让机器人听懂指令干活的人。
- **路径**：Stage 0–5 · 具身模型全景 → 模仿学习基座 → VLA 主线（RT → OpenVLA → π0）→ 数据与 Scaling → 部署整合 → 进阶方向。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与 [BFM 纵深](depth-bfm.md)构成"任务级语义 / 身体级协调"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　准备图像、指令和对时的动作示范。先读[行为克隆](../wiki/methods/behavior-cloning.md)，解释同一幅画面下换目标词会改变哪些动作维度。
- **任务选读**　先用 CPU 做[动作往返](#lab-d32)（T2）。用正负单轴和夹爪开合排查单位、符号与归一化，任一维超差先查接口。通过后再微调，部署时读 Stage 4。
- **研究复现**　对照 [OpenVLA](../wiki/entities/paper-openvla.md) 的离散动作与 [π₀](../wiki/entities/paper-pi0.md) 的连续动作块。固定视觉语言骨干、示范量、训练步数和推理时限，仅换解码方案，精细放置误差能否下降？
- **带回主线**　将逐维误差与指令换色后的选物记录交给 [M10](motion-control.md#module-m10)，分别报告编解码与闭环结果。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>VLM/VLN/VLA/BFM 分类学</em>"]
  S1["<b>Stage 1</b><br/>策略基座<br/><em>BC / ACT / Diffusion Policy</em>"]
  S2["<b>Stage 2</b><br/>VLA 主线<br/><em>RT 系列 → OpenVLA → π0</em>"]
  S3["<b>Stage 3</b><br/>数据与 Scaling<br/><em>跨本体 / 人类视频 / WAM</em>"]
  S4["<b>Stage 4</b><br/>部署与整合<br/><em>推理延迟 / 编排 / 分层接口</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>RL 微调 / 世界模型 / 评测</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5

  classDef stage fill:#142a3a,stroke:#f1c40f,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是有深度学习基础、想让机器人"看图、听指令、出动作"的人——主战场是操作（manipulation）任务
- VLA 解决 **任务级语义**：把 VLM 的跨模态理解接到机器人动作上；它不负责人形全身协调，那是 [BFM 纵深](depth-bfm.md) 的主题
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线是主路线 L5（RL 与模仿学习）之后偏"学习侧"的进阶方向，Stage 0–1 与 [模仿学习纵深](depth-imitation-learning.md) 的策略基座高度重叠
- 如果目标是"让机械臂听话干活"，走完 Stage 3 即可上手工程；Stage 4–5 面向部署与研究前沿
- 如果目标是人形全身控制或"高层 VLA + 低层 BFM"整机栈，读完 Stage 2 后切到 [BFM 纵深](depth-bfm.md)

---

## Stage 0 具身基础模型全景与前置

**先把缩写地图铺开：VLM / VLN / VLA / WAM / BFM 各管一段，混着读论文只会越读越乱。**

### 前置知识
- Python + PyTorch 熟练
- 理解 Transformer / attention（参考 [Transformer](../wiki/concepts/transformer.md)）
- 对 LLM / VLM 有使用级直觉（知道 CLIP、LLaVA 大概是什么）

### 核心问题
- VLM / VLN / VLA / 世界模型这些缩写各自指什么、边界在哪
- 什么是 foundation policy，它和"单任务策略"的本质区别是什么
- VLA 与 BFM 在机器人栈里各自解决哪一层的问题、为什么常常要叠加而不是二选一

### 推荐做什么
- 按分类学页给五类模型各找一个代表工作，写一页纸对照表
- 用 [LeRobot](../wiki/entities/lerobot.md) 跑通一个现成策略的推理 demo（只推理、不训练）

### 推荐读什么
- [VLM / VLN / VLA / VLX / 世界模型分类学](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)
- [VLA 全生命周期综述（2611.18372）](../wiki/entities/paper-vla-lifecycle-survey-2611-18372.md) — Stage 0 先用模型四轴、训练两轴、部署一轴统一选型语言，并核对成功率、鲁棒性与硬件时延口径。
- [VLA 具身综述（2405.14093v8 / TNNLS 2026）](../wiki/entities/paper-vla-survey-embodied.md) — 将 VLA 研究拆为组件、低层控制策略与高层任务规划器三线（786 篇参考文献、表 I–VIII），适合作为总目录入口。
- [Foundation Policy](../wiki/concepts/foundation-policy.md) — VLA 的母概念页
- [具身基础模型纵深](../wiki/overview/hub-embodied-foundation-model.md)
- [Query：具身大模型家族分类学闭环](../wiki/queries/embodied-fm-taxonomy-loop.md)
- [ICLR 2027 机器人 VLA/WAM 研究现状](../wiki/overview/iclr-2027-robot-vla-wam-state.md) — 基于 1,162 篇投稿与公开技术报告梳理 VLA/WAM 研究脉络与实测榜单走势
- [从 VLM 到 VLA：机器人控制的动作表征（教程）](../wiki/entities/blog-srinivasan-from-vlms-to-vlas.md) — 用 CPU 小实验直观拆解连续动作表征、动作分块、推理等待与评测样本量
- [LLMs-from-scratch（Raschka）](../wiki/entities/llms-from-scratch-raschka.md) — **可选前置**：Transformer/GPT 从零实现；配套 [YouTube 播放列表](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)
- [Andrej Karpathy 的 LLM 教程](../wiki/entities/andrej-karpathy.md) — **可选前置**。技术轨读 [Zero to Hero 播放列表](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) 与 [配套代码](https://github.com/karpathy/nn-zero-to-hero)。概念轨从 [Intro to LLMs](https://www.youtube.com/watch?v=zjkBMFhNj_g) 接到 [Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI)，先建立预训练、后训练、工具调用与上下文窗口的基本概念。
- [LLM OS（Karpathy）](../wiki/concepts/llm-os-karpathy.md) — **可选前置**：理解高层语言模型、上下文记忆与外部工具的资源协调；不是机器人低层实时控制架构。

### 学完输出什么
- 能一句话说清 VLA 是什么、不是什么
- 拿到一篇新论文能放进 VLM / VLN / VLA / WAM / BFM 的正确格子里

---

## Stage 1 模仿学习策略基座

**VLA 的"动作头"建在这一层上。走过 [模仿学习纵深](depth-imitation-learning.md) Stage 0–3 的可以跳。**

### 前置知识
- Stage 0 内容
- 理解监督学习与 [Behavior Cloning](../wiki/methods/behavior-cloning.md) 基本概念

### 核心问题
- BC 的 compounding error 从哪来，为什么 action chunking 能显著缓解
- ACT（BC with Transformer）与 Diffusion Policy 的建模差异（显式回归 vs 生成式去噪）
- 为什么高维、多峰的动作分布需要生成式建模

### 推荐做什么
- 用 LeRobot / ACT 官方实现在仿真里训一个 pick-and-place 策略
- 同一任务上对比 ACT 与 Diffusion Policy 的成功率与推理延迟

### 推荐读什么
- [Robot Policies：从模仿学习到 Token VLA](../wiki/overview/robot-policies-il-to-token-vla.md) — 从观测闭环、BC/ACT/PPO 到动作 token 与连续动作头的前置串讲（课件全文待核读）。
- [Action Chunking](../wiki/methods/action-chunking.md) 与 [BC with Transformer](../wiki/methods/bc-with-transformer.md)
- [Diffusion Policy](../wiki/methods/diffusion-policy.md) 与 [Diffusion Model](../wiki/concepts/diffusion-model.md)
- [Imitation Learning](../wiki/methods/imitation-learning.md)
- 若目标是把 **DP → Robotic DiT → Flow → GR00T** 与 PredActor 八篇代表作读串：见专题 [扩散与流匹配策略纵深](depth-robotics-diffusion-dit-flow.md)

### 学完输出什么
- 一个能在仿真里跑通的视觉-动作模仿策略
- 能解释 action chunking 与生成式动作头为什么成了 VLA 的标配组件

---

## Stage 2 VLA 主线：从 RT 系列到 π0

**VLA 概念由 RT-2（2023）确立：把 VLM 的语义能力直接接到机器人动作上。这是本路线的主干。**

### 前置知识
- Stage 1 内容
- 了解 VLM 的基本结构（视觉编码器 + LLM backbone）

### 核心问题
- RT-1 已把动作离散化。RT-2 如何把动作表示成文本 token，让预训练视觉语言模型用机器人示范与互联网视觉语言任务联合微调？
- OpenVLA / Octo 的开源路线与跨本体（cross-embodiment）数据集 OXE 的作用
- π0 为什么用 flow matching 动作专家而不是自回归动作 token，π0.7 又改了什么
- SayCan 一系"LLM 高层规划"与端到端 VLA 的关系，指令增强（DIAL）解决什么问题

<a id="lab-d32"></a>

### 第一次微调前，先让动作往返一次

用 [M06](motion-control.md#module-m06) 的分组记录、[M09](motion-control.md#module-m09) 的坐标系和 [M10](motion-control.md#module-m10) 的表征基础，先核对权重对应的动作接口。按[具身数据 Stage 3](depth-embodied-data.md#lab-d34)冻结源轨迹划分，统计量只在训练集拟合，验证和推理沿用相同版本。

1. **写清每个维度。** 记录关节顺序或末端坐标系、绝对量或增量、角度与长度单位、旋转约定、夹爪开闭方向、控制模式、周期和动作分块长度。区分每拍位移与每秒速度，角度转弧度只做一次。
2. **T2 编解码。** 从专用调试集选取仿真示范，保留最终测试集不参与排错。覆盖静止、正负单轴和接近限幅的动作。逐维比较原动作与编码、解码、反归一化后的动作。例如工具系前移 10 mm 对应 0.010 m，若用 0.05 m 做线性缩放且零点为零，编码应为 0.2。量化误差按桶宽事先设界，饱和、异常值和零方差维单列。往返相等仍可能两端都用错坐标，须用已知方向的动作独立核验。
3. **T3 回放。** 从相同快照分别执行原始与还原序列，按同一时钟比较末端位置、相对旋转角、接触时刻和任务结果。先解决方向相反、重复积分、夹爪翻转或动作块错位，再启动微调。接入全身技能时另交 [BFM 的过期与恢复记录](depth-bfm.md#lab-d26)。

**研究对照**　保持数据量、模型、训练步数及动作时域不变，比较绝对位姿与相对位姿在留出起点上的成功率，交给 [M12](motion-control.md#module-m12)。

### 推荐做什么
- 用 OpenVLA 或 π0 开源权重在 LIBERO / 自建仿真任务上跑一轮评测
- 用 LoRA 把一个小 VLA 微调到自己的数据上，记录数据量–成功率曲线

### 推荐读什么

- [SageVLA-A2](../wiki/entities/paper-sagevla-a2.md) — 统一长视觉历史、推理与动作，并以流匹配解码控制。
- [VLA](../wiki/methods/vla.md) 与 [VLA 知识链汇总](../wiki/overview/hub-vla.md) — 主线索引页
- [VLA / 世界模型 14 篇阅读路线](../wiki/overview/vla-wm-reading-roadmap-14-papers-technology-map.md) — CLIP→RT→OpenVLA→π₀ + 四篇 WM，每篇独立 `paper-*`
- [Robotics Transformer（RT 系列）](../wiki/methods/robotics-transformer-rt-series.md)、[RT-1](../wiki/entities/paper-rt-1.md)、[RT-2](../wiki/entities/paper-rt-2.md)、[OpenVLA](../wiki/entities/paper-openvla.md)、[Octo](../wiki/entities/paper-octo.md)
- [π0](../wiki/entities/paper-pi0.md) 与 [π0.7](../wiki/methods/pi07-policy.md)
- [SmolVLA](../wiki/entities/paper-smolvla.md) — 450M 轻量、社区数据驱动的 flow-matching VLA（SmolVLM2 前 16 层 + 0.75× 动作专家、每帧 64 视觉 token、异步推理）；适合作为低成本硬件（SO-100/101、消费级 GPU）的可复现微调基线。
- [StarVLA-α](../wiki/entities/paper-starvla-alpha.md) — 强 VLM 加轻量动作头的受控基线，区分 specialist、generalist 与不同本体的评测协议。
- [RoLT](../wiki/entities/paper-rolt.md) — 用普通文本预测稀疏动作关键点，比较动作表示与执行/规划重叠。
- [GR00T N1](../wiki/entities/paper-hrl-stack-34-gr00t-n1.md) → [N1.6](../wiki/entities/paper-gr00t-n1-6.md) — 核对流匹配符号、动作块/执行频率、checkpoint 模态维与真机接口；分别看原论文与版本技术发布、[GR00T-Mimic](../wiki/entities/gr00t-mimic-blueprint.md) 与 [GR00T-Dreams](../wiki/entities/paper-gr00t-dreams-synthetic-trajectories.md) 合成数据蓝图。
- [SayCan](../wiki/entities/paper-saycan.md) 与 [DIAL 指令增强](../wiki/methods/dial-instruction-augmentation.md)
- [GRAM](../wiki/entities/paper-gram-geometric-relational-action-model.md) — 预测视觉目标之外显式手—目标几何关系与动作锚点；在 RoboCasa-Geom 区分单轴内/外插、组合及相对变化。
- [Xbotics 第11讲：VLA 模型导览](../wiki/entities/xbotics-handbook-lecture-11.md) — 配合第 8 讲的闭环例子，按动作接口和评测口径比较 OpenVLA 与 π₀ 家族。
- [ELMO](../wiki/entities/paper-elmo-dynamic-action-chunking.md) — 按语义动态分段动作，观察条件解码器与高层计划联合训练。
- [stereovlm](../wiki/entities/paper-stereovlm.md) — 标定双目几何与视觉语言骨干的空间推理。
- [WALL-OSS-1.0：原生 VLA 预训练与多分支动作生成](../wiki/entities/wall-oss-1-0.md) — 自变量 Qwen3.5 原生语言/视觉/动作预训练，Action Expert + RTC、Lite/Nano/Gen/AR 家族；区分 312 项零样本真机 55.1% 与 X2Real 仿真 67.55 分，API 可申请但 1.0 代码/权重未核实。
- [BiCAT：双臂协调动作分词](../wiki/entities/paper-bicat.md) — 共享 token 原语、跨臂注意力与两块动作预测，补齐离散动作接口。
- [InternVLA-A1.5](../wiki/entities/paper-internvla-a15-unified-vla.md) — 2026 主线前沿对照：统一理解 + 潜式前瞻 + flow matching 动作的单一 MoT 框架，组合泛化与长程执行显著超 π₀.₅；`InternRobotics/InternVLA-A1` `main` 分支与 HF `InternRobotics/internvla-a15` 已开源（CC BY-NC-SA 4.0）
- [LingBot-VLA](../wiki/entities/lingbot-vla.md) — Qwen2.5-VL-3B + flow 动作头，2 万小时双臂真机预训练；开源 4B 权重与 LeRobot v3.0 后训练栈，RoboTwin 仿真领先 π₀.₅
- [KUAVO-VLA-1.0](../wiki/entities/kuavo-vla-1.md) — 乐聚基于 LingBot-VLA-2.0（6B）在 680 h / 100 任务上重训的工业人形垂域模型，25 任务评测达 48.3% SR / 74.5% PS；`LeTools-Learning` 已开源，24 页技术报告与官网已公开，HF 模型与数据 `gated: auto` 需申请审核
- [Robbyant（蚂蚁灵波）](../wiki/entities/robbyant.md) — LingBot-VLA 的发布方：把 VLA 放回 Vision / Depth / Map / Video / World / VA 全栈里看，并与 π₀ / GR00T / Skild Brain 对照
- [BridgeVLA++](../wiki/entities/paper-bridgevla-plusplus.md) — 多视图 heatmap 对齐 3D VLA 加统一时空记忆（粗阶段关键帧检索 + 细阶段初始几何），RMBench 记忆依赖任务 18.9%→96.0%，RLBench 93.7%；代码与权重已开源
- [Galaxea G0.5](../wiki/entities/paper-galaxea-g05.md) — VLM-as-Actor + 学出来的 ActionCodec 27 维去掉自回归 token 税，原生 CoT 直接 attend；真机六设定 76.7% vs π0.5 53.3%，LIBERO 98.9% / RoboTwin 93.3%；GalaxeaVLA + HF 权重（`gated: auto`）已开源（G0.5 Community License，非商用）
- [GSR / ParaVLA](../wiki/entities/paper-gsr-paravla.md) — 指出 VLA 指令改写崩溃来自联合 V-L 路由而非不懂语义，冻结 T5 重绑原生视觉并重训动作专家；LIBERO-Para 上 SmolVLA +44.6 pp；训练与 HF 权重已开源
- [Indi](../wiki/entities/paper-indi.md) — 冻结教师 VLM 把示范片段的局部行为意图蒸馏进动作解码器，部署时无需教师；GR00T-N1.7 在 SimplerEnv-Bridge 64.3%→84.7%，真机 62.0%→68.7%（官方仓暂仅占位 README）
- [GazeVLA：从人类注视学习机器人操作意图](../wiki/entities/paper-gazevla.md) — CoRL 2026 Spotlight，先预测二维注视意图再生成动作；人类视频预训练→人/机混合后训练，机器人侧不需要 gaze 标注，官方权重及评测脚本仍待发布
- [Topology-VLA](../wiki/entities/paper-topology-informed-visual-prompting-vla.md) — 用拓扑签名区分外观相似却需不同绕行的状态，借仿真规划扩增示范，再让 VLM 生成视觉路径提示（未开源）
- [RoboMP-DINOv2](../wiki/entities/paper-robomp-dinov2.md) — 在完整图像特征上加入区域提示，而不是用硬掩码过滤，避免丢掉障碍与背景线索（仅开源视觉编码器与颜色增强，无下游策略/权重）
- [X-Planner](../wiki/entities/paper-x-planner-event-structured-task-planning.md) — 用事件状态衔接高层指令与下游动作模型，把长任务计划写成可执行事件，并探索连续潜在推理接口（推理与静态基准已开源，训练依赖未开内部后端）
- [MIGU](../wiki/entities/paper-migu-multimodal-instruction-grounding.md) — 融合语言语义与指向手势的三维几何不确定性，先形成目标信念，再决定执行或澄清（`MingkeLu/MIGU` 部分开源核心 grounding、样本与 ROS 接口，不含 POMDP 澄清对话与 S2 规划器）
- [VGE：冻结 VLM 引导多目标指代接地](../wiki/entities/paper-vge-2611-22625.md) — Stage 2 感知接地前端：逐层联合注意力 + 指令条件实例评分，稳健恢复零/单/多目标框；RoboRefIt A/B 三指令平均 F1 95.02/89.67%，论文 v1 尚无官方 VGE 代码。
- [VLA-Δ：物理状态转移监督](../wiki/entities/paper-vla-delta.md) — Stage 2：用未来差异文本、结构化转移槽和光流在预训练期监督 Query，再由 flow matching 直接预测动作；LIBERO 98.4%、RoboTwin 90.06%/89.74%；已公开训练/评测代码与权重。
- [AutoVLA-D](../wiki/entities/paper-autovla-d.md) — NeurIPS 2026 驾驶 VLA：用 1D-Brohan 离散差分动作作 TrajCond 中间条件，再回归连续航点；区分离散最终输出与条件输入（官方数据引擎、SFT 配置已发布，GRPO 外置）。
- [TEMPO](../wiki/entities/paper-tempo-dynamic-manipulation.md) — CoRL 2026 Oral；为单帧 VLA 补充视觉运动摘要与动作历史，缓解双臂动态操作歧义；`tempo-robot/TEMPO` 模型代码与 `TempoBench` 257 回合数据已开源，权重与真机部署待补
- [潜在动作模型（Latent Action Model）](../wiki/concepts/latent-action.md) — 用低维潜动作表示驱动观测变化，连接无动作视频预训练与 VLA 动作解码
- [What Transfers to Action：哪些 VLM 能力能迁移到 VLA](../wiki/entities/paper-what-transfers-to-action.md) — 结合操作相关 VQA 筛查、仿真闭环回合与反事实激活替换，实证检验 VLM 表征到动作执行的真实迁移边界
- [JAM：联合嵌入预测动作模型](../wiki/entities/paper-jam.md) — 将多相机同步画面压成场景 token，用同一因果预测器联合学习动作引起的环境变化与下一动作块
- [RynnVLA-002](../wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md) — 达摩院在同一 Chameleon 自回归骨干（65,536 词表）中统一动作预测与未来帧生成，结合离散动作块注意力掩码与并行连续 Action Transformer 头（无机器人预训练 LIBERO 97.4%，SO100 真机联合世界模型提升 50%），对照纯扩散与纯自回归 VLA 动作头设计

### 学完输出什么
- 能画出典型 VLA 的三段式结构（视觉编码 → 语义 backbone → 动作专家）并说清各家差异
- 一份接口清单、动作往返误差表、同起点回放和微调记录，注明训练集统计量与动作编码版本。

---

## Stage 3 数据与 Scaling

- [PointmapVLA](../wiki/entities/paper-pointmapvla.md) — 机器人基座系点图与 RGB、三维空间 VQA/动作联合预训练；几何校准、错配和数据扩展消融供下游复验。

- [ManyWorlds：同轨迹生成式重渲染与动作兼容性筛选](../wiki/entities/paper-manyworlds.md)

**VLA 的瓶颈不在结构在数据：真机演示太贵，人类视频、世界模型、跨本体数据成为主战场。**

### 前置知识
- Stage 2 内容

### 核心问题
- 真机演示之外还有哪些可扩数据源：人类第一视角视频（EgoScale、HumanNet）、互联网视频（mimic-video）
- WAM（World Action Model）如何把"预测未来"与"生成动作"联合建模
- 前向 / 逆动力学解耦预训练（DeFI）解决什么问题
- 具身 Scaling Laws 目前有哪些证据、哪些只是外推

### 推荐做什么
- 按开源复现全景挑一条可在消费级 GPU 上跑通的路线，完整复现一次
- 对比"有 / 无人类视频预训练"的下游微调差距（读论文实验即可）

### 推荐读什么

- [EgoCraft](../wiki/entities/paper-egocraft.md) — 将人类第一视角视频按动作、视觉动力学和具身问答监督路由。
- [ActAlign](../wiki/entities/paper-actalign.md) — 动作嵌入重建补充表征监督，特别关注相机和起始状态变化。
- [MiDiVLA](../wiki/entities/paper-midivla.md) — 多尺度潜动作学习，最粗层监督策略预训练；与机器人动作微调分开。

- [SuGA](../wiki/entities/paper-suga.md) — 多任务后训练先定位哪类去噪阶段、哪些模块冲突，再决定采样和梯度路由。

- [WAX](../wiki/entities/paper-wax.md) — 共享末端动作空间并分本体适配，核对跨本体评测划分。
- [LoopEngine](../wiki/entities/paper-loopengine.md)：从部署轨迹同时学习成败，只需二值任务反馈；区分任务内提升和未见任务泛化。
- [CogACT2](../wiki/entities/paper-cogact2.md) — 相机系对齐与 ImageAct 静态图像合成监督；公开的是推理和评测组件、部分微调权重，不是完整预训练管线。
- [VLA 开源复现全景 2025](../wiki/overview/vla-open-source-repro-landscape-2025.md)
- [具身数据金字塔综述](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) — 五层数据生态 × 六维属性的类目级坐标系；「该补哪一层数据」的选型框架
- [EgoScale](../wiki/methods/egoscale.md)、[HumanNet](../wiki/entities/humannet.md)、[mimic-video](../wiki/methods/mimic-video.md)
- [World Action Models（WAM）](../wiki/concepts/world-action-models.md) 与 [Pelican-Unified 1.0](../wiki/methods/pelican-unified-1.md)
- [DeFI](../wiki/methods/defi-decoupled-dynamics-vla.md) 与 [具身 Scaling Laws](../wiki/concepts/embodied-scaling-laws.md)
- [PI 人视频到机器人迁移 / π₀.₅ + ego](../wiki/entities/paper-pi-human-to-robot.md) — 50:50 人机共微调；预训练多样性决定人类示范能否迁移，四任务细分评测指标；本文实验未开源。
- [Awaken-HI：全身人类经验扩展人形 VLA](../wiki/entities/paper-awaken-hi.md) — 50K h 人体视觉与全身运动共同监督共享动作专家；在固定 T800 后训练后验证 Scaling 与移动操作，注意 HF 只公开样例、代码/权重待发布。
- [ScaleVLA：552B 视觉语言骨干的动作化](../wiki/entities/paper-scalevla-2611-21607.md) — 对照十条演示 LIBERO-Goal 87.8%、LIBERO-PRO 45.1% 与单动作块 216 ms，分别核查规模、少样本与推理硬件。
- [SALA](../wiki/entities/paper-sala-latent-actions.md) — 人类视频潜在动作的无配对语义对齐，连接机器人控制锚点与预/后训练扩展
- [Xiaomi-Robotics-1](../wiki/entities/xiaomi-robotics-1.md) — 10 万小时 embodiment-free UMI 预训练 + 跨本体后训练，验证数据/模型规模双向可预测 scaling；`XiaomiRobotics/Xiaomi-Robotics-1`（Apache-2.0）已开源 5B 权重与评测/后训练代码，10 万小时预训练管线未公开
- [Xiaomi-Robotics-2](../wiki/entities/xiaomi-robotics-2.md) — 多源动作语义对齐、因果历史上下文双监督与异步预填；开放任务 48 项 52/96、工厂双机 20 h/3294 箱，代码与权重待发布。
- [JoyAI-RA 0.5](../wiki/entities/paper-joyai-ra-05.md) — VLWA：latent-action 隐式对齐吃无标签人视频 + 130-D 规范动作显式对齐吃可靠轨迹，双通道监督把人视频当主缩放轴；AgiBot G1 真机 seen 92.0/unseen 75.5 大幅超 π₀.₅（74.0），人视频缩放在最大测试规模仍未见饱和；确认未开源
- [ACE-Data-0](../wiki/entities/paper-ace-data-0.md) — 真实家居双尺度同步度量 HOI/HSI（ego/exo/运动/物体/音频/触觉）；150 h 中规模高保真人类演示层，与 EgoScale/RekaDaily「拼小时」互补；HF 数据集 API 已设为公开非门控（`gated: false`，约 22.18 TB），README 仍留旧 Coming Soon 标记；训练代码未见
- [RoboEdit](../wiki/entities/paper-roboedit.md) — 把人类操作 RGB 视频编辑为物理 plausible 机器人视频 + 3D hand states，自动构造 14M 帧 RoboEdit-14M（7 种本体）；编辑 SOTA + 真机 Franka 下游控制；`v4` 增补项目页 `roboedit.github.io`，仍无公开代码/数据仓
- [Ego2Robot](../wiki/entities/paper-ego2robot.md) — 第一人称人视频经重定向 + 臂合成 + 三级质检，合成 15 形态 18,561 h 机器人数据；与真机共训提升 RoboTwin 解耦 OOD；合成管线、LeRobot 转换与 RoboTwin 评测代码已在官方仓开源，完整 18,561 h 合成数据与权重仍未公开
- [Spirit-v1.5](../wiki/entities/cn-os-spirit-v1-5.md) — [千寻智能](../wiki/entities/spirit-ai.md)开源操作基础模型（`Qwen3-VL-4B` + 18 层 `BaseDiT`，MIT 代码 / Apache-2.0 HF 权重）；主打非脚本 Open-Ended Diverse Collection 替代 Clean Data，微调未见任务所需迭代步数减少 40% 并曾登 RoboChallenge Table30 榜首（预训练全量语料未公开）
- [Amazon FAR-1](../wiki/entities/paper-amazon-far-1.md) — 62B 原生机器人多模态底座：快速视觉解码与 60B 离散 MoE 推理路径分工，注意本发布主要验证感知与具身理解，未公开权重/源码
- [Physical Words (PhysWord)](../wiki/entities/paper-physical-words-latent-reasoning-manipulation.md) — NVIDIA：以原子物理动作词汇作为潜在推理语义锚点，将隐藏状态与未来观测潜在表示对齐
- [Less Fusion, Same Action](../wiki/entities/paper-less-fusion-same-action.md) — 下游适配时仅保留浅层跨专家注意力，检验 MoT 机器人策略冗余融合裁剪后的动作保持边界
- [Spirit v1.8（千寻智能）](../wiki/entities/spirit-v1-8.md) — 先以数据覆盖缺口、跨本体配比和训练采样优化缩放曲线，再扩大数据规模；公开 Moz1/Franka 权重及推训代码（`Spirit-AI-Tech/spirit-v1.8` MIT 已开源）
- [GEN-1.6（Generalist AI）](../wiki/entities/generalist-gen16.md) — 聚焦提升具身基础模型预训练算力效率、动作预测精度与长上下文记忆（厂商技术报告，早期伙伴访问）
- [UniDex](../wiki/entities/paper-unidex.md) — 52K 条机器人中心第一视角 3D 轨迹（8 只灵巧手，6–24 DoF）+ FAAS 统一动作空间 + UniDex-Cap 2:1 人机共训置换斜率（CVPR 2026；HF 权重公开，训练脚本标明开发中）
- [XL-VLA](../wiki/entities/paper-xl-vla.md) — 4 只灵巧手 × 10 任务（~2M state-action pairs）自监督跨手潜空间 VLA，总均成功率 0.32→0.72（CVPR 2026 Highlight；仅 `DexLatent` 潜空间模块开源，HF 数据集返回 401）

### 学完输出什么
- 能说清 VLA 数据金字塔（真机演示 / 仿真 / 人类视频 / 互联网视频）各层的作用与代价
- 一次完整的开源 VLA 复现或消融记录

---

## Stage 4 部署与系统整合

**论文里的成功率不等于产线上的可用性：推理延迟、任务编排与分层接口是 VLA 落地的三大工程问题。**

### 前置知识
- Stage 3 内容

### 核心问题
- 真机部署的工程问题：推理延迟、异步 action chunk 执行（Xiaomi-Robotics-0）
- 延迟与泛化的取舍：大模型更聪明但更慢，边缘侧怎么选（延迟–泛化权衡）
- 多技能长时程任务怎么编排：行为树 + VLA 的分工边界在哪
- 当任务需要人形全身（搬箱、开门带行走）时，VLA 输出什么接口给低层——这是 [BFM 纵深](depth-bfm.md) Stage 4 的正题

### 推荐做什么
- 测量一个开源 VLA 在目标硬件上的端到端延迟（拍照 → 动作下发），画出延迟分解表。若瓶颈落在特定的 GPU kernel，再用 [Nsight Compute](../wiki/entities/nvidia-nsight-compute.md) 对照算力和访存指标。
- 用行为树把 2–3 个 VLA 技能串成一个长时程任务，观察失败恢复逻辑

### 推荐读什么
- [SKIM](../wiki/entities/paper-skim-context-management.md) — 固定目标长程 RUA 的模态分数覆盖选择与稳定前缀；对照配对成功率、token、选择耗时和整回合延迟，不能当成低层控制时延。
- [DexLoop](../wiki/entities/paper-dexloop.md) — 云端训练与真机采集异步重叠、按版本仲裁动作；用公开汇总表拆分周转时间、真机成功率与端到端延迟。
- [Versal](../wiki/entities/paper-versal.md) — 跨本体固定双相机TCP动作、标定、38/20接口及异步Agent控制；核对 HF 文件dtype、托管API与授权边界。

- [PyRUA-Coder 1.0](../wiki/entities/paper-pyrua-coder.md) — 可执行代码承载动作，注释保留任务上下文；区分单轮生成与闭环耗时。
- [MobileRUA](../wiki/entities/paper-mobilerua.md) — 用两级动作原语与地图运行移动操作；对照两套仿真协议和模型等待预算。

- [具身 AI 高效可信执行综述](../wiki/entities/paper-efficient-trustworthy-embodied-execution.md) — 以动作片段交接为单位，统一测量推理、核验、共享资源与恢复后的任务节拍；同样的保障要求下再比较调度策略。

- [位置词与无抓取运动数据](../wiki/entities/paper-location-words-vla.md) — 用目标互换、方向词反事实与近目标规划器区分到达和抓取泛化。
- [LIBERO-PRO：评估策略对环境和指令扰动的鲁棒性](../wiki/entities/paper-agentic-2510-03827.md) — 给同一检查点增加对象、指令和布局扰动对照。
- [Ora（Amazon FAR）](../wiki/entities/amazon-far-ora-roma.md) — 在同一自回归序列交替输出推理和双臂动作；社区 FlashRT 已进入官方流式后端。Thor 的 164 ms p50 仍伴随 59/60 次迟到，区分 30 Hz 播放、动作块预算、队列耗尽及实际闭环成功率。
- [SwiftWAM](../wiki/entities/paper-swiftwam.md) — 用上一轮近端计划缩短相机到动作的关键路径。按执行步数对照 4090 上的请求延迟、策略刷新率和真机插值频率。
- [NVIDIA Nsight Systems](../wiki/entities/nvidia-nsight-systems.md) — 对齐 CPU 与 GPU 时间线，定位拷贝、同步和推理等待；端到端时延另用设备时间戳验收。
- [Anvil-1](../wiki/entities/anvil-rt.md) — Jetson 上的 π₀.₅ 量化推理；区分单动作块和完整闭环延迟。
- [NVIDIA Triton Inference Server](../wiki/entities/nvidia-triton-inference-server.md) — 远端策略服务的版本、排队和实例调度；实测端到端尾延迟，本机控制环不要代交给服务。
- [ALV](../wiki/entities/paper-alv.md) — 从全身动作接口经语言训练到视觉重规划；公开实现未覆盖完整视觉阶段。
- [RoboHarness-RL](../wiki/entities/paper-roboharness-rl.md) — 观察任务执行框架、策略和长程评测之间的边界。
- [Metric-VLA](../wiki/entities/paper-metric-vla.md) — RGB-D 与运动学更新物体六自由度状态，用目标残差闭合动作块执行回路。
- [Xbotics 第12讲：VLA 微调实战](../wiki/entities/xbotics-handbook-lecture-12.md) — 结合仿真与硬件部署检查数据和模型输出，而非只看训练损失。
- [Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness](../wiki/entities/paper-embo-harness.md) — 模型直接作为策略时，比较视觉输入、动作接口和辅助 VLA 的贡献。
- [intrinsic-core](../wiki/entities/intrinsic-core.md) — 本地运行时、硬件抽象和工业部署接口的工程参考。
- [Dobot Nexus](../wiki/entities/dobot-nexus.md) — 对照 π0/π0.5 训练、Artifact 导出与 14 维部署接口；不要把路线图中的 WAM 当成现有运行能力。
- [PGX：人形长程任务的物理接地执行](../wiki/entities/paper-pgx-2611-26596.md) — 对照「单个 VLA 承担全任务」：谓词 FSM 负责阶段与恢复，WCL 负责位置精度，同权重 GR00T 咖啡任务 C0 35%→80%；源码暂无公开入口。
- [H-VLA（关键动作→规划）](../wiki/entities/paper-h-vla.md) — 统一双臂相机坐标、关键末端目标与连续规划接口；关注相机标定和阶段间失效。
- [Co-VLA（双臂协同 SAE/LAC）](../wiki/entities/paper-co-vla.md) — 共享/残差双臂结构加执行期修正，逐项对照 Handover 与 OOD 任务的正负增益。
- [VLA 动作到关节力矩的执行链路](../wiki/concepts/vla-action-to-joint-torque.md) — 从模型动作反归一化、IK 与阻抗控制贯通到关节力矩与伺服电流环，核对模式、频率和安全约束。
- [Agentic-Teacher：失败驱动 VLA 后训练](../wiki/entities/paper-agentic-teacher-2611-17394.md)：定向生成纠错演示并通过流匹配损失过滤；v3 新增真机三任务20次/项，独立VLA达90–100%。
- [PEAR：仿真强化学习训练机器人原生推理模型](../wiki/entities/paper-pear-robot-use-rl.md)：记录大模型动作接口与分布式 rollout 部署前验收。
- [Towards Agentic Robots：模型、数据、环境与 Harness 综述](../wiki/entities/paper-towards-agentic-robots-survey.md) — 固定 arXiv:2610.20442v1 的四域十七类地图；对照 VLA 执行器与工具编排、状态交接、失败恢复及分层实时控制，不是可直接部署的算法。
- [HITCH：VLM 通过主动三维测量与全身 harness 操作 G1](../wiki/entities/paper-hitch.md) — 作为端到端 VLA 的分层接口对照：VLM 选图像点取深度、下发骨盆/躯干/手/行走/视线命令，规划器与 50 Hz 跟踪器执行；只用五个基础任务的仿真教师轨迹微调后，在**作者修改相机与指令的协议**下实现 SIMPLE 51.1%、HumanoidArena 四任务子集 42.5%，不可直接横比官方榜单。
- [InSync：用轮级反馈对齐高层规划与低层执行](../wiki/entities/paper-insync-2612-04415.md) — 冻结 π₀.₅ 或 Cosmos3 执行器，只训练规划器；区分仿真不一致率、跨执行器迁移和双臂真机定性演示。
- [nanoAstra：原生文本语义步与流式执行](../wiki/entities/paper-nanoastra.md) — **Stage 4 执行接口**：状态/进度 + 双臂原语，前缀续写隐藏部分推理等待；比较 paused、blocking、streaming 的不同成功率口径。
- [ActionCodec2](../wiki/entities/paper-actioncodec2-streaming-action-tokenizer.md) — Stage 4 动作端低延迟：误差反馈量化 + Set-BPE 逐步解码；流式 token 输出与实际闭环执行需分别验证
- [JustRUA](../wiki/entities/paper-justrua-robot-use-agents.md) — RoboDojo 受控对照：实测状态、估深、短运动步进与 Coding Actor
- [SOLVE](../wiki/entities/paper-solve-sparse-keyposes.md) — 将语言推理落到少量有序关键位姿，与直接输出整个轨迹的策略对照。
- [ACE-CaP-0](../wiki/entities/paper-ace-cap-0.md) — 开发期按需示范/仿真，冻结代码策略在执行期脱离编码 Agent
- [Reins](../wiki/entities/paper-reins-robot-harness.md) — 多模态 Agent 通过三维感知、条件化动作链与并行旁白驱动真机
- [Uni-Robot-Agent / OpenRUA](../wiki/entities/paper-uni-robot-agent.md) — Stage 4 统一 Tool/环境适配器、带回执的执行与资源调度；同一 Qwen 在 RoboDojo 的 1.90→31.39 是跨 harness 比较而非新权重训练。工程侧可对照已发布 ARX ONE 与仅源码可用的 Piper-X；复现实验应区分 Score/SR、相机标定、深度输入和真机安全条件。
- [STVLA](../wiki/entities/paper-stvla-spatial-temporal-memory.md) — 用空间几何与有界历史记忆改善长任务中遮挡与状态歧义
- [HeLM](../wiki/entities/paper-helm-2611-02660.md) — 事件触发的语言状态更新与跨指令记忆，适合对照视觉记忆和分层执行的任务边界。
- [Xiaomi-Robotics-0](../wiki/entities/xiaomi-robotics-0.md) — 异步 action chunk 部署
- [LightManip-0](../wiki/entities/lightmanip-0.md) — 显式具身计划与离散动作共享自回归流；公开 API 16×10/20 相对 TCP 动作 @30Hz 执行，按8行动作提前采集新观测；用文档区分本地 IK/WBC、授权云推理、数字孪生和真机演示。
- [ARP：异步机器人策略](../wiki/entities/paper-asynchronous-robot-policies.md) — 将 VLM 低频语义缓存与自带实时视觉的高频动作专家分进程运行，训练显式建模缓存陈旧和执行延迟；动态扰动更稳，但通用 RoboLab 仍落后 π0.5（官方源码/权重待发布）
- [2026 年 VLA 开源生态三转变](../wiki/comparisons/vla-open-source-ecosystem-2026-three-shifts.md) — 按策略模型、实验框架、统一评测与后训练系统选择复现入口；从同协议基线再到部署/后训练，不把工具框架当成新的 VLA 模型
- [具身模型延迟–泛化权衡](../wiki/concepts/embodied-fm-latency-generalization-tradeoff.md)
- [Evo-1](../wiki/entities/paper-evo1-lightweight-vla.md) — 0.77B 轻量 VLA：两阶段训练保持 VLM 语义对齐，消费级 GPU 2.3 GB / 16.4 Hz，边缘侧选型的代表样本
- [行为树 VLA 编排](../wiki/concepts/behavior-tree-vla-orchestration.md)
- [Harness VLA](../wiki/entities/paper-harness-vla.md) · [GaP](../wiki/entities/paper-gap-graph-as-policy.md) — 对照固定原语和记忆驱动的冻结 VLA 编排、计算图与仿真排练，分别检查工具接口和复现入口。
- [EventVLA](../wiki/entities/paper-eventvla-visual-evidence-memory.md) — 稀疏视觉证据记忆端到端 VLA，用基础锚点 + 前瞻式关键帧预测解决长程操作的记忆瓶颈，是行为树编排之外的模型内记忆路线
- [AlphaBrain 2.0](../wiki/entities/paper-alphabrain-2.md) — 80D 跨本体接口、SynapMem 干净独立写入与 CUSUM 监测；已公开 RoboCasa365 eval-only 推理评测仓（`memory.enabled=false`、`replan_steps=15`），但 HF 权重匿名访问 401、无训练代码，`arXiv:2612.45040` 已被移除。
- [Reflex](../wiki/entities/nikitamounier-reflex.md) — 278M 连续流匹配模型的200ms重规划与已承诺动作前缀，作者报告用于记录数据分析而非真机部署；对照 RTC。
- [RoboTTT](../wiki/entities/paper-robottt-test-time-training-vla-context.md) — 在 VLA 层内嵌测试时训练，将 visuomotor 上下文压缩进固定大小 fast weights，扩到约 8K 步且支持部署后在线自纠偏
- [WACO](../wiki/entities/paper-waco-pose-robust-vla.md) — 少样本 VLA 的部署坐标检查：用机械臂与空场双锚点分辨相机和基座偏移，在 LIBERO-PoseShift 与 UR5e 上验证分通道补偿。
- [Cairn](../wiki/entities/paper-cairn-frozen-vla-object-trajectory.md) — 部署时给冻结 VLA 提供几何绕障建议，不改权重，勿将已持物评测当作完整抓放。
- [用最优传输让 VLA 执行中换指令](../wiki/entities/paper-wormhole-instruction-black-hole.md)：当固定策略被当前物理状态锁在旧任务时，不仅换文字，还把末端转移到新任务可接管的状态。
- [ActFovea](../wiki/entities/paper-actfovea.md) — 不重训、不改权重的 VLA 运行时防护层，用动作条件中央凹 + 时空视觉–动作一致性检测扰动；LIBERO 40 任务上把视觉叠加攻击下的成功率从 49.3% 拉回 90.3%，2000 次重放试验 100% 及时安全失败
- [RoboHarness](../wiki/entities/paper-robo-harness.md) — 把 VLA / RL / TAMP 等异构策略封装为 agentic skills，用理解/记忆/自进化辅助技能做能力边界路由，Memory Bridge 稳定交接；LIBERO-LoHo 成绩与协议见 v3 实体记录；官方仓暂为项目页镜像
- [RTCF](../wiki/entities/paper-rtcf.md) — 免训练测试时纠偏（**⚠️ v3 于 2026-10-28 由作者以实验证据暂不足撤稿；归档核对 v2 全文**）：Progressive Memory Alignment 按执行历史对齐成功轨迹，将低频运动残差转移给冻结 PI-FAST；LIBERO 86.4%→88.4%，LIBERO-Long 61.6%→68.6%，CPU 侧约 11 ms/chunk 额外开销；无公开代码
- [Neural Introspection Gating](../wiki/entities/paper-neural-introspection-gating.md)（IROS 2026）— 训练无关、可插拔的 VLA 推理调度层：用上一步动作 token logit margin 当免费不确定性信号，门控 VLA-Cache 静态 patch 复用，在保留约 80% 算力节省（1.54 vs 1.43 TFLOPs）的同时收回盲缓存在 LIBERO-Long 上的掉点；已开源 Apache-2.0 实现（`zjw4321/gated-vla-cache`）适配 OpenVLA/OpenVLA-OFT
- [VLAQuantBench](../wiki/entities/paper-vlaquantbench.md) — 统一量化格式与作用范围，在闭环任务上比较 VLA 的训练后量化（独立层组与联合量化），把成功率、校准条件与真实算子延迟一并检查（`jiuyixu25/VLAQuantBench` MIT 已开源）。
- [vla.simd](../wiki/entities/paper-vla-simd.md) — 用 SIMD 内核与计算复用加速 CPU 推理，并把查询延迟和动作块长度一起分析（项目页当前仅挂双盲匿名仓库，实名代码与权重录用后公开）。
- [FlashRobo](../wiki/entities/paper-flashrobo.md) — 单位姿 VLM 策略的短推理后训练、草稿解码和双卡融合；把回放计时、仿真成功率和真机控制频率分开核对。
- [ReflexVLA](../wiki/entities/paper-reflexvla.md) — ReflexBench 六任务延迟感知评测 + 1B VLA（冻结 DINOv3 未来预测 + 时序融合骨干 + CUDA Graph）；均值 50.4%、LIBERO 97.2%；`LxRoboticsLab/ReflexBench` 基准与数据已开源（BSD-3），策略代码录用后开放
- [FlashVLA](../wiki/entities/paper-flashvla.md)（UCSD/MIT）— 给流匹配 VLA 接上交错噪声缓冲 + chunk 级因果注意力，稳态每步吐一块动作，同时压低逐步延迟与异步观测错配；LIBERO 异步 2.43×（96.9%→97.8%）；`z-lab/flashvla` 算法/仿真评测与 HF `π₀.₅` 权重已开源（不含 Franka 实机驱动与 Gello 数据）
- [Harmonic-Reasoning](../wiki/entities/harmonic-reasoning.md) — 独立 GEN-0 概念启发的 OpenPI PyTorch 训练与滚动去噪实现，多个 VLM worker + latest-ready KV cache + DiT 单步，未见实机成功率或独立训练权重公开。
- [Legato](../wiki/entities/paper-legato.md)（RSS 2026 · 上交/千寻/清华等）— 训练期以动作–噪声混合与重塑速度场目标学会三段调度动作延续，异步部署时无需推理期 VJP 反向传播、真机 $\pi_{0.5}$ / GR00T N1.6 抑制块间模态切换并缩短执行时间（MIT 仅开源 `Legato-kinetix` 2D 仿真实现）
- [SequenceLink](../wiki/entities/sequencelink.md) — 面向广域网的机器人策略推理数据面，公开端侧观测上传、远端推理与按剩余动作时间约束的多机批处理
- [DuoRT](../wiki/entities/duort.md) — 快慢双系统 VLA 推理引擎：异步视觉语言上下文缓存 + CUDA Graph 动作块与 RTC 拼接，兼容 OpenPI WebSocket 及 π₀.₅/GR00T/SmolVLA/LingBot-VLA2（`duort-project/duort` 已开源）
- [PipeKV](../wiki/entities/paper-pipekv.md) — 在编码和完整流匹配去噪之间做逐层 KV 流水并适配新旧混合条件；注意卡数、模型调用与端到端执行延迟的区别，相机扰动下性能退化。
- [LongContextVLA](../wiki/entities/paper-longcontextvla.md) — 桌面策略中缓存带时间戳俯视图历史，配合并行推理监督与分组动作解码处理记忆依赖任务
- [PACE](../wiki/entities/paper-pace-progress-conditioned-execution.md) — NeurIPS 2026：预测任务终态与推进量作为动作条件并在执行后监测实际推进差（`Fei-Ni/PACE` 已开源）
- [Relate2Act](../wiki/entities/paper-relate2act.md) — 显式预测当前指令与源/目标物体并以其几何历史驱动扩散动作解码（`relate2act/robocasa_relations` 已开源基准）
- [Query：操作 VLA 架构选型](../wiki/queries/manipulation-vla-architecture-selection.md)
- [TipDex-VTLA](../wiki/entities/paper-tipdex-vtla.md) — 2 Hz 慢端上下文与 30 Hz 快触觉细化，按执行时间保护已提交动作；适合接触丰富操作的可靠性闭环。

### 加速方法与闭环延迟选型

- [ContrastFlow](../wiki/entities/paper-contrastflow.md) — 测试时加强视觉证据条件，π0.5 真机四项精细操作提升；额外负参考分支与掩码时效区别于 OneFlow 的去噪摊销。

- [S²Ctrl](../wiki/entities/paper-s2ctrl.md) — VLM异步预计算视觉锚点，CTSA在VLA执行边界评估干预风险；10,000配对检验，真机结果待发布。

- [RePace](../wiki/entities/paper-repace-demonstration-speedup.md) — 离线重新分配示范速度，使策略少走步；不同于推理提速，需同时读成功率及成功步数。
- [FastRoverVLA](../wiki/entities/paper-fastrovervla.md) — 免训练动作缓存、每步速度–曲率对齐与写回；对照冻结预测重放和串行实际请求，尚无闭环驾驶验证。
- [VLA 加速 25 法：模型内部、异步执行、动作头与云边协同](../wiki/comparisons/vla-acceleration-25-methods-2026.md) — 按耗时位置选择优化层，保留硬件、动作可用延迟、任务完成时间与成功率的可比口径（Turing Post 2026-11-22 原文策展）。
- [Real-Time Execution of Action Chunking Flow Policies（RTC）](../wiki/entities/paper-agentic-2510-26742.md) — 在推理延迟下用伪修补引导（pseudoinverse guidance）平滑拼接流匹配动作块，与 `Dexmal/realtime-vla` 的异步推理实现对照。
- [VLA-Rolling](../wiki/entities/paper-vla-rolling.md) — 滚动复用动作块去噪状态、降低流式策略闭环延迟；`ZJU-OmniAI/VLA-Rolling` 已开源推理入口。
- [RoboLive：从 VLM 潜特征定位的实时操作](../wiki/entities/paper-robolive-latent2target.md) — 解耦低频 VLM 推理、连续潜目标定位与高频机器人控制；MIT 正式源码与探针权重已发布，区分 4–5 Hz 定位与 20 Hz 执行。
- [WM4VLA：用世界模型前视补偿执行时延](../wiki/entities/paper-wm4vla.md) — 借助待执行旧动作前瞻预测新动作块起始画面，缓解 VLA 异步推理延迟
- [VLA-HIL：嵌入式 VLA 硬件感知闭环评测](../wiki/entities/paper-vla-hil.md) — 在真实 Jetson Orin NX 上运行 VLA 与 Isaac Sim 仿真机器人闭环配对记录延迟、能耗、jerk 与成功率

### 学完输出什么
- 一份目标平台上的 VLA 部署延迟分解与优化清单
- 能为"单臂桌面任务 / 移动操作 / 人形全身"三类场景分别给出 VLA 的接入方案

---

## Stage 5 进阶方向

- [WorldBind：RGB/XYZ 显式对应的4D生成](../wiki/entities/paper-worldbind.md)

### 前置知识
- Stage 4 内容

**方向 A：RL 微调与自改进**

- [MF-OPD](../wiki/entities/paper-mf-opd.md) — 学生轨迹上的流式动作蒸馏、观测缓存及教师置信加权；主文所引附录未公开，暂为草稿。
- [2026年11月上半月具身智能九篇技术地图](../wiki/overview/embodied-trends-2026-11-h1.md) — 按原语规划、视角鲁棒、动力学表征与遮挡推演选读；统计仅援引原作者。
- [Agentic Robotics 六条研究路线对照](../wiki/comparisons/agentic-robotics-six-paths-2026.md) — 将决策层、策略学习、全身控制、触觉与 Real2Sim 六项成果按接口与开放边界横向定位。
- [Robot Weight Debugging｜让语言模型直接稀疏编辑机器人策略权重](../wiki/entities/paper-robot-weight-debugging-2611-09376.md) — 事后推理/调试对照：语言模型驱动稀疏词嵌入行编辑，在不进行梯度再训练、也不补充示范的前提下改善已掌握技能与不同指令措辞的匹配（原文 arXiv:2611.09376；详见开放和实测边界）。
- [CLARE：VLA 适配器持续学习](../wiki/entities/paper-clare-continual-vla.md) — 对照以分阶段示范而非 RL 学习新技能的路线：保留旧参数与按观测切换，分别评估新任务学习、旧任务遗忘和路由额外耗时。
- [单卡 A800 LingBot-VLA 后训练诊断](../wiki/entities/lingbot-robotwin-posttrain.md) — 先看 Arrow 数据列投影、接口一致、有效参数更新与 checkpoint，再做统一闭环对照；完整修复后的成功率未公布。
- [智元 BEE](../wiki/entities/paper-agibot-bee.md) — 用人工纠正的逐维方差约束残差后训练；对比局部接触、任务完成和训练接管率。
- [RoboEval 冠军方案：离策略 RL 与在线推理调优](../wiki/entities/paper-roboeval-solution.md) — RDS 评分优势、共享 critic、Thompson 调参及失败恢复；仿真八项双臂任务的后训练实例。
- [π*₀.₆ / RECAP：VLA 从自主经验中学习](../wiki/entities/paper-rcl-2511-14759-0-6-a-vla-that-learns-from-experience.md) — 离线 RL 预训练 + 真机 rollout/人工纠正 + 分布式价值函数与优势条件；用成功率及每小时成功次数同时衡量专精效果（官方完整训练代码未开放）。
- [TidyBot](../wiki/entities/paper-tidybot-2305-05658.md)、[OLAF](../wiki/entities/paper-olaf-verbal-correction.md)、[LMPC](../wiki/entities/paper-lmpc-2402-11450.md) — 对照规则总结、动作重标注和语言模型微调三种适应对象。
- [PAFF](../wiki/entities/paper-paff-2212-07398.md) — 用基础模型反馈重标注目标域交互，再监督微调策略；对照 RL 与重标注驱动的适应。
- 用 RL / 真机数据闭环继续改进预训练策略
- [PEAR / Robot-Use RL](../wiki/entities/paper-pear-robot-use-rl.md) — 无机器人示范、在仿真中强化学习多轮视觉推理及末端位姿操作；对照传统动作块 VLA 的训练信号与执行延迟。
- [ReViSE：从专家干预转向纠错视觉监督的迭代改进](../wiki/entities/paper-revise.md) — 利用失败关键帧构造定位与动作纠错问答并重标误完成轨迹，替代高成本持续专家接管（`ursulalujun/ReViSE` MIT 已开源）
- [Sight-RLT：从冻结 VLA 提取面向控制的 RL 表征](../wiki/entities/paper-sight-rlt.md) — 从冻结 π₀.₅ 抽取全局特征与示范监督局部线索，通过上下文后融合训练 RL 控制器
- [Instruction Write-Back：冻结 VLA 的免训练指令回写](../wiki/entities/paper-instruction-write-back.md) — 在图像注意力键值中增强指令信号，缓解闭环任务先验压过语言指令的问题
- [Bind-and-Reconstruct：VLA 上下文后训练](../wiki/entities/paper-bridge-vla-icl.md) — 让 VLA 推理期直接吸收示范上下文而无需每遇新任务微调权重
- 关键词：[ENPIRE](../wiki/methods/enpire.md)、[安全真机 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md)、[verl-vla](../wiki/entities/verl-vla.md)（基于 verl 的分布式 VLA 后训练平台，解耦 workflow/trainer/TrainCluster，串联遥操作、SFT 与 SAC/RL rollout，`verl-project/verl-vla` 已开源）、[RTN（Reward-Tilted Noise）](../wiki/entities/paper-reward-tilted-noise.md)（冻结生成式策略，只在输入噪声空间按动作价值学习条件采样分布）、[STEAM](../wiki/entities/paper-steam-advantage-modeling.md)（自监督时序 advantage 离线提纯 π₀，已集成于官方 `RLinf`）、[WCM](../wiki/entities/paper-wcm-world-critic-model.md)（世界模型 critic 修正 VLA RL 单帧价值估计错配，4 基准 149 任务提升显著；`sylvestf/WCM` 已 MIT 开源 critic，RL 策略代码待发）、[TEMPO](../wiki/entities/paper-tempo.md)（语义 projection 低频 / action expert 高频双 TD3；CALVIN SR5 81.7%，匿名页 404 且未开源）、[AutoIntervene](../wiki/entities/paper-autointervene.md)（chunk 策略视觉–动作支持校准接管，选择性 DAgger；算法未开源，同名仓为静态页镜像）、[Prism-GRPO](../wiki/entities/paper-prism-grpo.md)（success+quality 打破 Binary GRPO 同结果组退化，RoboTwin rollout 最多 −56%；独立补丁未开源）

**方向 B：世界模型融合**

- [SIP](../wiki/entities/paper-sip-self-imagination-post-training.md) — 用想象轨迹自训练 WAM，检验世界预测到动作的可执行性。
- [Foresight Forcing](../wiki/entities/paper-foresight-forcing.md) — 通过未来空间表征监督辅助动作学习；对照训练中学习预测与部署时生成视频的接口差别。
- [WEVO：视频世界模型驱动全身 VLA 后训练](../wiki/entities/paper-wevo-world-model-enabled-vla-loco-manipulation.md) — LEGS 合成演示初始化 + 每任务 20 条留存自主真机轨迹对齐 DreamDojo，SARM 密集奖励和 DICE-RL 在 WM 中迭代优化；G1 三任务平均真机成功率 23.3%→75.0%，与 VLAW 的成功想象轨迹 BC 对比。
- [HyWorldVLA：自动驾驶 VLA 的像素–潜变量混合世界建模](../wiki/entities/paper-hyworldvla.md) — 预训练时联合未来像素 token 与 latent 监督，规划时仅预测未来 latent；NAVSIM v1 PDMS 90.59、v2 EPDMS 89.71。**驾驶域**案例，非桌面操作策略。
- 把"预测未来"并入策略训练或推理时预演——完整 Stage 路径见 [WAM 纵深路线](depth-wam.md)
- [VLAW：VLA 与世界模型迭代协同后训练](../wiki/entities/paper-rcl-2602-12063-vlaw-iterative-co-improvement-of-vision-language.md) — 少量真机成功/失败 rollout 校准 Ctrl-World；Qwen3-VL 奖励筛选合成成功轨迹后微调 π₀.₅，属于训练期世界模型辅助而非 Joint WAM。
- [VLA-MBPO：面向现实世界模型的 VLA 基于模型强化学习](../wiki/entities/paper-rcl-2603-20607-towards-practical-world-model-based-reinforcemen.md) — 以真实世界模型回滚替代部分真机采样改进 VLA 策略（`LAMDA-RL/VLA-MBPO` 已开源）。
- [RynnUnify](../wiki/entities/paper-rynnunify.md) — 达摩院等基于 Cosmos3 的 16B MoT 统一大脑，以跨块场景记忆视觉规划（Rynn-VP 54.80）、BCPO 选择性路由 RL（Rynn-GEU 44.0→50.0）与三阶段 WAM 后训练接通真机操作（RoboCasa365 Selected-20 51.5%、Astribot S1 真机均值 46.7%，Apache-2.0 已开源）。
- 关键词：[阿里巴巴（Alibaba）具身研发总览](../wiki/entities/alibaba.md)、[Generative World Models](../wiki/methods/generative-world-models.md)、[World Action Models](../wiki/concepts/world-action-models.md)、[WAM 纵深](depth-wam.md)、[τ₀-VLA](../wiki/entities/paper-tau0-vla.md)（记忆增强高层子任务策略 + 世界模型引导 TTC beam search，长程真机分层 45.0% vs 直出 27.5%；`sii-research/tau-0-vla` 已开源低层 MoT、Proposal 与世界模型 LoRA，Value/Reflective/Router/TTC 搜索未公开）

**方向 C：全身与移动操作扩展**
- 把 VLA 从桌面机械臂扩展到全身移动操作
- 关键词：[VLA 与世界模型（loco-manip 161 分类）](../wiki/overview/loco-manip-161-category-09-vla-world-models.md)、[Ψ0.1（可引导长程人形 VLA）](../wiki/entities/paper-psi-01.md)、[Loco-Manipulation 纵深路线](depth-loco-manipulation.md)、[BFM 纵深路线](depth-bfm.md)

**方向 D：导航 VLA**
- 把语言接地从"怎么动手"扩展到"往哪里走"
- 关键词：[视觉–语言导航（VLN）](../wiki/tasks/vision-language-navigation.md)、[导航纵深路线](depth-navigation.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 具身基础模型分类学 | [VLM/VLN/VLA/VLX/世界模型分类学](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md) |
| Stage 1 | 模仿学习策略基座 | [Diffusion Policy](../wiki/methods/diffusion-policy.md) |
| Stage 2 | VLA 主线 | [VLA](../wiki/methods/vla.md) |
| Stage 3 | 数据与 Scaling | [VLA 开源复现全景 2025](../wiki/overview/vla-open-source-repro-landscape-2025.md) |
| Stage 4 | 部署与整合 | [Xiaomi-Robotics-0](../wiki/entities/xiaomi-robotics-0.md) |
| Stage 5 | 进阶方向 | [ENPIRE](../wiki/methods/enpire.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [模仿学习](depth-imitation-learning.md) — VLA Stage 1 重叠的 BC/ACT/DP 底座
  - [WAM](depth-wam.md) — 出动作前显式预知世界
  - [导航](depth-navigation.md) — 导航 VLA / VLN
  - [具身数据](depth-embodied-data.md) — 跨具身语料与配比
  - [ICL](depth-icl.md) — 不动权重的上下文适应
  - [模型架构](depth-model-architecture.md) — 横切视角：token 化方案、动作头形式与时延预算怎么选
  - [扩散与流匹配策略](depth-robotics-diffusion-dit-flow.md) — DP / DiT / Flow Matching 动作生成演进专题
  - [跨本体迁移](depth-cross-embodiment.md) — 统一动作–状态接口与多本体混训机制
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — 在 S2/Harness 中调度、编排、监控并验证冻结 VLA 技能（本路线提供 S1 动作策略，Agentic Robotics 负责任务编排与恢复）
  - [RSI 递归自我改进](depth-rsi.md) — 真机部署后的持续自改进与验证锚闭环
- 机载部署的待核读案例：[OpenFlyV2](../wiki/entities/paper-openflyv2.md)。比较动作块更新频率和全链路时延前，还需核对 arXiv v3 的补充材料 S1–S7 与逐试验记录。

## 参考来源

- [VLA](../wiki/methods/vla.md) 与 [VLA 知识链汇总](../wiki/overview/hub-vla.md)
- [VLA 开源复现全景 2025](../wiki/overview/vla-open-source-repro-landscape-2025.md)
- "RT-2: Vision-Language-Action Models" (Brohan et al., 2023) — VLA 概念确立
- "π0: A Vision-Language-Action Flow Model" (Black et al., 2024) — flow matching 动作专家代表
- "OpenVLA: An Open-Source Vision-Language-Action Model" (Kim et al., 2024) — 开源 VLA 与 OXE 跨本体路线
- [GlanceWAM / VLA Crew 10 篇技术地图（2026-08-30 策展）](../wiki/overview/glancewam-vla-crew-10-papers-technology-map.md)
