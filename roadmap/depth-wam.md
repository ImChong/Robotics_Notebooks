# 世界–动作模型（WAM）

**首屏导读**：

- **为谁**：想让策略在出动作前显式预知世界会怎么变的人。
- **路径**：Stage 0–5 · 边界与族谱 → 世界模型基座 → Cascaded / Joint 分支 → 部署职责三分 → 数据与评测。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与 [VLA 纵深](depth-vla.md)构成"反应式语义策略 / 前向耦合策略"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　能读取仿真物体位置和动作时刻即可开始。读[世界动作模型](../wiki/concepts/world-action-models.md)，画出预测结果在哪一步改变了动作选择。
- **任务选读**　练评测先做[同回合取放对照](#lab-d35)（T3），排除未执行的动作段并记下原因，核查预测误差小但抓取失败的回合。复现模型再选 Stage 2 串联或 Stage 3 联合建模中的一支。
- **研究复现**　沿 [V-JEPA 2](../wiki/entities/paper-vjepa2.md) 从视频表征读到动作条件预测。冻结候选动作、场景与计算预算，只改变预测是否参与筛选，目标移动时成功率会提高吗？
- **带回主线**　将按动作段匹配的误差、按回合统计的成功率和重规划记录交给 [M11](motion-control.md#module-m11)。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>边界与族谱<br/><em>VLA / WM / WAM · Cascaded vs Joint</em>"]
  S1["<b>Stage 1</b><br/>世界模型基座<br/><em>生成式 WM · Model-Based RL</em>"]
  S2["<b>Stage 2</b><br/>Cascaded 主线<br/><em>future plan → action · DeFI</em>"]
  S3["<b>Stage 3</b><br/>Joint 主线<br/><em>双 DiT / 统一去噪 / 潜自回归</em>"]
  S4["<b>Stage 4</b><br/>部署职责三分<br/><em>执行 · 修正 · 筛选 + 接触/几何</em>"]
  S5["<b>Stage 5</b><br/>数据评测与进阶<br/><em>人机共训 · 导航 · 安全一致</em>"]

  S0 --> S1
  S1 --> S2 --> S4
  S1 --> S3 --> S4
  S4 --> S5
  Replay["仿真取放记录"] -. "只练评测" .-> S5

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是已理解 VLA / 模仿学习动作头、想进入 **世界预测与动作联合建模** 的人——主战场是操作、移动操作、导航与接触丰富任务
- WAM 解决 **前向后果耦合**：动作生成必须依托对未来世界的显式（或等价）前向预测；它不替代语言语义接地，那是 [VLA 纵深](depth-vla.md) 的主题，也不替代全身运动先验，那是 [BFM 纵深](depth-bfm.md) 的主题
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么
- Stage 2 与 Stage 3 是两种建模路线，可选一支进入 Stage 4；对比阅读不意味着 Joint 必须在 Cascaded 之后实现。独立世界模型 + 搜索、仅训练期未来监督也作为边界对照，不能仅凭出现 future loss 就归为 WAM。
- 已有一条可回放的取放基线，可从 [M11](motion-control.md#module-m11) 直接练[预测与执行配对](#lab-d35)，再回 Stage 2 或 3 选择复现对象。

**和主路线的关系：**
- 本路线是主路线 L5（RL 与模仿学习）之后偏"世界模型 × 策略"的进阶方向；Stage 0–1 与 [VLA 纵深](depth-vla.md) Stage 0 / Stage 5 方向 B、以及 [Generative World Models](../wiki/methods/generative-world-models.md) 高度重叠
- 若目标是"听懂指令的桌面 VLA"，先走完 [VLA 纵深](depth-vla.md) Stage 0–2，再从本路线 Stage 0 切入即可
- 若目标是人形 loco-manip 上的实时 Joint WAM，读完 Stage 3 后接 [Loco-Manipulation 纵深](depth-loco-manipulation.md) 与 [BFM 纵深](depth-bfm.md) 的低层接口

---

## Stage 0 边界与族谱：什么是 / 不是 WAM

**先钉死 \(p(a\mid o,l)\)、\(p(o'\mid o,a)\)、\(p(o',a\mid o,l)\) 三张表，再读论文，否则"带 world-model loss 的 VLA"会全部被误标成 WAM。**

### 前置知识
- Python + PyTorch 熟练
- [VLA 纵深](depth-vla.md) Stage 0–1 水平（知道 BC / action chunking / 生成式动作头）
- 对 Transformer / 扩散或流匹配有使用级直觉

### 核心问题
- VLA、独立世界模型、WAM 各自建模什么分布？边界判据是什么
- Cascaded WAM（`future plan → action`）与 Joint WAM（`future + action`）的模块边界与主要张力
- 为什么"训练时学未来视频 ≠ 推理时必须逐帧生成视频"

### 推荐做什么
- 精读概念页与综述摘要，画一张"VLA / WM / Cascaded WAM / Joint WAM"对照表（对象分布、推理路径、延迟来源）
- 从 [Awesome-WAM](../wiki/concepts/world-action-models.md) / OpenMOSS 列表挑 3 篇，各用一句话归入 Cascaded 或 Joint

### 推荐读什么

- [World Action Models（WAM）](../wiki/concepts/world-action-models.md) — 概念枢纽
- [VLM / VLN / VLA / VLX / 世界模型分类学](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)
- [视频生成工作流 vs 交互式世界模型（技术边界）](../wiki/comparisons/video-generation-workflow-vs-interactive-world-models.md) — 区分训练期视频增扩工具链与推理/联合建模的交互式世界–动作模型
- [MAGI-2](../wiki/entities/magi-2.md) — 作为通用音视频生成的边界对照，公开推理和权重不等于得到可训练机器人的许可或动作条件模型。
- [Query：具身大模型家族分类学闭环](../wiki/queries/embodied-fm-taxonomy-loop.md) — WAM 对应五层闭环的 **⑤ 推演层 · 联合建模**
- Wang et al., *World Action Models* — [arXiv:2605.12090](https://arxiv.org/abs/2605.12090)
- Lu et al., *World-Action Models for Robot Learning and Control: A Survey* — [arXiv:2609.16074](https://arxiv.org/abs/2609.16074) · 站内 [RCL 综述实体](../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md) + [Awesome 564 条技术地图](../wiki/overview/rcl-awesome-wam-technology-map.md)
- [ICLR 2027 机器人 VLA/WAM 研究现状](../wiki/overview/iclr-2027-robot-vla-wam-state.md) — 基于 1,162 篇投稿与公开技术报告梳理 VLA/WAM 范式走势与评测口径
- [TOVS：仅训练时使用未来视频监督](../wiki/entities/paper-training-only-video-supervision.md) — 边界对照：训练学习未来、部署只生成动作
- [Seoul World Model 2](../wiki/entities/paper-seoul-world-model-2.md) 与 [ABot-World-0.5](../wiki/entities/paper-abot-world-05.md) — 边界对照：前者用地理资料编排观察路径，后者评视频交互一致性，均用于区分视频世界模型与可执行机器人 WAM

### 学完输出什么
- 能一句话说清 WAM 是什么、不是什么（相对 VLA 与外挂仿真）
- 拿到一篇新论文能放进 Cascaded / Joint（或"仅 VLA + 辅助 loss"）的正确格子

---

## Stage 1 世界模型与动力学基座

**WAM 的"世界侧"建在这一层上：没有可动作条件的前向动力学，联合建模无从谈起。**

### 前置知识
- Stage 0 内容
- 了解模型基 RL 的基本故事（想象 rollout → 规划 / 策略改进）

### 核心问题
- 生成式世界模型（视频 / 潜空间）预测什么、不预测什么；与可执行控制还隔着哪些工程约束
- 经典 Model-Based RL / planning 与综述定义的 Cascaded WAM 差在哪里（外部引擎 vs 学习策略的一部分）
- 机器人世界模型训练闭环的三条能力接口：策略内预测 / 学习型模拟器 / 可控视频

### 推荐做什么
- 读一篇生成式 WM 与一篇策略内 WM，对比"是否参与动作条件化"
- 在纸上画出一条 Cascaded 管线的信息流：观测 → 未来表征 → IDM / 动作头 → 控制

### 推荐读什么

- [Latent Space Programming](../wiki/entities/latent-space-programming.md) — Stage 1 冻结生成模型的推理期表示干预，区分物理视频分数、仿真动作验证与真机部署；作者技术博客已读，论文/模型代码待发布。
- [ViDecide：因果视频状态转移与视觉 EOS](../wiki/entities/paper-videcide.md) — Stage 1 视频规划边界对照：逐段回放验收、失败噪声纠错，RoboTwin-Plan 78% 为生成视频 SSR，尚未接通可执行动作。
- [SimDist：仿真蒸馏世界模型与快速真实适应](../wiki/entities/paper-simdist.md) — 将仿真专家及混合质量轨迹蒸馏到规划型潜世界模型，在真实数据上冻结表征奖励价值与策略先验，仅微调潜动力学。（规划型潜世界模型基座，不是直接联合生成动作与视频的 WAM。）
- [GenieDrive](../wiki/entities/paper-geniedrive.md)：先预测受控4D占用，再生成多视角视频的世界模型；区分占用预测、视频吞吐与实际控制接口。
- [DexWLA](../wiki/entities/paper-dexwla.md) — 训练期引入语言、视觉、触觉与三维世界监督，部署移除辅助预测头；关注动作推理与控制节拍。
- [DualWM](../wiki/entities/paper-dualwm.md) — 同一网络先出特征供规划，按需继续生成视频；区分它与直接输出动作的 WAM。
- [Pelican-Sim 2.0](../wiki/entities/paper-pelican-sim-2-0.md) — 区分可组合视觉条件的视频仿真与直接输出控制的策略。
- [Generative World Models](../wiki/methods/generative-world-models.md) · [Model-Based RL](../wiki/methods/model-based-rl.md)
- [DECODE](../wiki/entities/paper-decode-long-video.md) — 以视频自蒸馏缓解长期视觉漂移，注意合理运动变化与误差区分，不视作动作条件物理预测。
- [Learning to Drive from a World Model](../wiki/entities/paper-sa-2504-19077-learning-to-drive-from-a-world-model.md) · [openpilot 1.0](../wiki/entities/commaai-openpilot.md) — 离线训练世界模型与在线因果策略分离；开环预测、闭环仿真、真实 L2 使用分别评价。
- [Spatial Intelligence Handbook](../wiki/entities/paper-spatial-intelligence-handbook.md) — 选读 §2.2、§8.6.4、Ch15–16；从统一空间状态到动态干预评测，662 页原文全书尚未通读。
- [机器人世界模型训练闭环 taxonomy](../wiki/overview/robot-world-models-training-loop-taxonomy.md)
- [2026 开源世界模型 11 项技术对照](../wiki/comparisons/open-source-world-models-11-2026.md) — Stage 1 的横向选型入口；区分可玩视频、可执行引擎、3D 世界资产与 latent 想象模型，避免把视觉生成当作物理控制。
- [LeCun 2022 自主智能架构提案](../wiki/entities/paper-lecun-autonomous-machine-intelligence.md) — JEPA/H-JEPA 的原始概念及 Mode-1/Mode-2 的 MPC 与策略关系；这是理论提案，不是真机实验。
- [I-JEPA](../wiki/entities/paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md) — 同一静态图像可见 context→目标 latent；区分教师完整编码、EMA 和公开 Smooth L1。
- [V-JEPA 2024](../wiki/entities/paper-vjepa.md) — 时空块遮挡与冻结视觉探针，先建立视频表征与动作条件预测之间的边界。
- [V-JEPA 2 / 2-AC](../wiki/entities/paper-vjepa2.md) — 视频表征预训练、机器人动作条件后训练与图像目标 CEM 规划的分阶段基座；不是仅凭视频预训练即可直接控制机器人。
- [Xbotics 第20讲：世界模型与数据飞轮](../wiki/entities/xbotics-handbook-lecture-20.md) — 区分观测预测、动作条件模型和 WAM，走读 checkpoint 评测。
- [Beyond Pose Control](../wiki/entities/paper-beyond-pose-control-ultrasound.md) — 超声世界侧对照：用探头平面几何与显式解剖先验生成观察，不输出控制；区分重访此前内容和复现真实解剖。
- [WorldReforge](../wiki/entities/paper-worldreforge.md) — 用仿真失败轨迹校准动作条件未来预测，区分视频观感、可见点运动与动作响应。
- [WorldFlow：联合视频与 3D 运动预测](../wiki/entities/paper-worldflow.md) — **Stage 1 世界侧/几何预测对照**：MoT 联合生成视频和查询点 3D 位移，轨迹可作为下游操作规划参考，但不直接输出 robot action，故不是 Joint WAM；官方训练/推理代码待发布。
- [Doppel：渲染机器人再预测未来](../wiki/entities/paper-doppel.md) — Stage 1 世界侧对照：输入相机对齐渲染与配置轨迹，输出视频而非动作；先核对外参方向，再分开读整帧、运动物体区和策略闭环指标。
- [V-JEPA 2.1](../wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md) — dense context loss、深层监督和图像/视频 tokenizer；固定 CEM 预算考察几何感知对控制的净贡献。
- [LeWorldModel（LeWM）](../wiki/entities/paper-lewm.md) — 用 SIGReg 稳定端到端潜动力学的训练，用 CEM 搜索动作序列。比较规划速度时对齐模型与求解预算。
- [Temporal Straightening](../wiki/entities/paper-temporal-straightening.md) — 在 JEPA 世界模型训练时加局部潜轨迹曲率正则，改善欧氏距离对测地线距离的近似及梯度规划条件数（MIT 已开源，含 `UPDATES.md` 复现对照）。
- [PALM（潜空间多重打靶规划）](../wiki/entities/paper-palm-multiple-shooting-wm.md) — 面向高维学习潜动力学的一阶增广拉格朗日多重打靶规划器，缓解单次打靶误差累积与局部极小（与表征拉直正交；截至 2026-12-29 官方代码待发布）。
- [LG-DKGP](../wiki/entities/paper-lg-dkgp.md) — 与 LeWM 的潜空间规划对照，学习连续动作提议先验来辅助搜索。
- [JEPA4R：单深度点云 4D 潜空间规划](../wiki/entities/paper-jepa4r-2611-19771.md) — 以公制点云和 action-conditioned JEPA 预测构建空间世界模型；训练/规划使用几何潜状态，不等于视频生成式 Joint WAM。
- [反事实世界模型](../wiki/entities/paper-counterfactual-wm-2611-24778.md) — 从已观测的后继搬运同一事件的扰动残差，区分事后反事实与未来滚动规划。
- [PixVid：逐帧像素视频生成](../wiki/entities/paper-pixvid-back-to-pixels.md) — 作为视频世界模型的**逐帧渲染架构对照**：像素 patch + 因果 detailer 消除时空 VAE 的块级动作等待；测的是相机控制到屏幕延迟，不是机器人动作头或物理一致性。
- [X-World 1.6](../wiki/entities/paper-xworld-1-6.md) — 驾驶策略在七相机生成环境中做闭环失败复现；世界模型接收动作、输出观测，不是 Joint WAM。
- [T2-z：测试时环境潜变量](../wiki/entities/paper-t2-z-environment-latents.md) — 冻结视频世界模型，用独立交互拟合 32 维 z，再评价候选动作；区分仿真与真机结果，以及适配与视频生成开销。
- [SADL：JEPA 表征坍塌的供需几何](../wiki/entities/paper-sadl-2611-21596.md) — Stage 1 训练稳定性：以 H 的激励和传输供给匹配 Z 的需求，补足 BN projector 的上游坍塌盲区；并非独立 WAM 动作头。
- [LpWM](../wiki/entities/paper-lpwm.md) · [INTACT](../wiki/entities/paper-intact.md) — 分别审计稀疏潜码与意图到动作读出，比较表示、搜索预算与因果历史协议，避免将所有 latent 世界模型视为同一种控制接口。
- [ChangeJEPA](../wiki/entities/paper-changejepa.md) — 从完整隐状态转为少量任务几何变化，固定候选预算验证排序与重测反馈；不是联合动作头。
- [Fast LeWorldModel](../wiki/entities/paper-fast-leworldmodel.md) — 动作前缀并行预测和 CEM 耗时拆解；[RoboJEPA](../wiki/entities/paper-robojepa.md) — 固定 V-JEPA 2.1 表征、规模律和图像目标多 GPU 规划的对照支路。
- [SLIM-0.5B](../wiki/entities/paper-slim-05b.md) — 边界对照：Stage-1 IDM/FDM 塑形预测槽，Stage-2 与推理不显式预测未来观测；按本文 Stage 0 的判据，不作为 `future plan → action` 的直接示例。受控 H100 模型推理为 60.6 ms / 增量峰值 4.26 GiB，不能与网页端到端部署数字混用
- [τ₀-World Model（τ0-WM）](../wiki/entities/tau0-world-model.md) — 联合预测 + 测试时修订的对照实例
- [PhysisForcing](../wiki/entities/paper-physisforcing.md) — 训练期分层物理对齐（像素级轨迹 + 语义级 token 关系），推理零额外开销："视频保真 ≠ 物理可信"的正面解法
- [PhysMani](../wiki/entities/paper-physmani-dynamic-manipulation-world-model.md) — 在线学习的无散度 3D Gaussian 速度场世界模型与 future-aware 策略并行耦合，面向快速动态目标操作（ECCV 2026）
- [Xiaomi-Robotics-U0](../wiki/entities/xiaomi-robotics-u0.md) — 38B 统一自回归世界基础模型：T2I/X2I 与多视角具身场景生成/迁移/操纵视频共训，不内置策略头，作为下游 VLA 的合成数据引擎——「视觉逼真≠动作可推断」的直接例证
- [Xiaomi-Robotics-U1](../wiki/entities/paper-xiaomi-robotics-u1.md) — 世界侧数据增强：同步生成或编辑头部和双腕画面，离线后训练 XR-1；U1 不输出动作，也不参与部署时控制。
- [Looped World Models（循环世界模型）](../wiki/entities/paper-sa-2606-18208-looped-world-models.md) — **Stage 1 世界侧架构对照**：同一动作步内共享 Transformer 迭代细化潜状态、延迟解码末态；原文主要验证文本世界预测，非已部署机器人 Joint WAM。
- [Loop4D：4D VAE + 循环扩散 Transformer](../wiki/entities/paper-loop4d.md) — **Stage 1 几何视频预测对照**：接收首帧 RGB-D 与语言指令联合预测未来 RGB 与相机系 XYZ 点图，循环发生在单步去噪内部，不包含机器人动作头
- [ODEWorld](../wiki/entities/paper-odeworld.md) — PT-Flow 在物理时间上学 latent ODE 速度场，JVP 一阶监督 + 动力学解耦缓解 JEPA 坍塌；LIBERO 长程视频 PSNR 19.46，AgileX+X-VLA 55%→80%；推理与权重已开源
- [Hydra-0](../wiki/entities/paper-hydra-0.md) — 用图像平面稀疏 action flow 作跨具身 WM 条件，robot EPE −90.4%、RoboLab 开环 r=0.96；2,202 h 训练；确认未开源
- [CausalWM](../wiki/entities/paper-causalwm.md) — Aether AI 具身世界模型：按「光流 → XYZ 点图 → 未来 RGB」显式因果链生成
- [TC-WM（任务中心世界模型）](../wiki/entities/paper-task-centric-world-models.md) — 冻结 DINOv2 嵌入线性压成紧凑潜变量，面向任务相关而非像素重建
- [CD-LAM](../wiki/entities/paper-cd-lam.md) · [SCAR](../wiki/entities/paper-scar-continuous-action.md) — 潜动作模型去混杂 / 把动作作为视觉变化的独立因子，缓解世界模型「逼真但不听动作」
- [H-JEPA 视觉规划](../wiki/entities/paper-h-jepa-visual-planning.md) — 多时间尺度 action-conditioned JEPA 潜空间 + 由高层子目标到低层动作的分层规划
- [DreamTrue](../wiki/entities/paper-dreamtrue-action-faithful-world-model.md) — 离线几何校准对齐图像空间动作条件，反事实后训练扩大交互覆盖，具身视频奖励模型做 RL 后训练
- [AD-E2E-JEPA](../wiki/entities/paper-ad-e2e-jepa.md) — 动作条件 JEPA 世界模型（冻结 DINOv3 + SIGReg 投影器），无策略训练的目标条件规划（端到端自动驾驶，对照人形/操作 WM）
- [D-JEPA](../wiki/entities/paper-d-jepa-decision-aligned-latent-world-model.md) — 用实际执行结果学习候选未来之间的关系，修正潜在距离与任务成败不一致的问题，让世界模型选对能成功的动作。
- [DR-WM](../wiki/entities/paper-dr-wm.md) — 以真实机器人动作—响应校准空间地形物理，在 Genesis 中预测动作造成的运动与相机轨迹，再生成未来观测并迭代更新地形；用于导航候选动作比较与 VLM 选路。
- [Murea-InWorld](../wiki/entities/paper-murea-inworld.md) — Murea-InWorld 将显式世界状态 Agent（Murea-Mind）与视听生成器 Murea-Fast 组合成互动故事闭环；Mind 与 Fast 推理代码已开源，Fast 权重已发布，报告中的 Murea-Pro 开放状态未确认。
- [EdenLive](../wiki/entities/edenlive.md) — EdenLive 将上游引擎的状态推进与生成式画面渲染分开：根据参考视频、目标首帧和文本提示生成实时视觉流；官方开放实时推理代码及 5B / 14B 权重，也将机器人视角数据增强列为用途。
- [Code World Model 2.0 / Invoker-Render](../wiki/entities/code-world-model-2-invoker-render.md) — 结构化 Proxy 定相机/物体运动，首帧与文本管外观，因果四步流式 DiT 渲染；与 EdenLive 并读，**非机器人动作策略**。
- [ABot-PhysWorld](../wiki/entities/paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md) — 高德 AMAP CV Lab 基于 14B Wan2.1-I2V 的交互物理世界模型（约 300 万条均衡视频 SFT + 物理清单 Diffusion-DPO + VACE 并行上下文块 A2V 注入与零样本基准 EZSbench；部分 A2V 推理脚本尚标占位权重且仓缺 LICENSE）。
- [DreamX-World 1.0](../wiki/entities/paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md) — 高德基于 Wan2.2-TI2V 5B 的通用交互世界模型，以 E-PRoPE 相机编码、几何检索重访记忆、组合事件微调与 Causal Forcing + DiffusionNFT 实现最高 16 FPS 长程交互（`AMAP-ML/DreamX-World` Apache-2.0 推理代码与 MIT 权重已公开）。
- [潜在动作模型（Latent Action Model）](../wiki/concepts/latent-action.md) — 将驱动观测变化的过程表示为低维向量或离散 token，理解无动作标注视频预训练的核心抽象
- [VR4WAM：世界动作模型的视觉表征受控研究](../wiki/entities/paper-vr4wam.md) — 蚂蚁灵波固定 WAM 架构逐项更换状态空间，分离视觉表征与网络规模的真实贡献（`robbyant-research/VR4WAM` MIT 已开源）
- [VLD-WAM：用视觉潜动态学习机器人动作](../wiki/entities/paper-vld-wam.md) — 蚂蚁灵波以视觉特征时间差分替代像素未来视频生成来训练操作策略（`robbyant-research/VLD-WAM` 已开源）

### 学完输出什么
- 能解释"视频保真度高"为何不等于"动作可推断 / 可闭环"
- 一份"世界侧指标 vs 策略侧指标"双清单初稿

---

## Stage 2 Cascaded WAM：先计划未来，再解码动作

**模块清晰、便于分别迭代世界路径与策略头；主张力是两阶段信息瓶颈与对齐。**

### 前置知识
- Stage 1 内容
- 理解逆动力学（IDM）与"由未来表征反推动作"的直觉

### 核心问题
- Cascaded 的典型分解：`future plan → action`；未来载体可以是像素、流、深度、潜向量或 token
- 为什么弱化逆向模块会成为整条链路瓶颈（DeFI 对 VPP 类路径的批评）
- 解耦预训练（不同数据源上的前向 / 逆向）再耦合，解决什么问题

### 推荐做什么
- 对照 DeFI 的 GFDM + GIDM，画一张"数据源 × 预训练目标 × 下游耦合"表
- 任选一篇 Cascaded 论文，标出推理时是否仍生成完整未来视频

### 推荐读什么

- [Ψ0.1](../wiki/entities/paper-psi-01.md) — 异步生成 2.4 秒后的目标图，再由 VLA 与 SONIC 执行；和不在部署时生成未来图的路线对照。
- [mimic-video 论文与实现](../wiki/entities/paper-sa-2512-15692-mimic-video-video-action-models-for-generalizabl.md) — 在冻结视频主干上读取中间潜表示，动作解码可绕过完整视频生成。
- [VTA：用视觉想象指导闭环操作](../wiki/entities/paper-visual-thought-action-model.md) — 每个语义事件先生成视频并编译缓存；事件内复用计划记忆做 15 Hz 闭环控制。区分边界等待与动作专家前向。
- [DeFI（解耦动力学 VLA）](../wiki/methods/defi-decoupled-dynamics-vla.md)
- [Rhoda DVA / Mobile DVA](../wiki/entities/rhoda-direct-video-action.md) — 因果未来视频经 IDM 转动作的闭源 Cascaded 产业样本；Mobile 扩展为机械臂 + 底盘统一闭环，读实验时区分公司自报与开源复现。
- [World Action Models](../wiki/concepts/world-action-models.md) 中 Cascaded 小节
- [SwiftWAM](../wiki/entities/paper-swiftwam.md) — 看稀疏远端槽如何影响每轮滚动的近端计划，再追踪语言盲 Flow-IDM 如何把计划和腕部观测转成动作。
- [Being-M0.7（人形潜空间 World–Action Model）](../wiki/entities/paper-being-m07-humanoid-latent-wam.md) — Cascaded WAM 人形实例：人中心 video-motion 先验预训练 + future-conditioned action expert，三阶段训练与门控视觉预测上下文；新版 SIMPLE 合计最高，G1 真机与 GR00T-N1.6 并列
- [μ₀：三维交互轨迹世界模型](../wiki/entities/paper-mu0-wm.md) — Stage 2 的级联运动先验对照：冻结视频预训练的 Trace Expert，下游动作专家使用一次部分去噪特征；并非动作与未来联合预测，目标本体仍需动作监督。
- [TrAct（视觉轨迹桥接控制与预测）](../wiki/entities/paper-tract.md) — VLAT 在 π₀.₅ 上联合采样动作–轨迹对，TWM 轨迹条件世界模型滚未来视频，VLAC 选最高分 rollout 执行；2D 轨迹作具身无关中间接口，LIBERO-INTEGRAL 27%→55%、真机 49%→76%；代码已公开，检查点及部分数据仍缺
- [LVP（Large Video Planner）](../wiki/entities/paper-sa-2512-15840-lvp-large-video-planner-enables-generalizable-ro.md) — 大规模视频规划器先预测跨场景未来动作视频，再由光流追踪与位姿重定向解算可执行轨迹；`buoyancy99/large-video-planner` 已开源推理与视频生成管线
- [动作后果技术地图](../wiki/overview/robot-world-models-action-consequence-technology-map.md) — 与 Joint / 部署横切对照

### 学完输出什么
- 能画出 Cascaded WAM 的模块边界，并指出对齐失败时通常坏在哪一环
- 一份"何时选 Cascaded vs Joint"的选型便签（延迟、可解释性、数据可分训）

---

## Stage 3 Joint WAM：共享骨干下联合预测未来与动作

- [WeaveWAM](../wiki/entities/paper-weavewam.md)：31B稀疏视频与动作分支，动作条件未来和独立视觉目标，单5090选择性量化。

**耦合更紧、一致性目标更直接；主张力是推理延迟、训练目标设计与多模态扩展。**

### 前置知识
- Stage 1 内容；Stage 2 用于对比模块边界，非本阶段必修
- 了解双 DiT / MoT / 流匹配联合去噪的基本结构（可用 DiT4DiT 作模板）

### 核心问题
- Joint 族的几种工程形态：双 DiT（Video + Action）、统一扩散去噪、潜自回归 observe–act–update
- 为什么许多 Joint WAM **训练时**视频协同监督，**推理时**可 action-only / 固定 flow 步单次前向
- 人形 loco-manip、移动操作、导航各自怎么选动作表示（motion token / latent action / waypoint）

### 推荐做什么
- 精读 DiT4DiT 或 MotionWAM 之一，画出 Video DiT ↔ Action DiT 的条件路径与推理时延分解
- 对照 ABot-M0.5 的 Dream Forcing：解释自生成视频 latent 上训逆动力学在对齐什么

### 推荐读什么
- [OpenHumaniom](../wiki/entities/openhumaniom.md) — Qwen3.5 条件 + LTX 视频与两路动作专家；48步30Hz真机轨迹由独立全身控制器跟踪，RTC、延迟及不同数据口径单列。

- [Motion World Models](../wiki/entities/paper-motion-world-models.md) — 共享骨干联合预测 RGB、像素运动和相对深度，直接利用内部特征生成动作块，不在控制时解码未来视频。
- [V-JEPA Policy](../wiki/entities/paper-vjepa-policy.md) — 冻结 V-JEPA 2.1 表征、预测器 KV 与流匹配动作专家联合训练，注意无动作标签预测预训练与下游示范的边界。

- [Mira-Action](../wiki/entities/paper-mira-action.md) — CCM 与 RGB 共用视频骨干；注意规范表面坐标、几何反解和发布 ALOHA 14维绝对目标的边界。

- [ImageWAM：图像编辑与动作联合](../wiki/entities/paper-rcl-2606-19531-imagewam-do-world-action-models-really-need-vide.md) — 与视频预测目标对照，测量单帧未来表示能支持哪些动作。
- [ζ0](../wiki/entities/paper-zeta0.md)：视觉与实测关节轨迹联合学习，双响应传递让前瞻隐变量服务于动作块生成。
- [DiT4DiT（双 DiT 联合 VAM）](../wiki/entities/paper-dit4dit-video-action-model.md)
- [JEPA Dots 2](../wiki/entities/paper-jepa-dots-2.md) — 分离动力学历史和任务查询，共享预测与动作骨干；部署直接动作生成，勿与在线预测筛选混同。
- [地平线 HWM-0](../wiki/entities/hwm-0.md) — VLM 条件连接双专家；动作单向读取视频 K/V，不等待 RGB 解码。项目页评测与旧版 Preview 权重分开阅读。
- [MotionWAM（人形 loco-manip · 实时 WAM）](../wiki/entities/paper-motionwam-humanoid-loco-manipulation-wam.md)
- [ABot-M0.5（移动操作 · latent action + Dream Forcing）](../wiki/entities/paper-abot-m05-mobile-manipulation-wam.md)
- [Being-H0.7（第一视角预训练隐式 WAM）](../wiki/methods/being-h07.md) — 训练期未来观测后验对齐可学习 Latent Queries，推理期 3–4 ms/step、零像素生成
- [Cosmos 3](../wiki/entities/cosmos-3.md) — 平台级 Joint / 多任务 I/O 对照
- [FoveaWAM：角色感知 4D 动态操作 WAM](../wiki/entities/paper-foveawam.md) — **Stage 3 空间聚焦 Joint WAM**：精细预测留给目标物体执行位姿、周围预测稀疏 3D 流、静态背景沿用当前帧
- [Kinvas](../wiki/entities/paper-kinvas.md) — 相机射线与FK夹爪表面编码联合未来RGB/动作；对照标定、裁剪、附加token与真机空间泛化。
- [EponaX：真实道路驾驶 WAM](../wiki/entities/paper-eponax.md) — 六相机与结构化导航共享表征，未来视觉/深度/语义只作训练监督，车端仅解码轨迹；对照 NAVSIM 与实车人工干预。
- [HOG-WAM](../wiki/entities/paper-hog-wam.md) — 以未来帧方向梯度直方图作为训练期结构监督，部署时保留动作路径。
- [Language-Forcing](../wiki/entities/paper-language-forcing.md) — 对齐动作条件的未来视觉 token 与离线任务进度语义，部署保留 action-only；对比正确配对和跨轨迹打乱。
- [Entangle](../wiki/entities/paper-entangle-2611-28732.md) — 用人类示范视频作为上下文，对照跨任务与跨上下文的世界–动作联合泛化。
- [AR-WAM：视觉框 + 原子动作的 Agent-Ready WAM](../wiki/entities/paper-ar-wam.md) — **Stage 3 轻量 Joint WAM / Agent 接口**：冻结 DINOv3 + 共享专家，动作与视觉/语义前瞻联合去噪；目标框替代文字、长程记忆和重试留给外部 Agent。RoboTwin clean/random 87.2/84.2%，真机 71.7%，仅模型 chunk 推理 14.09 ms。
- [CloudRobo-WM（WM-1.0 / WM1.2 版本核验）](../wiki/entities/cloudrobo-wm.md) — 华为云世界动作模型家族：公开 RoboTwin 适配器与 WM-1.0 checkpoint、官方 WM1.2 DualAct/PPA 宣传和版本归属边界，禁止跨版本误引用。
- [ResWAM：冻结 DINOv3 上的未来视觉残差](../wiki/entities/paper-reswam-2611-19559.md) — 用特征变化代替整帧未来监督，0.5B 双流 DiT 同训动作与未来残差；区分 2.3B 总参数与 92.7 ms 真机延迟。
- [WATO：可微优化训练联合 WAM](../wiki/entities/paper-wato-2611-17626.md)：通过世界模型动力学约束优化回传任务目标，区分训练求解与推理采样。
- [MAWAM：多智能体联合世界–动作模型](../wiki/entities/paper-mawam-coordinated-manipulation.md) — **Stage 3 多机器人扩展**：共享跨智能体注意力联合生成各机器人私有未来视图与动作；分开核对角色归属、团队未来监督、四臂交接消融和推理时延。
- [星海图 G0.7](../wiki/entities/paper-galaxea-g07.md) — **Stage 3 长上下文 Joint WAM**：联合训练、真实观测滑窗 KV、同检查点 Fast/IDM；用 BF16 同配置拆开推理路径和 FP8 优化收益。
- [InternW0-Δ（Causal Imprint / 20K+ h 异构数据）](../wiki/entities/paper-internw0-delta.md) — Joint MoT（视频专家 + 动作专家），训练期 future-feature + Track4World 监督、部署期 action-only 去噪；代码与四类权重已公开，跨本体仍需 adapter 和 post-training。
- [WE-Dream：潜动作预训练与路由注意力的人形 WAM](../wiki/entities/paper-we-dream.md) — **Stage 3 人形 Joint WAM**：从第一视角人视频提取局部变化作潜动作监督并适配 Unitree G1，默认部署只去噪下一动作块；对比同检查点的联合/动作推理路径及服务端时延（`YueWangWE/WE-Dream` MIT 已开源）。
- [Phoenix：学习场景结构表征的 Joint WAM](../wiki/entities/paper-phoenix-mwa.md) — **Stage 3 场景／外观分工**：双教师蒸馏、CS-VAE 因果压缩与 96 通道联合预测；对照固定 WAM 预训练状态的消融以及目标基准后训练。
- [LDS：增强世界动作模型的指令跟随](../wiki/entities/paper-lds-wam-instruction-following.md) — **Stage 3 表征监督对照**：首帧反事实定位塑形中间 token，保留原生 FM 和部署接口；对照选对目标、物理完成与原任务保留。
- [Dexmal DW05（OpenDW）](../wiki/entities/dexmal-dw05.md) — Wan 骨干 + MoT 三专家头联合视频/动作/价值的开源 Joint WAM，含训练/推理全栈与 RoboTwin 2.0 微调评测包
- [Lumo-2（Latent World-Action Model）](../wiki/entities/lumo-2.md) — Qwen3.5-4B 潜空间世界–动作模型，三阶段渐进模态预对齐 + BAR 块解码，真机 22 项挑战全面超 π₀.₅/Fast-WAM
- [Pelican-Unified 1.0](../wiki/methods/pelican-unified-1.md)、[Kairos](../wiki/entities/paper-kairos-native-world-model-stack.md)
- [LingBot-VA / Robbyant](../wiki/entities/robbyant.md) — MoT 交错视频–动作建模 + 闭环 rollout + 异步推理；同公司 World（世界模拟）与 VLA（前馈策略）可并排对照三种输出形态
- [WorldScape Policy 2.0](../wiki/entities/paper-worldscape-policy-2.md) — 事件级 VLM 记忆（三视图检索 + 门控）与视觉短期记忆双通路分工，semantic forcing 对齐；RoboTwin 2.0 94.3%，v3 clean-only 训练下 C2R 63.3%（clean/randomized 均值，Fast-WAM 39.9%），真机跨本体迁移 10–20%→60–70%；代码与预训/后训检查点已公开
- [ω-0](../wiki/entities/paper-omega-0.md) — Wan 未来视觉 latent 监督 + SONIC 全身动作 latent 扩散的人形并发 loco-manip Joint WAM；ω-HOME 40h+/4827 episodes，G1 上 11 任务 Omni 成功率 81.8%，对照 ψ-0 为 44.5%；代码、数据与预训练检查点入口已公开
- [DreamWAM](../wiki/entities/paper-dreamwam.md) — 训练期用 RGB+Flow 联合去噪与 Depth/DINO 门控残差监督 beyond-RGB 未来（外观+运动+几何+语义），推理仍 RGB-only；LIBERO-Plus 69.16%→75.47%、真机视觉扰动 55.6%→74.4%；代码/权重已开源
- [Dyna-2](../wiki/entities/dyna-2.md) — Dyna Robotics 闭源旗舰 WAM：≥1M h egocentric 人视频预训练（零机器人数据），报告人 held-out 与人→机零样本幂律；消融主张 video co-training 是跨具身缩放必要条件；后训练少量机端数据上双臂/灵巧手/半人形；未开源
- [Riemann-1.0](../wiki/entities/paper-riemann-1.md) — 黎曼动力闭源全因果 AR WAM：动作优先再条件化未来视觉；232K+ h 人/UMI/机三阶段课程；RoboCasa365 62.6%（+8.4 vs ABot-M0.5）、天机 Marvin 真机均 85.0% SR；无 arXiv / 未开源
- [FACT](../wiki/entities/paper-fact.md) — 用失败演示的后果监督打破 Joint WAM 的 success bias（只在成功轨迹上训未来，测试时错误动作仍配上"成功未来"）；进度头可选做部署前打分，真机消融显示无失败共训时打分能力显著下降（79%），证明价值头确实吃后果监督；RoboTwin 管线 + HF checkpoint 已开源
- [Motubrain](../wiki/entities/paper-motubrain.md) — UniDiffuser 式 Joint WAM，三流 MoT + H-bridge，50–100 条同本体轨迹即可适配；RoboTwin 2.0 95.8/96.1；官方仓仅 PDF，训练/推理待发布
- [Motubrain 2.0 技术报告](../wiki/entities/paper-motubrain-2.md) — **Stage 3 四流 Joint WAM**：Canonical55 屏蔽缺失动作、视频/动作分采噪声时刻、定向注意力和冻结几何 KV；长程工具编排另见 RSI Stage 4。
- [Motubrain 2.0 公开训练动态](../wiki/entities/motubrain-2-live.md) — 2026-10 至 11 月官方账号阶段公开记录：预训练/后训练/Agent/RSI；仍缺 2.0 可复现源码与完整直播数据，不继承第一代指标
- [Flex-π](../wiki/entities/paper-flex-pi.md) — 6B 多流 Joint WAM，共享冻结 Wan VAE 编码 RGB+pointmap，并联合 DINOv3 特征；流 dropout + CMF 让单 checkpoint 覆盖 56 种流组合；v3 LIBERO-Plus 两模式均 88.6%，真机完成度与全成功率分开；代码、权重与数据已公开
- [GlanceWAM](../wiki/entities/paper-glancewam.md) — 单视频 DiT 内异步稀疏前瞻，想象离关键路径、动作头潜空间 48 ms 解码；RoboCasa 72.2%、LIBERO 99.0%；代码与权重已开源
- [OpenWAM](../wiki/entities/paper-openwam.md) — 模块化 Infra + Study 六项对照提炼预训练三原则；OpenWAM-α Wan2.2-5B + ActionDiT mutual mask；518.5M 帧一阶段 ego+robot 共训；LIBERO 99.3%、RoboTwin2.0-Full 93.60%、RoboDojo 真机 37.6 分/24.4% SR；GitHub + HF 46 检查点已开源
- [ZERITH 2.5：先视觉适配再联合策略学习](../wiki/entities/paper-zerith-v25.md) — 固定 30k 更新预算，先以宽噪声目标域视频做 S1，再让动作分支在 S2 持续读取视频 K/V；适合和 OpenWAM 的联合预训练配方对照，不把 56.70% 消融值混作完整模型 LIBERO-Plus 93.70%。
- [Praxis-1（Runway）](../wiki/entities/runway-praxis-1.md) — 大规模视频生成预训练 + 具身视频/动作联合中训，从共享视频骨干中间特征耦合未来预测与动作块生成；官方已发布模型与推理/微调源码（`runwayml/praxis-1-oss`）
- [MemE-WAM](../wiki/entities/paper-meme-wam.md) — 清华/Spirit AI 等：多尺度时空历史压缩 + 训练期过去/未来潜在转移监督整形历史表达，推理期仅运行 5 步流匹配动作专家；项目页仓库当前仅静态站
- [GRAVIS](../wiki/entities/paper-gravis-world-action-model.md) — 先从真实交互视频学习物理视觉先验，再用统一动作与显式形态条件对齐人类、机器人与便携示教数据
- [Light-WAM](../wiki/entities/paper-rcl-2606-08242-light-wam-efficient-world-action-models-with-sta.md) — 状态感知高效世界–动作模型，以轻量条件化与动态压缩缓解视频 WAM 推理开销；`L1ziang/Light-WAM` 已开源训练与评测脚本
- [RynnWorld-Latent](../wiki/entities/paper-rynnworld-latent.md) — 达摩院以冻结 RynnLAM 提取 608D 3D 连续潜动作经双塔分离与逐潜帧 FiLM/Gate 注入 Cosmos3-Edge（3.37B），在 23 个数据源（6,190 h）无文本预训练后驱动数字遥操作与 RynnWorld-Latent-80M 数据引擎（Apache-2.0 已公开）
- [RynnVLA-002](../wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md) · [RynnUnify](../wiki/entities/paper-rynnunify.md) — 达摩院两条统一架构：`RynnVLA-002` 以 Chameleon 统一未来图像生成与并行连续动作（LIBERO 97.4%），`RynnUnify` 以 Cosmos3 16B MoT + BCPO 选择性路由 + 三阶段 WAM 后训练接通真机执行
- [A Simple World Action Model（FAR）](../wiki/entities/paper-a-simple-world-action-model.md) — Adobe Research 对照基线：冻结预训练视觉编码器并一次前向直接回归动作块，检验已知任务下生成未来视频的真实净增益（`adobe-research/ASimpleWAM` 已开源）
- [Roll-JEPA](../wiki/entities/paper-roll-jepa.md) — **Stage 3 极简端到端 JEPA 对照**：共享编码器 + 双端动作监督 + 4×4 动作块递推潜预测（无 EMA / stop-gradient / 防坍缩正则），23–28M 参数单 RTX 5090 训练，推理期移除预测器（19.88M / 4 ms）；部分开源（LIBERO base 代码 + 数据包已公开，其余基准计划发布）
- [DexWAM：第一视角人类数据驱动的灵巧世界动作模型](../wiki/entities/paper-dexwam.md) — 分离手腕相对运动与手指动作并以相机外参条件化，目标机器人后训练配 RTC 平滑换块（`zhaorw02/DexWAM` MIT 已开源）
- [Kairos 3.2：以指令可转向性扩展世界–动作预训练](../wiki/entities/paper-kairos-32.md) — 让同一执行模型支持整任务、子任务与原子动作指令并在运行中转向切换（`kairos-agi/kairos32` Apache-2.0 已开源）

### 学完输出什么
- 能比较至少两种 Joint 实现（扩散双塔 vs 潜自回归闭环）的延迟与闭环形态
- 一份面向目标平台的"推理是否滚未来视频"决策记录

---

## Stage 4 部署职责三分：执行 · 修正 · 筛选（+ 接触 / 几何）
> **SONIC × GR00T 2 Turbo 实例：** [从 Motion Tracking 到 WAM 的人形双层闭环](../wiki/queries/sonic-gr00t2-wam-humanoid-dual-brain.md) — 在本 Stage 对照 Joint WAM 的高层异频预测、motion token 中间接口、50 Hz 全身跟踪与 1000 Hz 关节伺服，及 state-to-action 延迟口径。


**把"动作发出去以前，世界会怎样变"落到可插拔接口：直接执行、在线修正基础 VLA、或部署前筛选。**

### 前置知识
- Stage 2 或 Stage 3 内容，按所选建模路线进入
- 对真机部署延迟、异步 action chunk 有直觉（[VLA 纵深](depth-vla.md) Stage 4 水平更佳）

### 核心问题
- 三类职责：直接执行（DSWAM）、在线修正冻结 VLA（DynaWM）、潜变量 WM 部署筛选（DreamSteer）
- 接触丰富任务为何需要视觉–触觉联合（VT-WAM）或触觉 WM 作数据引擎（TACO）
- 4D 几何监督何时留在训练期（MECo-WAM）、何时进推理路径（RynnWorld-4D）

### 推荐做什么
- 用 [动作后果分类 01–04](../wiki/overview/wm-action-consequence-category-01-wam-action-prediction.md) 把 12 篇策展工作钉到"执行 / 修正 / 筛选 / 接触 / 几何 / 评估"格子
- 为自己的场景选一类部署接口，写清输入输出与是否冻结基础 VLA

### 推荐读什么

- [MixWorld](../wiki/entities/paper-mixworld.md) — 在既有 VLA 动作候选上用虚实联合训练的独立世界模型做 Best-of-N，属于筛选职责而非联合动作生成。

- [SwiftRTC](../wiki/entities/paper-swiftrtc.md) — 保留 RTC 引导更新，冻结与动作无关的上下文梯度并重叠计算；分开验收端到端时延、动作失效和物理控制节拍。

- [Spec-WAM](../wiki/entities/paper-spec-wam.md) — 提前生成后用当期反馈核验，将块间复用和块内去噪加速分开。
- [MatNWM](../wiki/entities/paper-matnwm.md) — 导航世界模型的候选筛选案例：平均少步推演代价而非追求画面清晰度；不直接预测机器人动作。

- [Φ-WAM：控制相关潜在转移与证据门控](../wiki/entities/paper-phi-wam.md) — 预测未来残差不取代当前观测；门值是预测一致性信号，强相机扰动和执行时延需独立验收。
- [SpecWAM](../wiki/entities/paper-specwam.md)：同一动作草稿用批量教师步骤修正或重绘；定量比较时分开原始基线、算法和执行引擎。
- [SAVE-WAM](../wiki/entities/paper-save-wam.md) — 执行层段级校验，区分成功率恢复、推理重叠与真实回合时长。
- [动作后果技术地图（2026-07 策展）](../wiki/overview/robot-world-models-action-consequence-technology-map.md)
- [DSWAM](../wiki/entities/paper-dswam-dual-system-wam.md) · [DynaWM](../wiki/entities/paper-dynawm-vla-online-correction.md) · [DreamSteer](../wiki/entities/paper-dreamsteer-vla-deployment-steering.md)
- [Cosmos-Latent-Policy](../wiki/entities/paper-cosmos-latent-policy.md) — 对照路线：视频生成器负责训练期监督，部署时动作专家只读查询与视觉状态。
- [CoLa-WAM](../wiki/entities/paper-cola-wam.md) — 紧凑任务感知视觉 token，未来残差监督仅用于训练；对照块生成延迟和实际控制率的差异。
- [RoboWorld4D](../wiki/entities/paper-roboworld4d.md) — 显式几何引导路线：部署持续预测 3D 目标流；分别核对预测、策略及真机节拍。
- **训练期蒸馏的低延迟对照：** [W2A](../wiki/entities/paper-w2a-world-priors-action-models.md) — 用 Cosmos-Predict2 中间层世界先验监督 action DiT，推理时不再运行视频模型；LIBERO 95.9%、A100 预测 55 ms（论文报告）。它不属于部署时执行/修正/筛选三种显式 WAM 接口，适合用来比较「世界知识内化在权重中」与「上线保留世界模型」的延迟及泛化边界；官方算法代码尚未公开（2026-11-16 核查）。
- [VT-WAM](../wiki/entities/paper-vt-wam-visuotactile-contact-rich.md) · [MECo-WAM](../wiki/entities/paper-meco-wam-4d-geometry-cotraining.md)
- [VTAM v2](../wiki/entities/paper-sa-2603-23481-vtam-video-tactile-action-models-for-complex-phy.md) — Stage I 训练视触觉未来预测、Stage II 训练动作专家；推理跳过完整视频去噪，适合比较触觉世界监督与部署延迟。
- [4DTac](../wiki/entities/paper-4dtac.md) — 仿真特权几何监督训练伪触觉 renderer，接入 Flex-π 多流 WAM；区分本体无触觉硬件、预训练触觉先验与真机显著性。
- [DexTacWAM](../wiki/entities/paper-dextacwam.md) — 十指触觉以手指/姿态感知压缩为双手 latent 并预测未来接触演化；对照仅触觉条件化的消融。
- [TouchWAM](../wiki/entities/paper-touchwam.md) — 统一触觉 latent、手关节槽位和机械臂坐标，分开读主真机结果、触觉消融与推理延迟。
- [先排演三维交互，再生成视频](../wiki/entities/paper-rehearsalworld.md)：先获得满足物体结构、抓持记忆和接触约束的 3D 交互轨迹，再把其投影用作 2D 视频生成条件。
- [只在预测可靠时修正动作](../wiki/entities/paper-aegis-vla.md)：用目标和末端轨迹预测提出有限动作修正，再以可靠性门控决定是否应用。
- [nopeworld](../wiki/entities/paper-nopeworld.md) — 冻结视频生成器的物理约束与动作筛选边界。
- [AFFECT：动作响应忠实度训练](../wiki/entities/paper-affect-action-effect-matching.md) — 区分生成逼真与真实动作后果，适合作为执行前模型评估。
- [WAM-Policy：四足生成策略适配与加速](../wiki/entities/paper-wam-policy.md) — OPSD/M-OPD 让生成式策略进入四足全身控制，注意仿真与 Go2 真机落差。
- [GAC：通用动作评审器](../wiki/entities/paper-generalist-action-critic.md) — **Stage 4 部署前筛选边界对照**：仅在拒绝原选时重排固定候选，不生成动作；区分 NAVSIM 恢复、原高分退化和等待评审的 HUGSIM 仿真。
- [ThinkWAM：提议—再思考—精炼](../wiki/entities/paper-thinkwam-2611-21258.md) — 执行前以预测未来与动作残差重新生成动作；两遍推理的真机 101.2 ms 与 LIBERO 153.48 ms 不同口径。
- [SANA-Robot：混合记忆与异步执行](../wiki/entities/paper-sana-robot-2611-28943.md) — 对照有状态策略如何按相位缓冲历史；区分 115 ms/块、30 Hz 真机执行和低位量化折中。
- [WASD（Writing Agents Steer Dreams）](../wiki/entities/paper-wasd-writing-agents-steer-dreams.md) — 推理智能体查看 WAM 预测的未来视频并改写潜变量帧，冻结模型据此生成纠偏动作而不逐帧遥控；项目页仓库当前仅静态站
- [VLA-MBPO](../wiki/entities/paper-rcl-2603-20607-towards-practical-world-model-based-reinforcemen.md) — 将世界模型动力学预测接入 VLA 的实际 MBPO 策略优化闭环；`LAMDA-RL/VLA-MBPO` 已开源模型训练与策略微调流程
- [Touch in the Loop：分层视触觉世界动作模型](../wiki/entities/paper-touch-in-the-loop.md) — 面向富接触操作的分层视触觉 WAM 与 TouchAtlas（32,081 条轨迹 / 26 种接触行为）
- [LeapBot-CE：异步世界动作模型的云边接口学习](../wiki/entities/paper-leapbot-ce.md) — 压缩 K/V 上下文为规划 token，边缘 1.02B 动作专家以当前观测与缓存年龄接地，缓解云边异步延迟（`LeapWM/leapbot-ce` 已开源）
- [Diagnose Before You Distill：免训练诊断 WAM 少步推理](../wiki/entities/paper-diagnose-before-you-distill.md) — 哈佛：在蒸馏之前先诊断扩散/流匹配 WAM 的少步推理瓶颈（arXiv:2612.17052）
- [WM4VLA：用世界模型前视补偿执行时延](../wiki/entities/paper-wm4vla.md) — 用待执行的旧动作块预测新块起始时刻画面，再让 VLA 基于前视画面生成下一动作块
- [接触操作纵深](depth-contact-manipulation.md) — 力 / 触觉工程侧展开
- [PAVE（EBKernel）](../wiki/entities/paper-ebkernel-pave.md) — 训练期未来表征及价值标注离线，在线执行仍四次流匹配，区分匹配数据增益与额外算力。
- [Foresight-JEPA](../wiki/entities/paper-ebkernel-foresight-jepa.md) — 训练时监督因果前瞻查询，部署无目标图；核对目标 token 归一化与重规划时延。


### 学完输出什么
- 一张"我的栈该用执行 / 修正 / 筛选哪一类"的选型表
- 能说清训练期几何监督与推理期 4D 生成的延迟权衡

---

## Stage 5 数据、评测与进阶方向

### 前置知识
- 复现模型时沿用 Stage 4 的部署接口。先练评测时，准备能读出物体位置和执行时间的仿真即可。

<a id="lab-d35"></a>

### 预测对了，这次取放就能成功吗

复用 [M11](motion-control.md#module-m11) 的桌面场景。固定候选生成器、候选数、观测、时限和重规划周期。两组都记录预测，一组只按当前观测选动作，另一组用预测结果选。前一组的预测只写日志，并为双方保留相同计算预算。先用简单运动模型练记录，复现 WAM 时另注明模型、权重和预测实际参与决策的位置。

1. **一段动作一行。** 在执行前保存回合号、决策时刻、选中的动作编号及物体中心在决策后 200 ms 的预测位置。使用同一基座坐标系，以毫米为单位。按这三个标识匹配实际下发序列、起止时间和预测时刻的仿真真值。只给真正执行、期间未改写的动作段计算三维位置误差。未选中的候选若要评分，从同一快照单独回放。
2. **一个回合一行。** 先跑静止目标，再在相同时间移动目标区，另做一组执行延迟。按 [M12](motion-control.md#module-m12) 独立检查是否选对物体、释放并稳定留在目标区。保留超时、接管和中止。中途重规划或缺帧的段标为不可配对，报告原因和可配对段数占比，不能用零误差填补。
3. **核对反例。** 预先规定误差容限，按回合汇总有效段的平均误差，与最终成功或失败交叉计数。没有有效段的回合单列并计入总成功率。若物体一直没被抓起，预测静止也能得到很小的误差。回看夹爪闭合、接触和目标移动的时刻，检查首次偏差。

**T2**　交配对脚本，交换两段的动作编号或删去一帧，检查能否拒绝错误匹配。**T3**　按[同初态配对](depth-embodied-eval.md#lab-d27)报告预测误差、有效覆盖率、任务成功率、重规划次数和超期比例，附一段失败回放。模型只输出动作且无可核验的未来读出时，预测质量标为未测。

**方向 A：人–机数据与世界监督目标**
- [小鹏 WorldGPT：跨六类本体的世界动作模型](../wiki/entities/project-xpeng-worldgpt.md) — 以像素作为多本体共训接口；将教师榜单、跨本体增益、学生闭环验收分开。项目技术报告待发布。
- [FloMo：3D Scene Flow 桥接视频先验与动作](../wiki/entities/paper-flomo.md) — **Stage 5 监督目标对照**：冻结 Wan VAE 把 3D 累计位移映射到视频 latent，联合预测 motion + action；对照 MA/VA/VMA 与去人类视频消融，区分视频预训练与视频预测目标。
- [RynnWorld-Teleop](../wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md) — 达摩院基于 Wan2.2-TI2V-5B 以深度调制 21 关键点手部骨架与因果 4 步 DMD 蒸馏实现单卡 H100 40.0 FPS 实时数字遥操作数据合成（300 Real + 600 Teleop 驱动 π0.5 均值 92.86%，Apache-2.0 已开源）。
- [Act by Drawing](../wiki/entities/paper-act-by-drawing.md) — 把本体状态与 6-DoF 末端动作画成三带宽规范化 Action Panel 拼入 RGB 画布，零动作头纯视频损失统一 9 个异构数据集。
- [GoWAM](../wiki/entities/paper-gowam.md) — 联合预测近期帧与事件对齐子任务完成帧，经联合视频–动作自蒸馏实现部署期零记忆/零生视频（MIT 已开源）。
- [MEO-WM](../wiki/entities/paper-meo-wm.md) — 压缩–处理–解压 V-JEPA 预测器将三视角 FLOPs 降 6×，配动态视角加权 DVW 免子目标求解 U 型抓放。

- 野外 egocentric 人数据如何与机器人遥操作共训；世界预测目标（Pixel / DINO / 3D flow）如何改变具身差距下的增益；纯人预训练是否足以建立跨具身缩放律
- 关键词：[阿里巴巴（Alibaba）](../wiki/entities/alibaba.md)、[EgoWAM](../wiki/entities/paper-egowam-egocentric-human-wam-co-training.md)、[Lend Me Your Hands（纯第一视角人数据预训练受控对照）](../wiki/entities/paper-lend-me-your-hands.md)（`kevin2000A/LendMeYourHands` 已开源）、[WAM-TTT（人视频测试时训练 steering）](../wiki/entities/paper-wam-ttt-human-video-test-time-steering.md)、[Dyna-2（1M h 人→机跨具身缩放 · 闭源）](../wiki/entities/dyna-2.md)、[EgoScale](../wiki/methods/egoscale.md)、[模仿学习纵深](depth-imitation-learning.md)

**方向 B：导航与空间决策中的 WAM**
- [NaviWAM](../wiki/entities/paper-naviwam.md) — 共享双流 MMDiT 分离调用 Policy 与 DINOv2 patch 网格 NF 预测，无需动作标注即可借互联网/目标场景视频离线适配。
- image-goal / 空中 VLN 上的 Joint 或自回归 WAM；与经典 VLN / 导航 VLA 的接口
- 关键词：[NavWAM](../wiki/entities/paper-navwam-goal-conditioned-visual-navigation-wam.md)、[WorldVLN](../wiki/entities/paper-worldvln-aerial-vln-wam.md)、[WAMderer](../wiki/entities/paper-wamderer.md)（像素对齐相机射线联合生成走行视频与相机轨迹，`cvlab-kaist/WAMderer` 已开源）、[导航纵深](depth-navigation.md)

**方向 C：评测与安全一致性**
- [Gamma-Brain](../wiki/entities/gamma-brain.md) — 共享多任务 Bench2Dex 仿真评测与作者双手包装视频分开验收；技术架构、真机频率与连续成功率仍缺报告。
- [RoboWM-Bench：世界视频的可执行性评测](../wiki/entities/paper-rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo.md) — 把视频观感、动作提取和仿真执行结果分别评估。
- [WAM 设计要素受控实证](../wiki/entities/paper-wam-design-empirical-study.md) — 六种因果、八种潜表征、四类目标的 ID/OOD 对照；用时序反转和 DROID 离线验证区分辅助世界监督与真实闭环价值。
- [HINT-WAM：未来视频自蒸馏后训练](../wiki/entities/paper-hint-wam.md) — 无 reward 的学生自采样分布监督，比较新任务收益与原任务遗忘。
- 同时看世界侧（保真、物理常识、动作可推断性）与策略侧（成功率、长程、sim2real）；避免单侧代理
- [VLAW：真实失败校准与想象策略改进](../wiki/entities/paper-rcl-2602-12063-vlaw-iterative-co-improvement-of-vision-language.md) — 对照接触物理误判、Qwen3-VL 奖励 FP/FN 和真机策略成功率，强调视觉逼真与物理可信不同；为 WM 辅助策略后训练的边界案例。
- [WorldTruth：评测机器人世界模型能否保留操作失败](../wiki/entities/paper-worldtruth.md) — 检验世界模型是否在失败场景中伪造“看似成功”的视频，将画面质量、动作一致性与失败保真度分项评分
- [AOPSI：用仿真辅助滚动采集改进 WAM](../wiki/entities/paper-aopsi.md) — 在策略失败的仿真场景中借助可访问状态诊断并辅助重试，再用成功轨迹做同策略更新
- [Post-training World Models for Control](../wiki/entities/paper-post-training-world-models-control.md) — 固定无参数 CEM 规划器，用 Hyperscale ES 零阶对偶低秩扰动直接按终端控制误差后训练 WM 权重（标准预算 67%→88%、低预算 28%→55%）。
- [PAVXploreRL](../wiki/entities/paper-pavxplorerl.md) — DiffusionNFT + 定制双流 VJEPA-2 在无真值视频的 OOD 扰动动作上优化 PAV 目标，缓解策略评测高估（已开源）。
- [ForceWorld](../wiki/entities/paper-forceworld.md) — Wan DiT 联合去噪多视角 RGB 与电机电流估计的双臂 12D 外力矩代理，穿模率 65%→5%，力感知策略闭环评测 Pearson r=0.956。
- [State World Models](../wiki/entities/paper-state-world-models.md) — Stateful Harness 将隐藏状态规则演化与冻结视频渲染解耦，WorldState-Bench PairFollow 32%/64%→92%（Apache-2.0 已开源）。
- 关键词：综述评测节、[GigaWorld-1](../wiki/entities/paper-gigaworld-1-policy-evaluation.md)、[SC3-Eval](../wiki/entities/paper-sc3-eval.md)（自一致视频生成作真机 VLA 策略评估器，闭环 Pearson 0.929）、[HarnessEval-W](../wiki/entities/paper-harnesseval-w.md)（LLM harness 接交互式世界模型评测，Intentional 排序与人类 ρ=0.93）、开放挑战（想象未来与真实执行的因果一致）

**方向 D：与 VLA / BFM / 移动操作整机栈汇合**
- 高层语义仍可走 VLA；全身协调走 BFM；WAM 提供后果耦合或部署筛选层
- 关键词：[VLA 纵深](depth-vla.md)、[BFM 纵深](depth-bfm.md)、[Loco-Manipulation 纵深](depth-loco-manipulation.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | VLA / WM / WAM 边界与族谱 | [World Action Models](../wiki/concepts/world-action-models.md) |
| Stage 1 | 生成式 WM 与动力学基座 | [Generative World Models](../wiki/methods/generative-world-models.md) |
| Stage 2 | Cascaded 主线 | [DeFI](../wiki/methods/defi-decoupled-dynamics-vla.md) |
| Stage 3 | Joint 主线 | [DiT4DiT](../wiki/entities/paper-dit4dit-video-action-model.md) |
| Stage 4 | 部署职责三分 | [动作后果技术地图](../wiki/overview/robot-world-models-action-consequence-technology-map.md) |
| Stage 5 | 数据 / 评测 / 整机汇合 | [EgoWAM](../wiki/entities/paper-egowam-egocentric-human-wam-co-training.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [VLA](depth-vla.md) — 直接出动作的对照范式
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — 任务级代理闭环、物理 Verifier 与技能编排（WAM 可作反事实推演或规划组件接入）
  - [ICL](depth-icl.md) — 上下文适应 vs 显式世界–动作联合
  - [动作生成](depth-motion-generation.md) — 未来视频/动作的生成侧
  - [具身测评](depth-embodied-eval.md) — 世界模型保真与策略成功率
  - [模型架构](depth-model-architecture.md) — 横切视角：未来预测并进骨干后的结构件与延迟分解

## 参考来源

- [World Action Models（WAM）概念页](../wiki/concepts/world-action-models.md)
- [World Action Models: The Next Frontier in Embodied AI（综述预印本）](https://arxiv.org/abs/2605.12090) — Wang et al., arXiv:2605.12090
- [动作后果技术地图](../wiki/overview/robot-world-models-action-consequence-technology-map.md) 与 2026-07 策展 12 篇实体页
- [机器人世界模型训练闭环 taxonomy](../wiki/overview/robot-world-models-training-loop-taxonomy.md)
- [GlanceWAM / VLA Crew 10 篇技术地图（2026-08-30 策展）](../wiki/overview/glancewam-vla-crew-10-papers-technology-map.md)
- OpenMOSS [Awesome-WAM](https://github.com/OpenMOSS/Awesome-WAM)
- [SLIM 原文 §3.3 / §4.4 / 附录 A.5](https://arxiv.org/html/2608.09771v1) — 训练期预测槽、推理接口与 H100 计时范围

- [WAM Beats VLA](../wiki/entities/paper-wam-vs-vla-controlled.md) — 受控比较训练视频监督、显式未来token、视觉扰动与推理时延。
