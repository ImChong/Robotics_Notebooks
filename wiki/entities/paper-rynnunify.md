---
type: entity
project_id: rynnunify
tags:
- paper
- vla
- policy-learning
- world-model
- visual-planning
- multimodal
- alibaba
- damo-academy
status: complete
updated: 2026-12-12
arxiv: '2610.32965'
venue: arXiv 2026
project: https://alibaba-damo-academy.github.io/RynnUnify.github.io/
code: https://github.com/alibaba-damo-academy/RynnUnify
institutions:
- alibaba
related:
- ./alibaba.md
- ./paper-rynnbrain-1-1.md
- ./paper-rynnworld-latent.md
- ../concepts/world-action-models.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../methods/imitation-learning.md
- ../methods/reinforcement-learning.md
- ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
sources:
- ../../sources/papers/rynnunify_arxiv_2610_32965.md
- ../../sources/repos/rynnunify.md
- ../../sources/sites/rynnunify.md
- ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
original: ../../sources/papers/rynnunify_arxiv_2610_32965.md
summary: 'RynnUnify（arXiv:2610.32965，阿里达摩院/湖畔实验室/CUHK/中大）基于 Cosmos3 构建 16B Mixture-of-Transformers 统一具身大脑（8B 自回归 Reasoner + 8B 整流视频 Generator），通过跨块场景记忆、Self-Forcing 扰动训练与动态时长预测支撑长程交错视觉规划（Rynn-VP 54.80），提出 BCPO 选择性路由 RL 训练模型按需调用视频推演（Rynn-GEU 44.0→50.0），并经三阶段 WAM 后训练在 RoboCasa365 Selected-20 达 51.5%、Astribot S1 真机均值达 46.7%。'
---

# RynnUnify: Towards Unified Embodied Brain

**RynnUnify** 是阿里巴巴达摩院联合湖畔实验室、香港中文大学与中山大学发布的**统一具身多模态大模型（Unified Embodied Brain）**（arXiv:2610.32965），基于 Cosmos3 架构在单一模型中打通具身认知/空间定位、交互式视频推演、长程交错视觉规划与机器人世界–动作（WAM）控制。

## 一句话定义

在 **16B 混合变换器（Mixture-of-Transformers, MoT：8B 自回归多模态 Reasoner + 8B 整流流视频 Generator）** 上融合交错子任务规划与动态跨块视频生成，通过 **BCPO**（Branch-Conditional Policy Optimization）让推理器通过强化学习自主决定何时“直答”何时“请求视频想象辅助”，再通过三阶段 WAM 后训练输出可执行 **48×12 动作块**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoT | Mixture-of-Transformers | 双塔参数隔离但在联合自注意力层互通特征的多模态统一架构 |
| BCPO | Branch-Conditional Policy Optimization | 同时采样直接支路 D 与生成支路 G 并联合优化组内推理及路由决策的 RL 算法 |
| GSPO | Group Sequence Policy Optimization | 序列级重要性裁剪的策略优化框架，用于 BCPO 内部支路更新 |
| Rynn-VP | Rynn Visual Planning Benchmark | 论文发布的 200 例长程多步交错视觉规划评测基准 |
| Rynn-GEU | Rynn Generation-Enhanced Embodied Understanding | 论文发布的 10 子集面向未来未观测状态的前瞻具身推理评测基准 |

## 为什么重要

1. **用强化学习回答“何时该用世界模型想象、何时直接回答”：** Rynn-GEU 表 3 揭示 BAGEL、RxBrain 与 Cosmos 3 Nano 等全量强行生成视频推演（Interleaved Thinking）反而导致 Rynn-GEU 总分下跌（如 Cosmos 3 Nano 从 37.3 跌至 33.5），因为不精确的动力学畸变会污染推理；BCPO 学习按题决策路由，把 RynnUnify 从直答 44.0 推高至 **50.0**。
2. **统一评测与真实物理行动闭环的严格分离检验：** 除了 10 项公开具身认知/定位和自建 **Rynn-VP / Rynn-GEU**，还将预训练好的 RynnUnify 作为 WAM 基座，验证其在 RoboCasa365（1,600h 原子 + 177h 复合任务）与 Astribot S1 真机复杂序列任务中的控制收益。
3. **跨块场景记忆 + Self-Forcing 支撑最多 15 步长时程规划：** 解决普通视频扩散“离开锚点视角后物体大小/场景变形”及误差滚雪球问题。

## 核心原理与机制

### 1. 16B MoT 统一基座与交错视觉规划（VisualPlan）

- **联合架构（Cosmos3 骨架）：** 包含一个 **8B 自回归 Reasoner** 与一个 **8B Rectified-Flow 视频 Generator**，通过联合自注意力（joint attention）将子任务指令与推理隐状态直接注入视频生成去噪分支。
- **三项长程生成关键机制：**
  1. **跨块场景记忆（Cross-Chunk Scene Memory）：** 为每段生成动态拼接 1 张初始场景锚点帧（anchor）与最多 3 张历史滚动关键帧，同时保留相邻视频块前 4 个潜帧（约 13 像素帧）作平滑运动过渡；
  2. **Self-Forcing 扰动微调：** 训练时给条件帧加扰动并使用缓存的真实预测端点/历史回流训练，弥合自回归推理时的分布偏移；
  3. **动态时长预测（`<duration>`）：** Reasoner 自适应输出下一操作所需视频秒数（如 `<subplan>` / `<world_modeling>` / `<duration>`），取代固定 4s 切段。

### 2. Agentic 交错思考与 BCPO 强化学习（§5 / Appendix E）

- **双向采样对比框架（22,007 题训练集，冻结生成器 & Qwen3.8-27B-FP8 裁判）：** 每条可路由样本同时滚出 **4 条 Direct（直接作答）** 轨迹与 **4 条 Generation-assisted（先发出 `<world_modeling>` + `<duration>` 生成 480p 24fps 视频再推理 `<thinking>` + `<answer>`）** 轨迹（共 8 条/题，global batch 64 题 = 512 轨迹）。
- **支路内优化 + 掩码路由监督：** 两分支采用统一的答案/几何/Mess 奖励（Eq. 20），使分支均值差（`μ_D` vs `μ_G`）真实反映生成是否帮上忙；仅在两分支均遵守输出协议且至少一支得分为正时开启路由损失监督。

### 3. 三阶段 WAM 后训练（§5.2 & §7.3）

- **Stage I（Reasoner 子任务）：** 冻结 Generator，微调 Reasoner（lr `1e-6`，输入最多 12 张多视角当前与历史图像）；
- **Stage II（Generator 视频+原生动作）：** 冻结 Reasoner，加入原生动作联合训练（lr `2e-5`）；
- **Stage III（联合微调+动作头+辅助相机位姿）：** 联合训练 Generator 与独立连续动作头，辅以相机位姿监督，预测 **`48 × 12`** 动作块并闭环执行前 **16 步**（涵盖底座平移/偏航、躯干升降、双臂末端位移/旋转、夹爪与模式切换）。

## 项目流程图

```mermaid
flowchart TB
  Obs["当前视角 / 多帧历史序列 / 高层任务指令"] --> Reasoner["8B 自回归 Reasoner (Cosmos3 MoT)"]
  Reasoner -->|"BCPO 路由: Direct 支路"| Direct["直接推理理解与空间定位 (<answer>)"]
  Reasoner -->|"BCPO 路由: Generate 支路 / 规划模式"| Prompt["输出 <subplan> + <world_modeling> + <duration>"]
  Mem["跨块场景记忆 (1锚点+3滚动帧) + Cross-Chunk 前缀"] --> Gen["8B Rectified-Flow Generator (联合注意力)"]
  Prompt --> Gen
  Gen -->|"生成 480p 24fps 视频片段反馈给 Reasoner / 或作为场景规划"| Reasoner
  Gen -->|"三阶段 WAM 后训练 (+辅助位姿监督)"| ActHead["独立连续 Action Head (输出 48x12 动作块, 执行前16步)"]
```

## 源码运行时序图

以下时序依据官方仓库 [`alibaba-damo-academy/RynnUnify @ 5653a9c`](https://github.com/alibaba-damo-academy/RynnUnify) 实查两大开源子模块绘制——左线为交错视觉规划 [`VisualPlan/run_interleave.sh`](https://github.com/alibaba-damo-academy/RynnUnify/blob/main/VisualPlan/run_interleave.sh)，右线为 Agentic RL [`BCPO/scripts/train_and_evaluate.sh`](https://github.com/alibaba-damo-academy/RynnUnify/blob/main/BCPO/scripts/train_and_evaluate.sh) 与 [`BCPO/rynn_rl/train.py`](https://github.com/alibaba-damo-academy/RynnUnify/blob/main/BCPO/rynn_rl/train.py)：

```mermaid
sequenceDiagram
  participant Runner as "BCPO: rynn_rl.train / VisualPlan"
  participant Policy as "HFPolicy (8B Reasoner)"
  participant Coll as "Collector (selective_rollout.py)"
  participant GenSrv as "Generator HTTP (/generate_video)"
  participant Judge as "Reward + Judge (Qwen3.8-27B)"
  participant Upd as "trainer.update() (BCPO Loss)"

  Runner->>Policy: 加载 RynnUnify-Base / Agentic Reasoner 权重
  Runner->>Coll: one(question, branch in {D, G}) 启动每题 4+4 并发采样
  Coll->>Policy: sample(history, route=D/G) 生成直接回答或 <world_modeling> + <duration>
  alt 分支 G (Generation-Assisted)
    Coll->>GenSrv: 请求冻结 8B Generator 生成预测视频片段 (含跨帧索引校验)
    GenSrv-->>Coll: 返回生成视频路径，拼回多轮上下文后再采样 <thinking>/<answer>
  end
  Coll->>Judge: 计算统一指标奖励 (多项选择/几何Fréchet距离/Mess 0..4语义分)
  Judge-->>Upd: 返回各轨迹有效性与双分支均值 (μ_D, μ_G)
  Upd->>Policy: selective_loss 更新 GSPO 支路优势与掩码路由概率
```

## 评测与实验证据

### 1. 基础具身认知与定位（无视频生成 rollout，Table 2）

- 在 10 项公开基准（VSI-Bench 67.1、RoboSpatial 72.8、EmbSpatial **83.0**、RefSpatial-Bench **60.3**、ShareRobot Affordance 41.8 / Trajectory **0.27** 等）上均分达 **57.9**，高于 Cosmos 3 Nano（53.2）和 BAGEL（28.0），领先 6/10 项指标。

### 2. Rynn-GEU 前瞻推理 & Rynn-VP 长程规划（Table 3 & Table 4）

- **Rynn-GEU（10 子集）+ 公开推理（MMSI/MindCube/ERQA）：**
  - Direct 直答已在 UMM 中最高（Rynn-GEU **44.0** / 公开均分 **41.3**）；
  - 启用 **BCPO Agentic Thinking** 后：公开推理均分升至 **44.6**（MindCube 提升 +8.4 至 56.5），**Rynn-GEU 飙升至 50.0**（超越闭源 GPT-5.6-Terra 的 45.1），其中 Area（35.9→66.2）和 Mess（8.5→29.1）增幅最大；而同期强制全生成基线（BAGEL / RxBrain / Cosmos 3 Nano）在 Rynn-GEU 上悉数下降。
- **Rynn-VP（200 例，最大 15 步，480p 24fps）：** 总体得分 `0.5 PI + 0.4 VR + 0.1 VQ =` **54.80**（PI **45.66** / VR **60.54** / VQ 77.53），显著超越 Cosmos 3 Nano（Overall 45.05，PI 30.50，VR 54.58）。

### 3. WAM 仿真与 Astribot S1 真机操控（Table 5 & Table 6）

| 评估平台与任务设置 | RynnUnify-WAM | 核心对照基线 |
|---|---|---|
| **RoboCasa365 Composite-Seen** | **52.0%** | **CMA 57.1%** / Xiaomi-Robotics-1 50.6% / Cosmos 3 49.6% / π0.5 7.1% |
| **RoboCasa365 Composite-Unseen** | **50.0%** | CMA 44.0% / Cosmos 3 39.0% / Xiaomi-Robotics-1 32.1% |
| **RoboCasa365 Selected-20（200 回合）** | **51.5%** | CMA 47.0% / Xiaomi-Robotics-1 46.0% / Cosmos 3 45.0% |
| **Astribot S1 真机均值（3 任务 × 20 试验）** | **46.7%**（Turn-and-Grasp **55.0%**、Block Swapping **35.0%**、Bowl×3 then Spoon **50.0%**） | GR00T N1.7（26.7%）/ `π0.5`（25.0%） |

## 与其他工作的对比

- **对比统一多模态与闭源推理基线**：10 项具身认知基准均分 **57.9** 高于 Cosmos 3 Nano（53.2）与 BAGEL（28.0）；启用 BCPO Agentic Thinking 后 Rynn-GEU 升至 **50.0**，超越闭源 GPT-5.6-Terra（45.1），而强制全生成基线（BAGEL / RxBrain / Cosmos 3 Nano）在 Rynn-GEU 上均出现下降；Rynn-VP 总体得分 **54.80** 高于 Cosmos 3 Nano（45.05）。
- **对比仿真与真机策略基线**：RoboCasa365 Composite-Unseen（**50.0%** vs CMA 44.0% / Cosmos 3 39.0% / Xiaomi-Robotics-1 32.1%）与 Selected-20（**51.5%** vs CMA 47.0%）保持领先（Composite-Seen 为 52.0%，低于 CMA 的 57.1%）；Astribot S1 真机均值 **46.7%** 高于 GR00T N1.7（26.7%）与 `π0.5`（25.0%）。

## 工程实践与开源状态

- **代码仓与多许可划分（`@ 5653a9c`）：**
  - GitHub 仓库 `alibaba-damo-academy/RynnUnify` 主许可证为 **Apache-2.0**；其中 `BCPO/` RL 训练与服务化模块完全 Apache-2.0，可直接搭配本地推理与裁判端训练路由策略；`VisualPlan/` 目录衍生自 NVIDIA 规范，源码头文件标明遵循 **NVIDIA OpenMDW-1.1**；
  - 论文提到的基础 SFT 训练与认知评估代码托管在兄弟仓库 **`alibaba-damo-academy/RynnScale`**，Generator 底座训练托管在 `NVIDIA/cosmos-framework`。
- **Hugging Face / ModelScope 权重（3 个模型已公开）：**
  - `Alibaba-DAMO-Academy/RynnUnify-Base`（Apache-2.0）
  - `Alibaba-DAMO-Academy/RynnUnify-Agentic-Reasoner`（Apache-2.0）
  - `Alibaba-DAMO-Academy/RynnUnify-WAM-RoboCasa`（HF 标签为 **`license:other`**，商用前需另核查条款）
- **尚未随主仓释放部分：** Astribot S1 真机硬件底层驱动、WAM Stage I–III 全量微调配置脚本以及 Rynn-VP / Rynn-GEU 完整自动化榜单评测数据脚本需结合外部或团队私有环境配置。

## 局限与风险

1. **生成视频对精密几何度量存在轻度负干扰（§7.1.2 & §8）：** Agentic rollout 后 Rynn-GEU 上涉及精确坐标、距离或尺寸估计（Position/Distance/Size）的得分反而略低于直接作答，表明当前视频生成器的三维透视与物理尺度漂移仍可能误导细粒度空间读取。
2. **闭环实时计算代价过高：** Interleaved 480p 50-step / 35-step 视频生成需秒至数十秒，在视觉规划/前瞻推理侧尚能容忍，但在高频闭环真机控制下无法每个 step 运行完整视频采样，实际真机依赖于剥离昂贵长视频的潜在子任务上下文与动作块输出。
3. **无生成器视觉规划与真实执行成功率间关联尚未量化验证：** Rynn-VP（54.80 分）依赖多模态 LLM 视觉评审及人工校准，真机仅测试了 3 项双臂任务且均采用独立微调的 WAM 分支。

## 结论

RynnUnify 建立了达摩院面向“具身统一大脑（Embodied Foundation UMM）”的完整多能力闭环：从能看懂空间的 8B 认知基础、通过 BCPO 强化学习学会“该不该动用脑内世界模拟器”的主动路由，再到通过跨块记忆与 WAM 三阶段后训练接上真机双臂操控，提供了迄今最清晰的一体化统一模型工程蓝本与可控边界验证。

- **理解/推理任务怎么接路由：** 多图/精确定位/简单几何测距走 Direct；需要预测遮挡后结果、动作物理连锁效应（Mess）或跨视角转移的问题走 **BCPO Agentic 路由**触发短时视频辅助。
- **跨场景视觉规划与真机策略衔接：** 用 `VisualPlan/` 生成高层多阶段可视化计划时务必保留 Scene Anchor 与 Cross-Chunk 过渡；做物理部署时直接使用 `RynnUnify-WAM-RoboCasa` 类潜在动作专家路线而非在线渲染高分长视频。
- **许可证差异提示：** 集成时须留意 `VisualPlan/`（OpenMDW-1.1）与 `RynnUnify-WAM-RoboCasa` 权重（`license:other`）和纯 Apache-2.0 的 `BCPO` 区分授权边界。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发全景（达摩院 Rynn 系列脉络）
- [RynnBrain 1.1](./paper-rynnbrain-1-1.md) — 同团队更专注具身认知、多步空间定位与规划的前置大脑基座
- [RynnWorld-Latent](./paper-rynnworld-latent.md) — 达摩院面向跨本体通用潜动作条件世界模型并行工作
- [World Action Models（WAM）](../concepts/world-action-models.md) · [Generative World Models](../methods/generative-world-models.md)
- [VLA](../methods/vla.md) · [Imitation Learning](../methods/imitation-learning.md) · [Reinforcement Learning](../methods/reinforcement-learning.md)
- [10-29 具身智能小站 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [RynnUnify 论文归档](../../sources/papers/rynnunify_arxiv_2610_32965.md) — `arXiv:2610.32965` 全文 PDF 与 Appendix A–E 核对
- [RynnUnify 源码归档](../../sources/repos/rynnunify.md) — `alibaba-damo-academy/RynnUnify @ 5653a9c` 许可与代码入口核查
- [RynnUnify 项目页归档](../../sources/sites/rynnunify.md)
- [具身智能小站 10-29 期解读](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- 官方入口：[arXiv:2610.32965](https://arxiv.org/abs/2610.32965) · [项目页](https://alibaba-damo-academy.github.io/RynnUnify.github.io/) · [GitHub 仓库](https://github.com/alibaba-damo-academy/RynnUnify) · [HF Collection](https://huggingface.co/collections/Alibaba-DAMO-Academy/rynnunify)

## 推荐继续阅读

- [arXiv:2610.32965 原文 PDF](https://arxiv.org/pdf/2610.32965) — 查验 BCPO 目标公式（Appendix E）、Rynn-VP 详细准则（Appendix D）及 RoboCasa365/Astribot S1 分阶段对比
- [BCPO 文档](https://github.com/alibaba-damo-academy/RynnUnify/blob/main/BCPO/docs/algorithm.md) — 了解四直接+四生成支路与条件路由训练实施细节
