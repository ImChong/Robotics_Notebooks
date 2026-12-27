# 动作生成（Motion Generation）

**首屏导读**：

- **为谁**：想用生成模型从文本 / 多模态造出人体、人形动作的人。
- **路径**：Stage 0–5 · 生成模型基础 → 动作表示与数据集 → 生成骨干（MDM → 规模化三线）→ 物理化落地 → 控制环内的生成器 → 进阶方向。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与[动作重定向纵深](depth-motion-retargeting.md)构成"造动作 / 落到机器人"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　会读关节轨迹和时间戳后，取一段动捕与一段生成动作，按[全身跟踪流程](../wiki/concepts/whole-body-tracking-pipeline.md)分清参考姿态与控制输出。
- **任务选读**　已有跟踪器就先做 Stage 3 的可执行性检查，再做[冻结权重对照](#lab-d30)（T3）。跨骨架先重定向，把被筛掉的片段也计入总数。自行训练跟踪器另补 M07 与 BFM 的留出动作对照。
- **研究复现**　从离线整段生成走到 [Motion Mamba 2.0](../wiki/entities/paper-motion-mamba-2.md) 的流式生成。给定相同指令、跟踪器与计算预算，缩短参考窗口会减少迟到还是增加脚滑？
- **带回主线**　把按动作族统计的完成率、支撑脚滑和首个越限帧交给 [M07](motion-control.md#module-m07)。部署研究再查参考送达延迟。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>扩散 / 流匹配基础</em>"]
  S1["<b>Stage 1</b><br/>表示与数据<br/><em>SMPL 系 / HumanML3D → MotionMillion</em>"]
  S2["<b>Stage 2</b><br/>生成骨干主线<br/><em>MDM → 可控生成 → 规模化三线</em>"]
  S3["<b>Stage 3</b><br/>物理化落地<br/><em>PhysDiff / PhyGile / 重定向桥</em>"]
  S4["<b>Stage 4</b><br/>控制环内生成器<br/><em>扩散规划 / OMG / GPC</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>视频生成 / 零样本 / 场景交互</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5

  classDef stage fill:#142a3a,stroke:#fd79a8,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是有深度学习基础、想让"一段文字/视频/约束变成一段动作"的人——既包括人体动作合成，也包括为人形机器人生产参考动作与在线规划
- 动作生成解决 **参考动作从哪来**：动捕录不全、成本高，生成模型把参考动作的供给从"录多少用多少"变成"要什么造什么"；但要牢记硬约束——**生成输出是运动学层，不等于物理可行的机器人指令**
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 从 [M06 数据基础](motion-control.md#module-m06)和 [M02 本体建模](motion-control.md#module-m02)进入。跨骨架数据经[动作重定向纵深](depth-motion-retargeting.md)转换，生成动作交跟踪器（如 SONIC 或 BeyondMimic）做仿真验证。
- 与 [BFM 纵深](depth-bfm.md) 在"动作先验"上互补：BFM 把行为先验压进策略权重，动作生成把行为先验放在显式的运动学轨迹层
- 如果最终目标是"语言指令 → 人形整机执行"，本路线 Stage 3–4 与 [VLA 纵深](depth-vla.md) 的分层接口设计相互印证

---

## Stage 0 生成模型基础与动作生成全景

**先把扩散与流匹配的数学骨架立起来，再进方法谱系，否则每篇论文的"新采样器"都会看成新范式。**

### 前置知识
- Python + PyTorch 熟练
- 理解概率论基础与神经网络训练

### 核心问题
- 扩散模型的去噪过程与训练目标是什么，为什么适合多峰分布的动作数据
- 流匹配（flow matching）与扩散的关系：确定性 ODE 采样换来什么
- 动作生成在机器人栈里的位置：离线数据引擎 vs 在线参考规划器

### 推荐做什么
- 在 2D 玩具分布上手写一个最小扩散模型，观察去噪轨迹
- 读 probability flow 形式化页，推一遍"SDE → 概率流 ODE"的等价关系

### 推荐读什么
- [Diffusion Model](../wiki/concepts/diffusion-model.md) — 生成基础主入口
- [Probability Flow](../wiki/formalizations/probability-flow.md) — 流匹配的数学骨架
- [Diffusion-based Motion Generation](../wiki/methods/diffusion-motion-generation.md) — 动作生成总览页
- [Awesome Text-to-Motion](../wiki/entities/awesome-text-to-motion-zilize.md) — 领域论文地图

### 学完输出什么
- 能推导扩散训练目标与采样过程
- 能说清"离线数据引擎"与"在线规划器"两种用法的技术要求差异

---

## Stage 1 动作表示与数据集

**表示定上限：SMPL 系参数、关节旋转、接触标签的每一个选择都会传导到生成质量与下游可用性。**

### 前置知识
- Stage 0 内容
- 了解人体骨架与旋转表示（可参考 [动作重定向纵深](depth-motion-retargeting.md) Stage 1）

### 核心问题
- SMPL / SMPL-H / SMPL-X 表示族的差异，为什么成为文本-动作数据的事实标准
- HumanML3D 263 维表示包含什么、为什么 HY-Motion 刻意弃用它
- 文本-动作数据集谱系：KIT-ML → HumanML3D → BABEL → Motion-X → MotionMillion 的规模与标注方式演进
- 脚部接触标签、根轨迹表示对生成质量的影响

### 推荐做什么
- 加载 HumanML3D 一条样本，把 263 维表示逐段解析成根轨迹 / 关节位置 / 接触标签
- 对比两个数据集的文本标注风格，思考"改写 LLM"为什么成为生成管线标配

### 推荐读什么
- [HumanML3D](../wiki/entities/dataset-bfm-humanml3d.md)、[KIT-ML](../wiki/entities/dataset-bfm-kit-ml.md)、[BABEL](../wiki/entities/dataset-bfm-babel.md) — 文本-动作数据基座
- [Motion-X](../wiki/entities/dataset-bfm-motion-x.md) 与 [PoseScript](../wiki/entities/dataset-bfm-posescript.md) — 规模与细粒度标注扩展
- [Go to Zero / MotionMillion](../wiki/entities/paper-notebook-go-to-zero-towards-zero-shot-motion-generation-w.md) — 百万级数据与零样本评测
- [Human Motion 论文分类页](../wiki/overview/paper-notebook-category-14-human-motion.md)

### 学完输出什么
- 能读写 SMPL 系动作数据并解析主流表示格式
- 一份数据集选型表（规模 / 标注 / 许可 / 重定向就绪度）

---

## Stage 2 生成骨干主线：从 MDM 到规模化三线

**主线一条：扩散把文本-动作生成带进主流，可控性与规模化把它推向工程可用。**

### 前置知识
- Stage 1 内容

### 核心问题
- MDM 式动作扩散怎么把去噪过程用在骨架序列上
- 可控生成的机制族：GMD 的引导式扩散、OmniControl 的任意关节时空约束、in-betweening 的关键帧补全
- 规模化三线的取舍：HY-Motion（十亿级流匹配 DiT + DPO/Flow-GRPO 对齐）、GENMO（估计与生成 dual-mode 统一）、Kimodo（两阶段 root/body 去噪 + 强约束可控）；**交互实时档** 另见 [ARDY](../wiki/entities/ardy.md)（自回归混合表示扩散 + 流式文本与长时域路点）
- 对齐与后训练（DPO / Flow-GRPO）在动作生成里解决什么问题

### 推荐做什么
- 跑通一个开源文本-动作模型（HY-Motion 或 MDM 系）的推理 demo，观察同一 prompt 的多样性
- 精读三线对比页，为"数据引擎 / 视频驱动 / 导演式编辑"三种场景各选一条骨干并说明理由

### 推荐读什么
- [HY-Motion 1.0](../wiki/methods/hy-motion-1.md)、[GENMO](../wiki/methods/genmo.md)、[Kimodo](../wiki/entities/kimodo.md) — 规模化三线
- [Kimodo Qwen Adapter](../wiki/entities/kimodo-qwen-adapter.md) — 文本条件塔轻量化与 SOMA77→GLB 动画重定向，区分模型常驻显存、推理峰值与物理可执行性。
- [Cartwheel Swing Choreo](../wiki/entities/cartwheel-swing-choreo.md) — Swing Choreo 是 Cartwheel 的商用文本到人体动作生成模型，擅长按顺序生成复合动作、手指和面部表现及多人互动；可经 Performance Generation/API 用于动画工作流，模型权重与推理实现未公开。
- [T2M Mamba](../wiki/entities/paper-t2m-mamba.md) — ICRA 2026，关键帧与局部周期耦合的 Mamba 扩散骨干，学习长序列节奏和文本对齐。
- [MotionSpaceFlow](../wiki/entities/paper-motionspaceflow.md) — 无动作编解码器的全分辨率 motion-space flow matching；HumanML3D / SnapMoGen 上验证文本生成与零样本关节/帧约束
- [ARDY](../wiki/entities/ardy.md) — 交互式自回归扩散 + 长时域约束（SIGGRAPH 2026）
- [HY-Motion vs GENMO vs Kimodo 选型对比](../wiki/comparisons/hy-motion-vs-genmo-vs-kimodo.md) — 谱系主入口
- [Guided Motion Diffusion](../wiki/entities/paper-notebook-guided-motion-diffusion-for-controllable-human-m.md) 与 [OmniControl](../wiki/entities/paper-notebook-omnicontrol-control-any-joint-at-any-time-for-hu.md) — 可控生成机制
- [Flexible Motion In-betweening](../wiki/entities/paper-notebook-flexible-motion-in-betweening-with-diffusion-mod.md) — 关键帧补全
- [Being-M0.5](../wiki/entities/paper-notebook-being-m0-5-a-real-time-controllable-vision-langu.md)（arXiv:2508.07863）— 部位感知残差量化（PRQ4）+ 500 万动作序列 HuMo100M 数据集；4-bit `llama.cpp` 实时生成，官方代码仓未开放。
- [ReMoMask：检索增强的掩码动作生成](../wiki/entities/paper-remomask.md) — 检索相近动作与文本表征并在人体部位 × 时间词元网格上做掩码生成（输出人体运动学序列而非机器人控制指令）

### 学完输出什么
- 一个跑通的文本-动作生成 demo 与生成质量的定性判断标准
- 能说清三条规模化路线"吃什么条件、押什么叙事、差在哪"

---

## Stage 3 物理化落地：从运动学输出到机器人可执行

**生成的动作会飘、会滑、会穿模：物理化是动作生成进机器人栈的必修课。**

### 前置知识
- Stage 2 内容
- 若生成结果与机器人骨架不同，先按[动作重定向纵深](depth-motion-retargeting.md) Stage 0–3 映射参考。若已在目标关节空间生成，直接检查关节顺序、限位和接触。

### 核心问题
- 生成输出的物理伪影从哪来：训练数据是运动学层、损失里没有动力学
- 三条物理化路线：物理引导采样（PhysDiff）、robot-native 生成 + 跟踪器共训（PhyGile）、生成 → 重定向 → 跟踪三段桥（Gen2Humanoid）
- 生成产物进入跟踪训练的链路与失败模式
- 人体先验 retarget 与机器人骨骼空间直接生成的取舍

### 推荐做什么
- 用 Gen2Humanoid 把一句文本 prompt 变成人形关节轨迹，在 viser 里检查重定向伪影
- 把生成轨迹喂给一个开源跟踪器（SONIC / BeyondMimic 系），统计可跟踪比例

### 推荐读什么
- [PhysDiff](../wiki/entities/paper-notebook-physdiff-physics-guided-human-motion-diffusion-m.md) — 物理引导扩散
- [PhyGile](../wiki/entities/paper-phygile.md) — robot-native 生成 + GMT 闭环
- [AGLR](../wiki/entities/paper-aglr.md) — 机器人空间短时参考的局部属性编辑，再由独立跟踪器执行；缓存编辑延迟不等于流式控制。
- [Gen2Humanoid](../wiki/entities/gen2humanoid.md) — 生成 → 重定向端到端管线
- [SONIC](../wiki/entities/nvidia-sonic.md) 与 [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md) — 跟踪侧消费者
- [合成视频人形任务生成（NCKU）](../wiki/entities/paper-synthetic-video-humanoid-tasks.md) — 文本提示 → Veo 生成视频 → SMPL-X/GMR 重定向 → motion stitching → DeepMimic 式 RL 跟踪，全程无真机、无 MoCap 示范即可在仿真里学多样人形任务；确认未开源
- [GenTrack](../wiki/entities/paper-gentrack.md)（AAAI 2027）— 生成器–跟踪器在线互训打破"单向管线冻结一边很快过时"的耦合瓶颈，接 ProtoMotions/SONIC checkpoint 做后训练而非从头训，KL 锚 + rehearsal 防生成器塌成慢动作；SONIC 支 LAFAN1 跟踪 SR 85→90；确认未开源

### 学完输出什么
- 一条"文本 → 生成 → 重定向 → 跟踪验证"的端到端管线
- 对三条物理化路线的适用场景有基于实验的判断

---

## Stage 4 控制环内的生成器：从数据引擎到在线规划

**离线造数据只是入口：把生成器放进控制回路，才是当前人形系统的前沿形态。**

### 前置知识
- Stage 3 内容
- **调用已有跟踪器**　完成 Stage 3 即可。核对根坐标、帧率、关节顺序、接触标签和跟踪器所需的未来参考长度。实时运行把等待参考的时间计入延迟。
- **自行训练或联合训练**　先过 [M07 单段参考跟踪](motion-control.md#module-m07)与 [BFM Stage 2](depth-bfm.md#tracking-d26) 的留出动作对照。[RL 纵深路线](depth-rl-locomotion.md) Stage 2 的平地速度策略只能证明走路能力。

### 核心问题
- 生成器进控制环的分布偏移问题：闭环微调（closed-loop fine-tuning）为什么必要
- 推理延迟怎么压：少步去噪、TensorRT、receding-horizon 异步重规划
- 生成式中间件的位置选择：地形条件规划器（ETH G1）、恢复中间层（Heracles）、多模态接口（OMG）、实时身体 API（MotionBricks）
- token 化生成控制器（GPC）与轨迹级扩散生成的范式差异

<a id="lab-d30"></a>

### 先隔离参考质量，再改变跟踪器

同一动作族取动捕与生成片段，用同一套重定向和时间缩放，锁定仿真初态、扰动、时长和跟踪器权重。按动作族分别记录两类输入的原始片段数、被筛掉的片段数、跟踪完成率、支撑脚滑和提前终止原因。生成片段被筛掉也要计入端到端分母。

- **T3 调用**　交冻结权重版本、可执行动作集和失败回放，定位问题来自参考越限、跟踪能力还是参考到达过晚。研究时固定文本、随机种子及推理预算，比较仅运动学约束与物理引导采样的可跟踪比例。
- **T3 训练**　先在未参与训练的片段复查上述指标，再做在线重规划。分别报告生成器冻结、跟踪器冻结和联合更新的训练步数。把接口故障送到 [BFM Stage 4](depth-bfm.md#lab-d26)，把动作集交 [M12](motion-control.md#module-m12)。

### 推荐做什么
- 精读 ETH G1 三阶段耦合（数据增广 → 离线预训练 → 冻结生成器闭环微调），画出数据流图
- 对比"固定参考跟踪"与"在线生成参考"在 OOD 场景的成功率报告，理解在线生成换来什么

### 推荐读什么

- [Motion Mamba 2.0: Autoregressive Diffusion Mamba for Long-Horizon Humanoid Control](../wiki/entities/paper-motion-mamba-2.md) — 流式扩散窗口、跨窗状态提交及生成与跟踪的延迟拆分。
- [Diffusion-based Motion Generation](../wiki/methods/diffusion-motion-generation.md) — 控制环内生成器总览
- [Learning Whole-Body Humanoid Locomotion](../wiki/entities/paper-hrl-stack-27-learning-whole-body-humanoid-locomot.md) 与 [Heracles](../wiki/entities/paper-heracles-humanoid-diffusion.md) — 扩散规划与恢复中间件
- [OMG](../wiki/entities/paper-omg-omni-modal-humanoid-control.md) 与 [MotionBricks](../wiki/methods/motionbricks.md) — 多模态接口与实时基元
- [Movens-Live](../wiki/entities/paper-movens-live.md) — 用正在执行的参考轨迹承接实时语音改令，分别验证交互时机、动作接缝与全身跟踪。
- [GPC](../wiki/entities/paper-gpc-generative-pretrained-controllers.md) — token 化生成控制器
- [Kimodo-Policy](../wiki/entities/paper-kimodo-policy.md) — 冻结 Kimodo-G1，用视觉 ControlNet、HandNet 与实测运动历史分段重规划，再由 SONIC 跟踪；与仅输出运动学参考的 Kimodo 分开阅读
- [从生成全身动作到人形闭环](../wiki/comparisons/generative-motion-to-humanoid-closed-loop.md) — 对齐生成、跟踪、视觉适配与闭环执行的接口和证据，避免把生成帧率当整机控制频率
- [Muninn](../wiki/entities/paper-muninn-trajectory-diffusion-acceleration.md) — training-free 轨迹扩散缓存加速：probe 稳定性 + conformal 标定偏差预算，最高约 4.6× 墙钟加速且可证轨迹偏离界，可直接叠在现有扩散规划器 / Diffusion Policy 上

### 学完输出什么
- 一份注明调用或训练方式的跟踪报告，附可执行动作、拒绝片段与在线延迟预算。
- 对"生成器放在栈的哪一层"有基于任务的判断

---

## Stage 5 进阶方向

- [SeeMo](../wiki/entities/paper-seemo.md) — 双向人体动作与第一人称视频生成；3D回放闭环仍需机器人重定向及物理验收。

### 前置知识
- Stage 4 内容

**方向 A：视频生成 → 机器人轨迹**
- 用视频生成模型的动作先验反哺机器人：生成人类动作视频，再估计并物理化
- 关键词：[From Generated Human Videos to Physically Plausible Robot Trajectories](../wiki/entities/paper-hrl-stack-04-from-generated-human-videos-to-physi.md)、[Mimic-Video](../wiki/methods/mimic-video.md)

**方向 B：零样本与 Scaling**
- 百万级数据 + 十亿级参数把文本-动作推向零样本泛化
- 关键词：[Go to Zero / MotionMillion](../wiki/entities/paper-notebook-go-to-zero-towards-zero-shot-motion-generation-w.md)、[GPC](../wiki/entities/paper-gpc-generative-pretrained-controllers.md)、[HY-Motion 1.0](../wiki/methods/hy-motion-1.md)

**方向 C：动作生成 × 行为基础模型**
- 生成器为 BFM 供给行为先验、BFM 为生成器提供物理执行底座
- 关键词：[Kimodo](../wiki/entities/kimodo.md)（G1 参考动作生成）、[Kimodo-Policy](../wiki/entities/paper-kimodo-policy.md)（视觉条件闭环策略）、[BFM 纵深路线](depth-bfm.md)

**方向 D：场景与交互感知生成**
- 从"空场地生成"走向"贴着场景与物体生成"
- 关键词：[DIMOS](../wiki/entities/paper-dimos-human-scene-motion-synthesis.md)、[Loco-Manipulation](../wiki/tasks/loco-manipulation.md)、[Loco-Manipulation 纵深路线](depth-loco-manipulation.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 扩散 / 流匹配基础 | [Diffusion Model](../wiki/concepts/diffusion-model.md) |
| Stage 1 | 表示与数据集 | [HumanML3D](../wiki/entities/dataset-bfm-humanml3d.md) |
| Stage 2 | 生成骨干选型 | [HY-Motion vs GENMO vs Kimodo](../wiki/comparisons/hy-motion-vs-genmo-vs-kimodo.md) |
| Stage 3 | 物理化落地 | [Gen2Humanoid](../wiki/entities/gen2humanoid.md) |
| Stage 4 | 控制环内生成器 | [Diffusion-based Motion Generation](../wiki/methods/diffusion-motion-generation.md) |
| Stage 5 | 进阶方向 | [Awesome Text-to-Motion](../wiki/entities/awesome-text-to-motion-zilize.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [动作重定向](depth-motion-retargeting.md) — 生成动作折到可执行本体
  - [BFM](depth-bfm.md) — 生成参考进入跟踪/行为模型
  - [VLA](depth-vla.md) — 文本/多模态条件的另一条动作出口
  - [群控展演](depth-humanoid-swarm-performance.md) — 编舞与群舞的产品向展开
  - [模型架构](depth-model-architecture.md) — 横切视角：扩散 / 流匹配去噪骨干与采样步数的代价

## 参考来源

- [Diffusion-based Motion Generation](../wiki/methods/diffusion-motion-generation.md) 与 [HY-Motion vs GENMO vs Kimodo 选型对比](../wiki/comparisons/hy-motion-vs-genmo-vs-kimodo.md)
- "Human Motion Diffusion Model" (Tevet et al., 2022, MDM) — 文本驱动动作扩散生成范式的确立
- "HY-Motion 1.0" (Tencent Hunyuan, arXiv:2512.23464) — 流匹配 DiT 规模化代表
- "Learning Whole-Body Humanoid Locomotion via Motion Generation and Motion Tracking" (ETH, arXiv:2604.17335) — 控制环内扩散生成器代表
