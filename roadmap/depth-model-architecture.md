# 模型架构（Model Architecture）

**首屏导读**：

- **为谁**：想知道机器人策略该用什么网络、多宽多深、动作怎么出的人。
- **路径**：Stage 0–5 · 选型判据 → 骨干族谱 → 感知编码 → 动作头 → 多模态基座 → 规模与部署。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与[具身数据纵深](depth-embodied-data.md)构成"喂什么 / 用什么装"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　从一条能回放的策略开始，先查[观测接口](../wiki/concepts/humanoid-policy-observation-inputs.md)，画出输入尺寸、特征维度和动作频率之间的关系。
- **任务选读**　认错目标查[感知编码](#d12-encoder)，轨迹分叉查[动作头](#d12-head)，错过截止时刻查[逐帧计时](#lab-d12)。T2 在开发机模拟排队，按采样到接收的全程统计超期率。
- **研究复现**　参考 [360°-JEPA](../wiki/entities/paper-360-jepa.md)，从普通视觉骨干到全景适配。固定动作头、相机输入和评测布局，在同一时限下，倾斜视角的选物正确率能否提高？
- **带回主线**　给 [M10](motion-control.md#module-m10) 交接口形状、选物混淆表和时延分解。目标板时延须另测。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>选型判据<br/><em>回路反推函数族 · 分层频率</em>"]
  S1["<b>Stage 1</b><br/>骨干族谱<br/><em>MLP · CNN · RNN · Transformer · SSM</em>"]
  S2["<b>Stage 2</b><br/>感知编码<br/><em>视觉骨干 · 表征接口 · 多模态融合</em>"]
  S3["<b>Stage 3</b><br/>动作头<br/><em>单步回归 → chunk → 生成式</em>"]
  S4["<b>Stage 4</b><br/>多模态基座<br/><em>VLA / WAM · 统一 token · 双系统</em>"]
  S5["<b>Stage 5</b><br/>规模与部署<br/><em>缩放 · 延迟预算 · 蒸馏量化</em>"]

  S0 --> S1 --> S2 --> S3
  S3 -->|部署单策略| S5
  S3 -->|引入多模态基座| S4 --> S5
  S0 -. "已有基线" .-> S5
  S5 -. "定位编码瓶颈" .-> S2
  S5 -. "定位解码瓶颈" .-> S3

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是已经会训一个策略、但每次读论文 Method 的"网络结构"段落都只能照抄的人——本路线把散落在概念页、方法页与对比页里的架构知识串成一条可选型的链
- 这条路线回答的是 **"用什么函数族装这个映射"**，不回答"喂什么数据"（那是 [具身数据纵深](depth-embodied-data.md)）、"用什么目标训"（那是 [RL 运动控制](depth-rl-locomotion.md) 与 [模仿学习](depth-imitation-learning.md) 纵深）、"怎么证明它更好"（那是 [具身测评纵深](depth-embodied-eval.md)）
- 先用 Stage 0 列出可用观测、控制周期和动作单位，在原策略上回放一个失败片段，排查观测、延迟和执行器误差后再决定改动哪一层。
- 架构选择几乎总是被 **控制频率与时延预算** 反向约束：同一条栈里，慢语义层可以是几十亿参数的 VLM，快跟踪层必须能在毫秒级跑完
- 从 Stage 3 可直接进入 Stage 5 部署单策略。需要多模态基座时先读 Stage 4。已有可运行策略时，可先测 Stage 5 的时限，再沿虚线回查编码器或动作头。

**和主路线的关系：**
- 本路线横切主路线 L5（RL 与模仿学习）到 L7（出口层）：L5 之前先用小 MLP 打通闭环，读完 Stage 0–1 足够；进入操作、语言条件与基础模型时再走 Stage 2–4
- 起点取 **反向传播（Rumelhart et al., Nature 1986）**——多层网络可训练之后，"选哪种函数族"才第一次成为工程问题
- 与 [VLA](depth-vla.md)、[BFM](depth-bfm.md)、[WAM](depth-wam.md) 三条纵深的关系是"横切 vs 纵深"：那三条讲某一类模型解决什么问题，本路线讲这些模型内部的结构件怎么挑、怎么拼、怎么塞进时延预算

<a id="lab-d12"></a>

### 从一次取放失败定位架构改动

从 [M10](motion-control.md#module-m10) 取同一批红蓝物体的示范和留出布局。记录相机采样、入队、出队、编码开始、特征就绪、动作解码结束和驱动接收时刻，标上同一帧编号，先测原版。每次只改一处。

| 现象 | 从模块到预算 | 从预算返回模块 |
|---|---|---|
| 换布局就选错物体 | [Stage 2 表征](#d12-encoder)固定动作头结构和训练预算，只改图像分辨率，比较选物正确率和编码耗时 | 若编码最慢，降低分辨率后单列小目标和遮挡场景的回归 |
| 认对物体却在两条示范路径之间摆动 | [Stage 3 动作头](#d12-head)冻结编码器，固定动作块和执行前缀，比较回归头与生成头 | 若采样最慢，按[同预算对照](depth-robotics-diffusion-dit-flow.md#lab-d31)降低模型求值次数，再查碰撞和成功率 |
| 单步快，目标移动时仍用旧动作 | [Stage 5 时限](#d12-budget)按帧核对排队、编码、解码和通信，先查超时回合 | 若时间耗在队列，先按[实时系统实验](depth-realtime-systems.md#lab-n3)检查旧观测，再复测原网络 |

**T2 验收**　先约定时限，在开发机模拟驱动接收端，给一帧图像增加编码前的排队延迟。用同一时钟逐帧算采样到驱动接收的耗时，再统计 P99 和超期比例。分段 P99 不能相加。交固定输入和计时程序，验证额外耗时落在入队与出队之间。**T3** 在同一目标移动时刻复跑，另报成功率、过期指令执行次数和失败回放。目标板实测另列 T4，注明设备、精度与批大小。

---

## Stage 0 选型判据：从控制回路反推函数族

**先写清"这个网络挂在哪一层、多久被调用一次、输入在部署时是否可得"，再谈骨干；顺序反过来就会得到一个跑不进控制环的漂亮模型。**

### 前置知识
- Python + PyTorch 能跑通一次训练与推理
- 知道一条 RL / IL 策略的闭环长什么样（观测 → 网络 → 动作 → 环境）
- 对 PD 控制、关节目标与力矩指令的区别有直觉

### 核心问题
- 这个网络属于 **大脑（做什么）/ 小脑（怎么做）/ 脊髓（保命）** 三层里的哪一层？不同层的时延预算差两到三个数量级
- 输入里哪些是 **部署可得**、哪些是 **仅训练可得的特权信息**？后者决定了要不要做 teacher–student 双网结构
- 输出是单步关节目标、一段动作块，还是 token 序列？动作表示一变，骨干与解码器全要跟着换
- 为什么"模型越大越强"在人形低层控制上长期不成立——瓶颈更常在观测、奖励、执行器与 sim2real

### 推荐做什么
- 给自己手上的任务画一张 **分层频率表**：每层的调用周期、输入来源、允许的最坏推理时延、失效时的降级动作
- 拿 3 篇本方向论文，只读 Method 的结构段落，把层数 / 宽度 / 激活 / 历史长度 / 动作 horizon 抄成一张对照表

### 推荐读什么
- [人形与腿式策略的网络架构](../wiki/concepts/humanoid-policy-network-architecture.md) — 本路线的总纲：从浅层 MLP、AMP 判别器、MoE 到 Transformer/Diffusion chunk 与 VLA/WAM 的代际对照表
- [CNN→Transformer→VLA/WAM：技术演进证据与营销叙事](../wiki/comparisons/ai-paradigm-evolution-evidence-vs-narrative.md) — Stage 0 先审查同预算基线、消融、OOD 外推及部署成本，避免把跨维度术语排成必然进化链
- [机器学习的 14 个关键假设：证据层级与机器人学习映射](../wiki/queries/ml-fourteen-hypotheses-map.md) — 横跨数据流形、归纳偏置、优化泛化、缩放律与内部表示的诊断清单，区分定理、经验规律与工作假设
- [人形运控策略的观测输入](../wiki/concepts/humanoid-policy-observation-inputs.md) — 五类输入按"部署是否可得"分类，决定架构的输入端设计
- [具身三层控制架构](../wiki/concepts/embodied-three-layer-control-architecture.md) — 大脑 / 小脑 / 脊髓的时延预算与故障降级
- [控制频率与推理频率解耦](../wiki/concepts/control-inference-frequency-decoupling.md) — 低频策略与高频执行环之间的三类接口
- [神经反馈控制器](../wiki/concepts/neural-feedback-controller.md) — 把 policy 读成状态反馈律 $\pi(x)$，建立推理算力直觉
- [深度学习基础](../wiki/concepts/deep-learning-foundations.md) · [反向传播](../wiki/concepts/backpropagation.md) — 函数逼近与可微计算图底座
- [AccumulateMore/CV 深度学习 Notebook 合集](../wiki/entities/accumulatemore-cv.md) — Stage 0 先修练习：Dataset/DataLoader、CNN、反向传播与优化器；再进入 Stage 1 骨干选型（非机器人专用训练框架）

### 学完输出什么
- 一张自己场景的分层频率表（层 × 周期 × 输入 × 时延上限 × 降级）
- 一句话判断：这个任务真正的瓶颈是架构表达力，还是观测 / 奖励 / 迁移

---

## Stage 1 骨干族谱：MLP / CNN / RNN / Transformer / SSM

**五类骨干可从归纳偏置、长程依赖与推理复杂度三方面比较。选型时把这三项与任务和时延预算对齐。**

### 前置知识
- Stage 0 内容
- 会手写一个 MLP 策略并训到收敛

### 核心问题
- 归纳偏置换算力：CNN 的局部性与权值共享在小数据 / 边缘部署上仍占优，注意力弱偏置要靠数据量换回来
- 长程依赖的四种做法：RNN 递推、CNN 深堆叠、注意力直接交互、选择性 SSM 状态压缩；固定宽度下，RNN/SSM 扫描整段序列通常随长度 $n$ 近线性，密集全序列注意力随 $n^2$ 增长。部署还须区分整段重算与缓存增量推理，不能把整段复杂度直接当单控制步耗时
- 历史观测该怎么进网络：帧堆叠、GRU/LSTM 隐状态，还是上下文窗口？这直接决定部署时的状态管理复杂度
- 为什么 benchmark 赢不等于机载赢——算子成熟度、显存带宽与量化友好度是真实约束

### 推荐做什么
- 用 [RNN vs CNN vs Transformer vs Mamba](../wiki/comparisons/rnn-cnn-transformer-mamba.md) 的四维表，给自己的两个场景（高频本体控制、带图像的操作）各选一个骨干并写明理由
- 在同一任务上固定观测字段、动作接口、数据或训练预算，只对照单帧 MLP、帧堆叠 MLP 与小型时序模型。按接触、视觉扰动等失败切片统计闭环结果，在目标机记录观测到动作的 p99 时延和截止时间违约率。

### 推荐读什么
- [DNN / CNN / RNN / GAN：结构 vs 训练框架](../wiki/comparisons/dnn-cnn-rnn-gan-architecture-vs-training.md) — Stage 1 分类基础：先分清广义 DNN、结构骨干与对抗目标，再比较延迟、并行度及归纳偏置
- [机器人策略骨干选型](../wiki/comparisons/rnn-cnn-transformer-mamba.md) — 从 MLP 基线定位视觉、历史、跨模态或动作分布瓶颈，再对照时序骨干和机载尾延迟
- [Transformer](../wiki/concepts/transformer.md) · [多头注意力](../wiki/concepts/multi-head-attention.md) — 现代骨干的通用底座与核心交互算子
- [注意力架构到机器人策略：20 篇论文对照](../wiki/comparisons/attention-architectures-robotics-20-papers.md) — 稀疏/线性注意力、交叉注意与具身控制频率预算的架构对照谱系
- [通用循环模型：循环深度与历史](../wiki/concepts/general-looped-models.md) — 分清 RNN 时间递推、权重共享的深度循环及跨位置潜状态反馈，比较固定深度、早停和固定点求解。
- [Ling-3.3-flash](../wiki/entities/ling-3-3-flash.md) — 63 KDA +9 CSA、512专家与每token稀疏路由，区分激活参数、权重驻留和真实时延。
- [GLM-5.4：循环 MoE、多模态与部署](../wiki/entities/glm-5-4.md) — 从实际 config 对照 78 层与 106 次主干应用，注意 128-token 双轮滑窗 KV 与量化 checkpoint/许可归属。
- [A Visual Guide to Looped Transformers](../wiki/entities/article-visual-looped-transformers.md) — Maarten Grootendorst 的入门图解综述，以 Inkling 2 Mini 与 GLM-5.4 对照 Prelude/Core/Coda、跨循环门控、KV 缓存复用与两种训练路径，并附一手论文口径核验。
- [位置编码：绝对、RoPE、NoPE 与相对偏置](../wiki/concepts/positional-encoding.md) — 对照 GPT-2、正弦编码、RoPE 旋转与现代混合层，理解长序列顺序建模、实现细节及外推边界
- [卷积神经网络](../wiki/concepts/convolutional-neural-network.md) · [通道与空间注意力](../wiki/methods/channel-spatial-attention.md) — 卷积路线与 Transformer 之前的注意力增强
- [TTT RNN](../wiki/entities/paper-ttt-rnn-2024.md) — 以固定尺寸的内层模型权重作隐状态，在当前序列上自监督更新快权重。比较内循环、序列重置与 prefill/decode 开销。
- [状态空间模型（SSM）](../wiki/concepts/state-space-model-ssm.md) — 选择性 SSM 如何在近线性复杂度下拿到长程能力
- [SegMamba](../wiki/entities/paper-segmamba.md) — 三维密集感知的多尺度状态空间建模案例，比较论文与公开代码；不是机器人闭环验证。
- [U-Net](../wiki/methods/unet.md) — 编码器–解码器 + 跳跃连接，后来成为扩散策略的常用去噪骨干
- [深度学习优化器对比](../wiki/comparisons/deep-learning-optimizers.md) — 换骨干往往要连带换优化器与学习率策略
- [小种群 GA 网络拓扑优化](../wiki/entities/paper-small-population-ga-ann-topology.md) — 结构搜索与权重训练分工的 MNIST 案例（待全文核读），对齐候选评估预算与独立验证，不能外推机载控制性能。
- [MemT-1.0](../wiki/entities/paper-memt-1-0-memory-native-evolution.md) — 对照骨干旁的原生记忆支路；读 v5 表 5 区分逐 token 写入和逐轮提交，并分开衡量召回、查询延迟与持久状态。属于语言模型架构案例，非机器人控制验证。
- [Gated DeltaNet-2：解耦线性注意力的擦除与写入](../wiki/entities/paper-gated-deltanet-2.md) — NVIDIA 等以独立 key 轴擦除门与 value 轴写入门改进固定状态线性注意力（`NVlabs/GatedDeltaNet-2`）
- [Attention Residuals：沿网络深度选择信息](../wiki/entities/paper-attention-residuals.md) — 以深度维注意力替代静态残差相加，对照深层骨干的信息汇聚方式
- [MiniMax 稀疏注意力 2](../wiki/entities/paper-minimax-sparse-attention-2.md) — 与 GPU 协同设计的前沿长上下文硬件高效稀疏注意力
- [Engram：条件查表扩展记忆](../wiki/entities/paper-engram-conditional-memory.md) — 以可扩展条件查表提供独立于 MoE 的稀疏记忆轴
- [Fixed-Point Reasoners：稳定自适应深度循环 Transformer](../wiki/entities/paper-fixed-point-reasoners.md) — 迭代至收敛再停止的循环深度架构，对接上文通用循环模型概念

### 学完输出什么
- 一张"归纳偏置 × 长程 × 并行度 × 推理复杂度"四维选型表，能对新骨干直接填格
- 一组自己测出的延迟数字：同一输入维度下，MLP / 小 Transformer 在目标硬件上的单步耗时

---

## Stage 2 感知编码：视觉骨干与表征接口

<a id="d12-encoder"></a>

**感知侧的架构决策有两个：用哪种骨干提特征，以及这些特征以什么形式交给策略——后者常常比前者更影响成败。**

### 前置知识
- 知道输入尺寸和特征形状即可从这里开始。换骨干先读 Stage 1，选出候选后送到[时限检查](#d12-budget)。
- 跑过一次图像分类 / 检测或分割训练，知道 backbone 与 head 的分工

### 核心问题
- CNN 还是 ViT：小数据与高吞吐机载部署 vs 大数据规模化与全局注意力，判据是数据量、分辨率吞吐与下游任务
- 表征接口的三条路：端到端联合训练、冻结预训练骨干、机器人专用预训练表征（R3M / VC-1 / DINOv2）——样本效率与域差距的三角取舍
- 策略真正需要的表征往往不可读：感知行走里 encoder 输出的是地形摘要向量，而不是可视化的高度图
- 多模态怎么并进来：视觉 + 语言的语义对齐、视觉 + 触觉的时空对齐，各自的融合位置（早融合 / 晚融合 / 交叉注意力）不同
- token 数是隐藏的时延旋钮：分辨率、patch 大小、视角数都会直接乘进注意力开销

### 推荐做什么
- 在同一操作任务上对比"冻结 DINOv2 特征 + 小策略头"与"端到端小 CNN"，记录样本效率与过拟合表现
- 统计自己视觉栈的 token 预算：视角数 × patch 数 × 历史帧数，算出注意力部分的理论开销

### 推荐读什么

- [XeeVision-1-9B](../wiki/entities/xeevision-1-9b.md) — 编码前自适应时空 token 分配，与后层压缩区分，模型权重和推理实现尚待发布。
- [视觉骨干](../wiki/concepts/vision-backbones.md) · [Vision Transformer](../wiki/concepts/vision-transformer.md) · [CNN vs ViT 骨干选型](../wiki/comparisons/cnn-vs-vit-backbones.md)
- [策略的视觉表征](../wiki/concepts/visual-representation-for-policy.md) — 端到端 / 冻结骨干 / 机器人专用表征三条路径的取舍
- [RAEv2：改进表征自编码器基线](../wiki/entities/paper-raev2-improved-representation-autoencoders.md) — Stage2 的冻结视觉 backbone → 生成 latent：末 K 层聚合 + REPA 与低开销 guidance；RECON 仅验证导航未来帧，不是闭环策略。
- [Volt](../wiki/entities/paper-volt.md) → [VINO](../wiki/entities/paper-vino.md) — 从 3D 体积 Transformer 骨干到冻结点云自监督表征；VINO 提供分割和跨域配准特征评测，不等同于可直接上机的 SLAM / 控制策略（`AdrianKruse/VINO` 已开源特征提取/评测代码与 HF 预训练权重，预训练代码待发布）
- [DINOv3](../wiki/entities/paper-rcl-2508-10104-dinov3.md) — 比较冻结视觉骨干的 CLS 与 patch 接口，学习用 Gram anchoring 维持局部相似性，并分别验证视觉质量和机器人闭环收益。
- [TokenGeo](../wiki/entities/paper-tokengeo.md) — 冻结稠密视觉表征的跨视角图像检索案例；区分排序、图块中心距离与连续位姿估计。
- [360°-JEPA](../wiki/entities/paper-360-jepa.md) — 用无标注全景适配预训练视觉骨干，对照正立、倾斜和极区的冻结感知。
- [Segment Anything](../wiki/entities/paper-segment-anything.md) — 用可提示掩码理解视觉基础模型的输出接口，区分缓存图像编码后的提示延迟与整条感知链。
- [OV-SAM3D](../wiki/entities/ov-sam3d.md) · [OVO](../wiki/entities/ovo-semantic-mapping.md) · [2D→3D 语义提升 Gap](../wiki/concepts/2d-to-3d-semantic-lifting-gap.md) — 对照离线多视角提升与在线语义地图，检查位姿、身份关联和异步更新如何改变策略输入。
- [地形潜表征](../wiki/concepts/terrain-latent-representation.md) — 编码器输出不必可读，只需支撑正确落脚
- [生成式视觉预训练](../wiki/concepts/generative-vision-pretraining.md) · [视觉基础模型趋势](../wiki/concepts/visual-foundation-model-trends.md)
- [Platonic Reasoning](../wiki/entities/paper-platonic-reasoning.md) — 比较少量配对拟合的线性跨模态对齐与端到端 VLM 训练；拆开无配对编码器训练、对齐校准与下游语言推理评测。
- [多模态基础](../wiki/concepts/multimodality-basics.md) · [视觉–语言特征融合](../wiki/concepts/vision-language-feature-fusion.md) · [视触融合](../wiki/concepts/visuo-tactile-fusion.md)
- [具身感知六种空间表征](../wiki/concepts/embodied-perception-six-spatial-representations.md) — 2D / 深度 / 点云 / 占据 / 语义 / 隐式各自回答什么问题
- [视觉骨干知识链枢纽](../wiki/overview/hub-vision-backbone.md) — 骨干 → 检测分割头 → 策略输入的完整链路
- [VisionHOPE](../wiki/entities/paper-visionhope.md) — VisionHOPE 将视觉骨干构造成自修改学习系统，使记忆与更新规则共同演化，并在二维特征图上使用稳定性控制和四向扫描。
- [StereoViT：面向鲁棒机器人操作的双目视觉 Transformer](../wiki/entities/paper-stereovit.md) — 共享 ViT + 跨视角立体注意力联合回归视差与冻结中间层操作特征

### 学完输出什么
- 一份感知侧选型记录：骨干、是否冻结、特征维度、token 预算与实测吞吐
- 能说清自己策略"看到的"到底是什么表征，以及它在域变化下最先坏在哪

---

## Stage 3 动作头：从单步回归到动作块与生成式策略

<a id="d12-head"></a>

**输出端的结构比输入端更决定行为形态：单步高斯回归会把多模态演示平均成中间值，动作块与生成式头就是为解决这件事而来。**

### 前置知识
- 已有状态向量或冻结特征即可对照动作头。输入不足回[感知编码](#d12-encoder)，输出过慢接[时限检查](#d12-budget)。
- 训过一次行为克隆，见过"演示里有两种走法、策略学成中间那条"的现象

### 核心问题
- 为什么单步确定性 / 单峰高斯头在人类演示上会塌掉，扩散与流匹配头如何表达多模态动作分布
- 动作块（action chunking）解决的两件事：长时序误差累积，以及慢推理与快控制之间的时域错配
- 滚动执行的两种语义不可混读：预测一段只执行前缀再重规划（receding horizon），与重叠动作序列的时间集成（ACT 的 temporal ensemble）
- 训练期架构 ≠ 部署期架构：teacher–student 与非对称 actor–critic 让特权信息只出现在训练侧
- 多技能怎么装：multi-expert / MoE 门控是可读的技能分解基线，与"一个大骨干 + 条件输入"是两条路

### 推荐做什么
- 在一个有多模态演示的任务上，把动作头从单步回归换成扩散头（或流匹配头），对比成功率与动作平滑度
- 扫描 chunk 长度与执行前缀比例，画出"成功率 / 时延 / 抖动"三条曲线，定出自己场景的工作点

### 推荐读什么
- [行为克隆](../wiki/methods/behavior-cloning.md) · [Transformer 行为克隆](../wiki/methods/bc-with-transformer.md) — 从 MLP 头到序列骨干的第一跳
- [Action Chunking](../wiki/methods/action-chunking.md) — 一次输出多步的机制拆解：延迟观测条件化与隐式集成
- [StarVLA-α](../wiki/entities/paper-starvla-alpha.md) — 固定骨干、数据与训练预算后比较 MLP、离散自回归与连续生成头，判断额外动作头结构的收益。
- [滚动执行](../wiki/concepts/receding-horizon-policy-execution.md) — receding horizon 与 temporal ensemble 的区别
- [扩散模型](../wiki/concepts/diffusion-model.md) · [Diffusion Policy](../wiki/methods/diffusion-policy.md) — 多步去噪生成动作序列的表达力与代价
- [特权训练](../wiki/concepts/privileged-training.md) · [Teacher–Student 与 DAgger 训练](../wiki/methods/teacher-student-dagger-training.md) — 双网结构与蒸馏
- [AMP 奖励](../wiki/methods/amp-reward.md) — 判别器也是一个要设计的网络：输入取状态转移，宽深与稳定性强相关
- [人形与腿式策略的网络架构](../wiki/concepts/humanoid-policy-network-architecture.md) 的 multi-expert / MoE 小节
- [DiffusionPOND：少步扩散模型的可扩展在线 RL](../wiki/entities/paper-diffusionpond.md) — 直接在少步生成器上按黑盒奖励排位做在线 RL，对照“先训慢扩散再蒸馏”两段路径

### 学完输出什么
- 一份动作头决策记录：动作表示、chunk 长度、执行前缀、推理步数与实测控制带宽
- 能解释自己策略的抖动来自哪一层：动作头分布、chunk 拼接，还是下游跟踪器

---

## Stage 4 多模态基座：VLA / WAM 的结构件与双系统

**到这一层，架构问题变成"怎么把一个预训练 VLM 接上机器人"：token 化方案、动作头形式、以及慢–快两套模型如何分工。**

### 前置知识
- Stage 3 内容
- 了解一个 VLM 的输入输出形态（图像 patch token + 文本 token → 自回归解码）

### 核心问题
- 统一 token 化：视觉 patch、语言词元与离散化动作编进同一嵌入空间，换来纯序列建模的简洁，代价是动作离散化精度与序列长度
- 动作头的两条路：离散 action token 自回归解码 vs 连续 flow / 扩散动作头；前者复用 VLM 解码栈，后者动作精度与平滑度更好
- 骨干强度 vs 头复杂度：强 VLM 底座配简单 MLP 动作头也能打到很强的控制性能，说明"头很花"未必是收益来源
- 读出头与跨本体适配：块状注意力 + 独立读出头让新相机、新动作空间可以少样本接入
- 双系统 / 慢–快分层：低频语义推理 + 高频跟踪执行，两套模型之间的接口是动作块、子目标还是残差
- WAM 把未来预测并进骨干：训练期多一路视频 / 潜空间监督，推理期是否还生成未来，是延迟的分水岭

### 推荐做什么
- 挑 3 个开源 VLA（例如 RT 系、Octo、π₀ 一族），画出各自的"输入 token 构成 → 骨干 → 动作头 → 输出频率"四段结构图
- 为自己的平台写一张接入判断表：能否容忍 5–10 Hz 的语义层，低层跟踪器由谁提供

### 推荐读什么
- [VLA](../wiki/methods/vla.md) · [Robotics Transformer（RT 系列）](../wiki/methods/robotics-transformer-rt-series.md) — 语言条件序列预测到 VLM 接入的基线谱系
- [Gestalt（arXiv:2610.00576）](../wiki/entities/paper-gestalt-2610-00576.md) — 多模态交互架构实例：先在 Zone I 保留独立模态 FFN，经 interplay tokens 对齐，再在 Zone II 完全融合；尚无机器人动作头。
- [统一多模态 Token](../wiki/methods/unified-multimodal-tokens.md) — 把视觉 / 语言 / 动作编进同一空间的架构趋势
- [BrainToken](../wiki/entities/braintoken.md) — 跨物种多模态神经/行为记录的离散码本接口；四套检查点并非一个共享参数模型，原始时间轴与观测掩码需保存。
- [Octo](../wiki/entities/paper-octo.md) — 块状注意力 Transformer + 独立读出头，少样本适配新相机与动作空间
- [π₀](../wiki/methods/pi0-policy.md) · [π₀.₇](../wiki/methods/pi07-policy.md) — 流匹配动作头与多模态提示对齐异质数据
- [Stop-gradient（停止梯度）](../wiki/concepts/stop-gradient.md) — 读联合训练架构时，标出动作损失能通过哪些连接更新视觉语言骨干。
- [StarVLA 方法入口](../wiki/methods/star-vla.md) · [框架论文](../wiki/entities/paper-starvla-framework.md) — 将骨干、动作头、数据适配与评测服务解耦，和 Stage 3 的 α 受控基线分开阅读。
- [Foundation Policy](../wiki/concepts/foundation-policy.md) · [行为基础模型（BFM）](../wiki/concepts/behavior-foundation-model.md) — 操作向与全身控制向两类基座
- [World Action Models](../wiki/concepts/world-action-models.md) · [潜空间想象](../wiki/concepts/latent-imagination.md) — 未来预测进骨干后的结构变化
- [VLM / VLN / VLA / VLX / 世界模型分类学](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md) · [具身大模型选型闭环枢纽](../wiki/overview/hub-embodied-foundation-model.md)

### 学完输出什么
- 三张主流 VLA 的结构拆解图，能指出各自的 token 预算与延迟来源
- 一份自己平台的分层方案：语义层模型规模与频率、低层跟踪器接口、失效时的降级路径

---

## Stage 5 规模、效率与部署：让结构活在时延预算里

<a id="d12-budget"></a>

- [Hyper-INRs](../wiki/entities/paper-hyper-inrs.md)：以注意力实现链式参数更新，区分目标宽度无关的更新模块参数量与序列推理成本。

**架构的最后一关不在论文表格里，而在机载芯片上：参数量、token 数与去噪步数最终都会折算成一条控制带宽。**

### 前置知识
- 带上 Stage 0 的控制周期和一条可回放基线。按[逐帧计时](#lab-d12)定位瓶颈，再回[感知编码](#d12-encoder)或[动作头](#d12-head)。
- 可先在开发机练计时。机载验证另需目标设备和可部署模型（ONNX / TensorRT / MNN 任一路径）。

### 核心问题
- 缩放该往哪加：参数、数据还是本体多样性？幂律在具身数据上的成立范围与已知反例
- 实时性 ↔ 泛化的可达边界：模型规模、多模态跨度与世界模型推演步长共同决定推理时延，进而决定控制带宽
- 压缩四件套：蒸馏、量化、算子替换与异步执行，各自牺牲什么（精度 / 平滑度 / 最坏时延）
- 部署栈选型：ONNX 作格式契约，ORT / TensorRT / MNN 按硬件与算子覆盖选，量化友好度反过来影响骨干选择
- 适配而非重训：LoRA 一类低秩适配如何用极小参数量改动力学敏感模块
- 架构不只在策略里：执行器网络把电机非线性塞进一个小网络，是"用网络补模型误差"的典型位置
- 上线之后：权重与固件分通道发布、签名验签与 A/B 回滚，把模型当成一个可回退的版本化产物

### 推荐做什么
- 给自己的栈做一次时延归因：感知编码 / 骨干前向 / 动作头去噪 / 通信各占多少毫秒，找出真正的大头
- 选一条压缩路径（蒸馏或量化）做一次 A/B：记录成功率、动作平滑度与最坏时延三项，而不是只看平均时延

### 推荐读什么

- [Stanford CS336 Spring 2026](../wiki/entities/painode-069-cs336robotlearningstanford.md) — A1/A2 自实现 Transformer 与 GPU 剖析，A3 缩放规律和 A5 reasoning RL；把算力/显存/训练成本的测量方法带到具身模型，仍需独立闭环验收。
- [Time Travel Engine](../wiki/entities/paper-time-travel-engine.md) — 推理期残差方向干预的语言模型对照研究，分别验收可读表征、实际输出和独立质量；不要将时代操控视为机器人运动控制或物理时间预测。
- [mlx-gnm](../wiki/entities/mlx-gnm.md) — GNM v4 的 Apple Silicon 社区后端移植；对照单组件 CPU/GPU 比值、精度配置和完整视频拟合吞吐，不能把 70.8× 直接套成在线控制频率。
- [LightningMoBA](../wiki/entities/paper-lightningmoba.md) — 用 Hopper 长上下文实例区分动态稀疏选块、GPU 工作划分和端到端生成成本；不是机载推理实测。
- [Nestor](../wiki/entities/paper-nestor-nested-sparsity.md) — 注意力列与前馈专家的嵌套路由；区分等 FLOPs 的预训练结果和实际设备吞吐。
- [DIAMOND：实际测量扩散步数与闭环回报](../wiki/entities/paper-sa-2405-12399-diamond-diffusion-for-world-modeling-visual-deta.md) — 以 Atari 受限样本实验区分视觉细节、推演开销和原环境策略得分。
- [DreamTamer](../wiki/entities/paper-dreamtamer.md) — 比较相同 history/action 的多 seed 预测一致性、worst-of-four、运动奖励，不能把生成结果判定当成真实策略成功率。
- [只换架构，世界模型还能强多少？](../wiki/entities/metacircle-better-world-models.md) — 按控制、表征与生成分别设计信息交互，区分消融、达到回报门槛与实机时延。
- [具身规模法则](../wiki/concepts/embodied-scaling-laws.md) — 数据 / 参数 / 泛化的幂律关系与边界
- [实时性与泛化取舍](../wiki/concepts/embodied-fm-latency-generalization-tradeoff.md) — 规模与推演步长如何压住控制带宽
- [ONNX Runtime vs MNN vs TensorRT](../wiki/comparisons/onnxruntime-vs-mnn-vs-tensorrt.md) — 机载推理栈选型
- [Bottle Line Counter](../wiki/entities/bottle-line-counter.md) — 固定产线的 INT4 存储/FP32 运行 CNN 与 16 项整数规则；分别核算参数、代码、RAM、虚拟处理时间和真实传感器端到端预算，另测跨产线泛化。
- [YOLO26 边缘部署与模型压缩](../wiki/methods/yolo26-edge-model-optimization.md) — 用官方导出/量化矩阵选择 ONNX、TensorRT、NCNN，区分 PTQ/QAT、结构化剪枝与蒸馏；按实际设备 mAP 与 P95/P99 延迟验收，而非套用转载加速比。
- [DriveSink](../wiki/entities/paper-drivesink.md) — 驾驶多模态模型第4层独立视觉剪枝与BOS补偿，分开测量视觉Token、预填充/解码吞吐和端到端时延；以 [STSBench](../wiki/entities/paper-stsbench.md) 作为离线时空认知评测对照，按四类宏平均与长尾失败分析，不能代替闭环安全验收。
- [LoRA](../wiki/concepts/lora.md) — 低秩适配用于大模型的低成本模块级微调
- [执行器网络](../wiki/methods/actuator-network.md) — 网络在 sim2real 链路上的另一个落点
- [具身大模型与本体协同设计](../wiki/concepts/embodied-foundation-model-hardware-codesign.md) — 分层频率与本体定义权
- [边缘–云协同](../wiki/concepts/edge-cloud-robotics.md) · [模型版本管理与 OTA](../wiki/concepts/model-versioning-ota.md) — 上线与回退侧的工程约束
- [NVIDIA Deepu Talla：机器人的 ChatGPT 时刻](../wiki/entities/nvidia-robotics-chatgpt-moment-deepu-talla-2026.md) — 从三类计算平台、分层频率、蒸馏到可部署门槛的系统访谈；将“十秒大关”当成熟度比喻而不是任务时限。
- [Kaplan Scaling Laws（2020）](../wiki/entities/paper-scaling-laws-neural-language-models.md) — 先学原始 LM 交叉熵的 N/D/C 幂律与 compute-efficient 约束；防过拟合数据需求不等于最优 token 配比，具身任务须重新验证。
- [Perplexity and Intelligence（OpenAI 2026）](../wiki/entities/openai-perplexity-and-intelligence.md) — Stage 5 的测评边界补充：预训练 log-PPL 能跟踪部分潜在能力进展，但既非闭环机器人成功率，也不等于安全认证；内部代码评测阈值不可迁移到 VLA。
- [AIInfraGuide：AI Infra 全栈学习指南](../wiki/entities/aiinfraguide.md) — 单卡 Kernel、显存与多卡通信到推理调度的分层 Profiling 路线，用于给架构选型补性能证据
- [Jalapeño 推理芯片](../wiki/entities/openai-jalapeno.md) — 以三种语言模型区分混合 TPS/kW 峰值、匹配 TBT 操作点和额定功耗归一化，不把服务器芯片 benchmark 解释为机载控制频率。
- [Zero to SGLang｜从零手搓推理服务](../wiki/entities/zero-to-sglang.md) — 为 VLA 语义层补上 KV Cache、Continuous Batching、请求生命周期和 Profiling 的推理服务基础；不替代机载低层控制环时延测试
- [River-1-Base GGUF](../wiki/entities/river-1-base-gguf.md) — 超大 MoE 的混合 GGUF 量化、专家稀疏 I/O 与 CPU 实测；约 674 GB 存储并不等于低显存实时推理。
- [Meta-Infer](../wiki/entities/meta-infer.md) — PCIe 多卡量化通信、紧凑 KV 与模型专用执行路径；区分同并发吞吐、最大达标吞吐与机器人实际控制延迟。
- [AutoKernel DeepSeek-V4.1-Flash 4P4D](../wiki/entities/autokernel-deepseek-v41-flash-4p4d.md) — 单机八卡的 P/D 分离、边界传输、队列调度与 SLO goodput；不替代机器人控制延迟测试。
- [WePM：统一多模态模型的层级冲突协调](../wiki/entities/paper-wepm-hierarchical-conflict-reconciliation.md) — 2B/4B 同一视觉语言骨干统一表征、生成与类型化决策；区分 BF16 驻留权重节省、训练峰值显存与实际机器人闭环时延。
- [ITT：Inner Thinking Transformer](../wiki/entities/paper-inner-thinking-transformer.md) — ACL 2025 的 token 级动态深度与残差思考：相同参数可多用计算提升语言准确率，但无机器人闭环验证；同时核算 FLOPs、训练显存和 P95 延迟。
- [Variable-Width Transformers｜可变宽度 Transformer](../wiki/entities/paper-variable-width-transformers.md) — 在固定深度和近似参数预算下重分配层宽；把平均 KV 缓存容量与目标设备上的实际时延分开测。
- [PonderLM-2：连续潜思考预训练](../wiki/entities/paper-ponderlm-2.md) — 对照同推理 FLOPs 的大小骨干；另算 Jacobi 训练成本、额外缓存槽及预填充开销。
- [Loop Behind：循环语言模型的后置循环解码](../wiki/entities/paper-loop-behind.md) — 跨 token 并行共享深度，区分解码关键路径、预填充、KV 容量和 FLOPs；先验证跨轮缓存兼容性。
- [Inkling 2 Mini：循环式多模态 Transformer](../wiki/entities/inkling-2-mini.md) — 开放权重的 26.4B MoE 以共享中间 12 层三次循环 + NVFP4/MXFP8 取舍模型体积、内部计算与本地 Agent 延迟；不属于已验证的机器人动作策略。
- [QDA：编码智能体闭环设计量化配方](../wiki/entities/paper-qda-closed-loop-llm-quantization.md) — 固定目标精度和服务核，分开量化搜索预算、长答质量与部署性能；将语言结果外推到机器人任务前要复测。
- [MACaQ：模型无关的 MXFP4 W4A4 校准量化](../wiki/entities/paper-macaq.md) — 逐线性层缩放、旋转、指数筛选与 Flip-Refinement；用于研究低比特模型部署，但需另测机器人闭环质量与实际时延。
- [FP8（8 位浮点格式）](../wiki/concepts/fp8.md) — E4M3 / E5M2 精度分工与训练/推理低比特量化底座
- [Query：机器人低延迟推理与 GPU 排障速查](../wiki/queries/robot-inference-deployment-profiling.md) — 区分部署格式、运行时、主机派发与 CUDA kernel 瓶颈的实测排障框架

### 学完输出什么
- 一份时延归因报告与压缩前后的三项对比（成功率 / 平滑度 / 最坏时延）
- 一句话结论：在当前硬件上，这条栈的架构上限由什么决定——显存、带宽、去噪步数还是通信

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 从控制回路反推函数族 | [人形与腿式策略的网络架构](../wiki/concepts/humanoid-policy-network-architecture.md) |
| Stage 1 | 骨干族谱与三维选型 | [RNN vs CNN vs Transformer vs Mamba](../wiki/comparisons/rnn-cnn-transformer-mamba.md) |
| Stage 2 | 感知编码与表征接口 | [策略的视觉表征](../wiki/concepts/visual-representation-for-policy.md) |
| Stage 3 | 动作头与动作块 | [Action Chunking](../wiki/methods/action-chunking.md) · [Diffusion Policy](../wiki/methods/diffusion-policy.md) |
| Stage 4 | 多模态基座结构件 | [统一多模态 Token](../wiki/methods/unified-multimodal-tokens.md) · [VLA](../wiki/methods/vla.md) |
| Stage 5 | 规模、时延与部署 | [实时性与泛化取舍](../wiki/concepts/embodied-fm-latency-generalization-tradeoff.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [VLA](depth-vla.md) — 本路线 Stage 4 结构件在语义策略方向的完整展开
  - [WAM](depth-wam.md) — 把未来预测并进骨干后的 Cascaded / Joint 两条结构主线
  - [BFM](depth-bfm.md) — 全身控制向基座的骨干与技能空间设计
  - [模仿学习](depth-imitation-learning.md) — 动作头与数据形态的配套关系
  - [具身数据](depth-embodied-data.md) — 架构容量要由数据供给撑住，二者互为上限
  - [扩散与流匹配策略](depth-robotics-diffusion-dit-flow.md) — Stage 3/4 Action Chunking + DiT / Flow Matching 动作头的专题展开
  - [具身测评](depth-embodied-eval.md) — 架构改动要靠分层评测证伪，别只看单一成功率

## 参考来源

- [人形与腿式策略的网络架构](../wiki/concepts/humanoid-policy-network-architecture.md) — 代际演化表与"低层仍是小 MLP"的判断
- [RNN vs CNN vs Transformer vs Mamba](../wiki/comparisons/rnn-cnn-transformer-mamba.md) — 骨干三维对照
- [策略的视觉表征](../wiki/concepts/visual-representation-for-policy.md) 与 [视觉骨干知识链枢纽](../wiki/overview/hub-vision-backbone.md) — 感知侧接口
- [Action Chunking](../wiki/methods/action-chunking.md) 与 [滚动执行](../wiki/concepts/receding-horizon-policy-execution.md) — 输出端结构
- [统一多模态 Token](../wiki/methods/unified-multimodal-tokens.md) 与 [具身大模型选型闭环枢纽](../wiki/overview/hub-embodied-foundation-model.md) — 多模态基座
- [实时性与泛化取舍](../wiki/concepts/embodied-fm-latency-generalization-tradeoff.md) 与 [具身规模法则](../wiki/concepts/embodied-scaling-laws.md) — 规模与时延边界
- Rumelhart, Hinton & Williams, *Learning representations by back-propagating errors*, Nature 1986 — 本路线的起点里程碑（[归档](../sources/papers/rumelhart_backprop_learning_representations_nature_1986.md)）
