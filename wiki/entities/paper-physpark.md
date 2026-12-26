---
type: entity
project_id: physpark
arxiv: "2612.08573"
project: https://physpark-nv.github.io/
institutions: [johns-hopkins, nvidia, ut-austin, harvard]
tags: [paper, world-models, physics, diffusion, wam, robot-learning, johns-hopkins, nvidia, ut-austin, harvard]
status: complete
updated: 2026-12-25
summary: "用11.29小时独立刚体仿真事件给视频世界模型后训练，共享DiT联合生成RGB与3D点状态，并利用轨迹、刚性、能量和动量真值约束；方向注意力允许基础版视频推理移除3D支路，7项RoboTwin仿真策略平均81.6→89.9%。"
original:
  - ../../sources/papers/physpark_arxiv_2612_08573.md
sources:
  - ../../sources/papers/physpark_arxiv_2612_08573.md
  - ../../sources/sites/physpark.md
related:
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - cosmos-3.md
  - robotwin.md
---

# PhySpark：用显式物理监督后训练视频世界模型

## 一句话定义

在预训练视频扩散模型上增加训练期 3D 状态预测分支，用模拟器的真实轨迹、刚体形状、机械能和线动量监督共享模型，使未来画面更符合物理；基础版推理仅保留原视频分支。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DiT | Diffusion Transformer | 视频和3D共享生成骨干 |
| VAE | Variational Autoencoder | 视频与几何时空编码/解码 |
| LoRA | Low-Rank Adaptation | rank32 后训练适配 |
| AdaLN | Adaptive Layer Normalization | 物理参数调制 |
| MAE | Mean Absolute Error | 物理观测绝对误差 |
| OOD | Out-of-Distribution | 未见参数范围或堆叠倒塌 |
| WAM | World Action Model | 联合未来视频和动作的策略 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2612.08573v2](https://arxiv.org/abs/2612.08573v2)，2026-12-16；v1 2026-12-05 |
| 机构 | 约翰霍普金斯大学（Johns Hopkins University）、英伟达（NVIDIA）、德州大学奥斯汀分校（UT Austin）、哈佛大学（Harvard University） |
| 作者 | Deming Li（NVIDIA 实习期间）、Shuang Wu、Yuke Zhu、Yilun Du、Hongyuan Yuan（通讯） |
| 骨干 | Cosmos-Predict2.5 2B、LVP 14B（Wan2.1）、Cosmos 3 Nano 16B |
| 数据 | Isaac Sim / PhysX 6,201 episode，5,469训练，独立物理事件 11.29h（不是GPU训练时间） |
| 开放 | 官方 Code (soon)，未见 PhySpark 权重、专用训练/推理源码、完整数据下载入口 |

## 为什么重要

一段生成视频可能外观清晰、深度和物体轨迹也很连贯，但落地反弹速度、物体刚性或者堆叠失稳的结果仍是错的。PhySpark 把像素生成问题改为可测量的物理状态约束：用理想化碰撞、弹簧、摆、摩擦、倾斜等仿真事件，刻意让物理参数独立变化，减少外观相关噪声；把物理学习注入视频模型，而不是部署时再挂实时物理引擎。

## 流程总览

```mermaid
flowchart TB
  S["Isaac Sim / PhysX 物理事件"] --> V["多视角 RGB 视频"]
  S --> G["固定对应 3D 点状态与参数"]
  V --> F["视频单独微调"]
  G --> H["Hilbert 几何网格与统一物理单位"]
  H --> E["训练 4D VAE，随后冻结"]
  V --> RV["冻结视频 VAE 编码"]
  E --> R3["冻结几何 VAE 编码"]
  F --> D["共享 DiT，rank32 LoRA"]
  RV --> D
  R3 --> D
  D --> P["2D / 3D flow matching"]
  D --> Z["解码干净 3D 预测"]
  Z --> L["轨迹、刚性、机械能、线动量损失"]
  L --> D
  D --> I["基础版部署仅保留视频路径"]
  I --> A["另行任务适配为联合视频动作策略"]
```

## 核心机制

### 1. 3D 物理状态与 4D VAE

- 6201 episode（训练5469、验证69、留出663），28场景类别、12物理族、每事件3相机；18,603段视频是多视角观察而非独立物理事件。30 fps录制，120/240/480 Hz仿真步率与控制Hz无关。留出划分基于 episode，而非相机/帧；试验至少一个参数超训练范围。
- 每帧8192点，动态对象与静态支持各半，固定物理点对应。每点16D：位置3、对象质心平移速度3、绕质心转动切向速度3、参数7（质量、恢复系数；重力、坡角、动摩擦、弹簧刚度/长度）。不适用的参数为占位。将点映射到64×128网格，对象分行，Hilbert 曲线保留局部邻域，同一物理点始终在同一格。
- 物理单位归一化：长度 S 为半场景范围，质量 M 为最大物体质量，τ 为一个 latent frame 时长4/30 s。位置按 S，速度按 S/τ，重力按 S/τ²，能量按 MS²/τ²，动量按 MS/τ 转换，从而不破坏速度与位置的物理关系。
- 4D VAE 从预训练视频 VAE 扩展16输入通道（位置3替代 RGB，剩下13通道新卷积零初始化）。几何网格为93×64×128×16，Nano 压至24×4×8×48，Predict2.5/LVP压至24×8×16×16。几何VAE单独训练后与视频VAE共同冻结。其全通道 roundtrip 对全点平均轨迹误差0.223m，不是无损3D编码；动态点中位8.3cm（Appendix A/C）。

### 2. 共享 DiT 与非对称注意力

独立 patch embedding / output head，其余 DiT block 共享；RGB query 只看 RGB K/V，3D query 同时看视频和3D K/V。相同的时间位置编码，不同空间索引。两路 flow matching，条件 latent 帧保持干净，3D loss 的梯度通过 K/V 与共享权重影响视频。基础版推理不需3D支路或显式物理参数，不代表视频预测等价于物理模拟器。参数条件版训练开放 video→3D 注意力、AdaLN 注入参数；推理通过 scene 参数编码调制视频 token，不要求3D支路，额外参数和尺度选择不是基础模型免费能力。

### 3. Kinematic / Dynamic 物理损失

3D latent 根据 flow 速度还原干净估计后由冻结4D VAE 解码。训练目标为 $L=L_{flow}+\lambda_{traj}L_{traj}+\lambda_{rig}L_{rig}+\lambda_E L_E+\lambda_P L_P$：

- 轨迹：点位置/速度/物理参数回归；刚性：同刚体点对距离相对初始形状不变（四锚点、4n−10条边，按半径归一）。
- 能量：由位置相邻差分的质心速度和拟合旋转得到角速度，计算平移及旋转动能、重力势能、弹簧势能；动量为各刚体质量乘质心平移速度的和。两项以 Huber loss 匹配模拟真值的能量/动量时间曲线，非无条件恒定守恒。模拟有摩擦、碰撞、外界作用；一阶速度较二阶加速度训练稳定。
- 轨迹和动力学约束在中噪声，刚性仅低噪声（Table A1），3D flow / 动力学项先 ramp 300/500 updates。Nano 先4000 video FT，再1500+1500 co-training（noise shift5→2），rank32 LoRA，非11小时完成训练时间。

## 物理预测与下游策略评测对比

### 留出仿真物理观测

Table 1：六种观测（碰撞/反弹恢复系数、自由落体重力、摩擦减速度、弹簧频率和振幅）的几何平均相对误差比：视频预训练1.000→视频FT0.648→PhySpark0.523→参数条件版0.337；3D baseline 1.000→0.605→0.550。不是所有单项都改善。C.4 的视频读出使用 SAM2.1 与模拟标定相机/模拟轨迹指定平面；C.5 同一组观测只纳入所有模型都可读的样本，碰撞视频26、下落重力31、摩擦6；不能把平均比当作663例完整无条件评估。D.1 预测2D/3D同样本时间相关中位0.88、方向0.80，但模拟真值0.98/0.95；两支可能共同偏离真值。

### Physics-IQ（真实录像，不是真机器人控制）

| 固体力学（38/66 情景） | 原预训练 | 纯视频微调 | PhySpark |
|---|---:|---:|---:|
| Cosmos-Predict2.5 2B | 41.39 | 50.16 | 55.60 |
| LVP 14B | 50.25 | 56.67 | 58.69 |
| Cosmos 3 Nano 16B | 49.31 | 52.77 | 58.24 |
| Cosmos 3 Super 64B | 57.74 | — | — |

基准从5帧16fps观察与caption续写、评分未来80帧。最佳相对纯视频FT +10.8%；Nano 58.24 略高于预训练Super 57.74，仅固体力学。完整 overall Nano 48.60，Super 50.04；LVP 相比纯视频FT overall 47.03→46.83，光学/热学下降。GPT-6 Astra 估参 + 默认尺度 Nano 62.75，再由 WMReward 从五种候选尺度的生成视频选优达67.09（相对52.77 +27.1%，**额外估参及五候选成本**，不能视作单次同算力比较）。

### 堆叠稳定性与 RoboTwin 2.0

- 模拟两立方体100景：50→97%；三立方体70景：38.6→91.4%。训练堆叠全稳定；测试56/56稳定保留，105/114倒塌正确；初始尚未明显倒塌的46例由16/46→38/46。视频中的倒塌结果不是机器人控制成功率。
- G.2 7项 **单任务** RoboTwin clean 策略：每任务50示范、100固定场景，7500更新×batch64，同种子。作者报告平均81.6→89.9%（+8.3个百分点），4项堆叠81.0→91.3%，另外3项82.3→88.0%。

| 任务 | Pretrained policy | PhySpark policy |
|---|---:|---:|
| Stack Blocks Two | 86% | 98% |
| Stack Blocks Three | 78% | 87% |
| Stack Bowls Two | 87% | 95% |
| Stack Bowls Three | 73% | 85% |
| Dump Bin Bigbin | 89% | 93% |
| Place Object Basket | 74% | 75% |
| Place Empty Cup | 84% | 96% |

- G.2 输入：Aloha-AgileX 头＋双腕三相机 mosaic 384×320（高×宽）15fps，14关节位置、指令，首轮1帧后续5帧；输出32未来视频帧及32×14标准化的绝对关节指令，执行前24再重规划。30 UniPC steps 无 guidance，无物理参数；**没有报告控制Hz/真机延迟**。PhySpark 固定已有视频权重，新增rank32 task adapter 适配动作。
- G.3 更严格表征对照：完全冻结两个视频骨干和各自LoRA，训练4层约0.958B同初始参数的action module（跨注意力访问9/18/27/36层最后去噪特征）。30步视频先生成，后20 Euler action步骤，训练离线缓存且真实未来帧/动作不进入视频；7项任务联合训练20000更新，单seed42，平均42.4→51.0%，6项上升而三碗下降1pp。G.2与G.3架构和训练协议不同，不能比较绝对成功率得出联合模型一定更好。

## 结论

PhySpark 证明有结构的少量刚体仿真事件可以为预训练视频骨干补充直接的力学监督，且该表征对机器人仿真策略有可测量的迁移价值。

- 训练阶段将3D状态约束写入共享模型，普通视频推理不需要额外3D支路；参数条件与五尺度选优是扩展设置。
- 11.29h 是仿真事件数据长度，不等于 GPU 训练时间、训练机器人示范量或硬件部署耗时。
- 16B 对64B的匹配只成立于报告的固体力学评分，完整物理领域与任务泛化仍有限。
- RoboTwin 结果依赖50示范/任务的另行策略训练、固定仿真评测，不能外推真实机器人、控制频率或复杂接触安全性。

## 源码运行时序图

**不适用：** 官方项目页标注 Code (soon)，未公开模型训练/推理或策略源码；[静态项目仓](https://github.com/physpark-nv/physpark-nv.github.io) 仅同步播放录制视频和展示图表。上图由论文 Fig.2/3 归纳，并非源码调用顺序。

## 工程实践与局限

- 刚体思想实验适合检验碰撞、自由落体、摩擦、弹簧和堆叠；软体、流体、复杂机器人接触尚未充分覆盖。物理参数可受视觉歧义和尺度估计误差影响。
- 在复现验收中分别记录相同骨干的视频-only FT、2D–3D co-training、参数条件与多候选成本；评估报告所有失败/读不出的样本数，保持固定场景、固定权重/种子，独立验证速度/位置、支撑和接触结果。仅指标好不代表视频或机器人动作物理无误。
- 未发布 PhySpark 专用权重/数据/训练代码，无法独立运行；不能把原始 Cosmos 3 Nano 发布当作 PhySpark checkpoint。未下载或实测 GPU 推理及机器人控制。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：训练期多模态物理对齐。
- [VLA](../methods/vla.md)：联合视频动作学习和冻结视频特征对照。
- [Cosmos 3](cosmos-3.md)：基础视频动作模型与专用后训练检查点的区别。
- [RoboTwin 2.0](robotwin.md)：七任务仿真闭环评估。

## 推荐继续阅读

- [Physics-IQ](https://physics-iq.github.io/) — 真实视频物理预测评测。
- [Cosmos 3](https://arxiv.org/abs/2606.02800) — 全模态基础模型。

## 参考来源

- [论文原文归档](../../sources/papers/physpark_arxiv_2612_08573.md)
- [项目页与开源状态核对](../../sources/sites/physpark.md)
