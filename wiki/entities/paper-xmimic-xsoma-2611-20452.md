---
type: entity
project_id: xmimic-xsoma-2611-20452
arxiv: "2611.20452"
code: https://github.com/nico-bohlinger/xsoma
tags: [paper, humanoid, motion-tracking, locomotion, world-model, jax, open-source]
status: complete
updated: 2027-01-02
summary: "联合论文 XMimic 和 XSoma 以可微世界模型、JAX/XLA 编译和多卡流水化加速 G1 动作跟踪与复杂地形速度跟踪；4×H100 下分别 0.86 分钟与 0.77 分钟达规定目标（v1）；2026-12 作者新版 XMimic 用 1/4×H100 分别 58/35 秒覆盖 BONES-SEED 129,514 段，暖编译缓存、Newton 全库评测。"
original:
  - ../../sources/papers/xmimic-xsoma-2611-20452.md
sources:
  - ../../sources/papers/xmimic-xsoma-2611-20452.md
  - ../../sources/repos/xmimic-xsoma-2611-20452.md
  - ../../sources/repos/xmimic-jax.md
related:
  - ../methods/model-based-rl.md
  - ../methods/reinforcement-learning.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-xmimic-jax.md
  - ./paper-supermimic.md
  - ./paper-mimicnow.md
authors:
  - "Nico Bohlinger"
  - "Jan Peters"
---
# XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute / 一分钟内训练人形动作跟踪与地形行走

> 一手资料：[arXiv v1](https://arxiv.org/abs/2611.20452) · [作者最新 14 页 PDF](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf) · [XMimic 源码](https://github.com/nico-bohlinger/xmimic) · [786 条实验记录](https://github.com/nico-bohlinger/xmimic/blob/main/TRIED.md) · [XSoma](https://github.com/nico-bohlinger/xsoma)

> 署名核对（2027-01-02）：[arXiv:2611.20452v1 作者元数据](https://arxiv.org/abs/2611.20452v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**XMimic & XSoma**：联合论文 XMimic 和 XSoma 以可微世界模型、JAX/XLA 编译和多卡流水化加速 G1 动作跟踪与复杂地形速度跟踪；4×H100 下分别 0.86 分钟与 0.77 分钟达规定目标（排除启动/编译）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JAX | JAX numerical computing | 可微与可编译的数值计算框架 |
| XLA | Accelerated Linear Algebra | JAX 编译 GPU 程序的工具链 |
| BPTT | Backpropagation Through Time | 穿过世界模型想象轨迹训练策略 |
| AWLP | Actor–World-model–Learner–Prober pipeline | XMimic 四卡流水分工 |
| SAC | Soft Actor-Critic | XSoma 使用的 Holosoma 比较基线 |

## 为什么重要

传统 RL 的策略更新常被大量环境步数和小 kernel 调度拖慢。作者将学习到的世界模型用作可微仿真动力学，并让训练和采样尽可能保持在 GPU 上，缩短达到具体跟踪指标所需墙钟时间。

## 早期 arXiv v1 核心原理

1. XMimic 对 LAFAN1 的 40 段参考动作进行 Unitree G1 全身跟踪；与 BlinkMimic 共享世界模型想象的策略梯度思路，使用 JAX/XLA 完整编译并将 actor、世界模型、策略学习和失败探测分流到最多四卡。
2. XSoma 复用 Holosoma 的 G1 地形速度跟踪任务、奖励、随机化与终止条件；先在真实模拟交互采集转移、拟合世界模型，再穿过约一秒预测轨迹直接反传奖励来更新策略，源码明确不使用 critic。
3. “一分钟内”仅指连续检查点达标的学习墙钟时间，不包括启动、首次编译、真实机器部署；四卡 XMimic 和 XSoma 处理的是不同任务与不同目标阈值。

## 流程总览

```mermaid
flowchart TD
  Task["G1动作参考 / 地形速度命令"] --> Sim["MuJoCo Warp 并行仿真采样"]
  Policy["当前策略"] --> Sim
  Sim --> Replay["收集状态动作和转移"]
  Replay --> WM["训练可微世界模型"]
  Replay --> Imagine["以当前策略在世界模型中想象轨迹"]
  WM --> Imagine
  Task --> Reward["参考跟踪 / 速度与地形任务奖励"]
  Reward --> Imagine
  Imagine --> Grad["沿想象轨迹回传策略梯度"]
  Grad --> Policy
  Policy --> Eval["按各自目标反复评测检查点"]
```

## 源码运行时序图

以下是 2026-11-19 的 v1 源码入口，保留早期方案作为历史对照（未执行训练）：

```mermaid
sequenceDiagram
  autonumber
  participant Dev as 开发者
  participant Start as train.py
  participant X as xmimic.multi_gpu.run / xsoma.train.main
  participant Sim as MuJoCo Warp与采样器
  participant Buffer as Replay
  participant WM as 世界模型学习
  participant Pi as 想象轨迹与策略更新
  Dev->>Start: 选择XMimic AWLP或XSoma AL
  Start->>X: 解析配置并选择单卡/多卡入口
  loop 训练迭代
  X->>Sim: 使用当前策略采样
  Sim-->>Buffer: 状态动作转移
  Buffer->>WM: 拟合可微动态预测
  WM-->>Pi: 预测模型参数
  Buffer->>Pi: 抽取想象起点
  Pi->>Pi: JAX BPTT与奖励梯度更新
  Pi-->>X: 新策略与训练统计
  end
  X-->>Dev: checkpoint与任务对应评测
```

## 早期 v1 工程实践

- XMimic：python train.py --layout AWLP --log_dir runs/awlp；默认单卡入口在 train.py 内转到 xmimic.single_gpu.run，多卡转到 xmimic.multi_gpu.run，结果由 python -m xmimic.evaluate 评估。
- XSoma：python train.py --layout AL --log_dir runs/x4；其 train.py 设置 JAX runtime 后进入 xsoma.train.main，训练逻辑在 xsoma/train.py；外部 Holosoma 任务参数依照 README 对齐。
- 复现时报告实际 GPU 型号、软件栈、编译时间、达标连续性、随机种子、机器人资产与数据授权；不要直接外推到真机或 RTX 3070。

## 早期 v1 实验与评测

- XMimic：4×H100 NVL 上 40 段 LAFAN1 G1 参考跟踪，严格目标是归一化回报至少 0.82、40 段零失败、连续 3 个评测点保持，平均 0.86 分钟；BlinkMimic 单卡 3.19 分钟。
- XSoma：4×H100 上在 Holosoma 粗糙地形速度/角速度指标（score ≥0.95、≥0.8）连续 3 个检查点达标，平均 0.77 分钟；单卡 Holosoma FastSAC 平均 9.44 分钟。
- 训练耗时均排除启动和编译；4 GPU 更短的墙钟时间不等于使用的 GPU·分钟更省；两种任务的达标阈值不同。

## 2026-12-29 更新：XMimic v6 追踪全部 BONES-SEED

作者官网的最新联合稿已扩展至 14 页、附录 A–G，**arXiv 2611.20452 当日仍为 11 月 16 日 v1**，故以下新成绩来自作者最新 PDF 与代码，并非旧 arXiv v1 摘要。固定 XMimic 代码 [63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。

### 同口径比较与计时

| 作者重跑（5 seeds） | H100 数量 | 进程启动至最终 checkpoint | Newton 零噪声 129,514 条失败数 | 平均归一化回报 |
|---|---:|---:|---|---:|
| MimicNow | 1 | 892 s | 0,0,0,1,0 | 0.953 |
| XMimic v6 `bones1` | 1 | 57.57 s（约 58） | 0,0,0,0,0 | 0.9656 |
| XMimic v6 `bones4` | 4 | 35.30 s（约 35） | 0,0,0,0,0 | 0.9647 |

按作者同型号单卡对照 892/57.57≈15.49×，四卡相对单卡 XMimic 约 1.63× 墙钟加速，但 GPU 秒 141.2 对 57.57。MimicNow 原论文单 RTX 5090 900 s、10 seeds 零失败，**不等于**本表同 GPU 重跑，原公开 checkpoint 在作者 Newton 评估也零失败。训练集取 BONES-SEED 142,220 中 129,514 条（263 h，47,333,530 帧 / 1,007,534 时间片），按 MimicNow 官方 index/hash 核对；不是未见动作评估。每条从第一帧无观测/探索噪声运行一次，骨盆高度误差 >0.25 m 或投影重力竖直分量偏差 >0.8 记失败；初始双腿重叠的片段按协议分开。训练用 NablaEngine，评测用 Newton/MuJoCo Warp，属于 sim-to-sim，不是真机。

**58 s 从 `tools/time_bones.py` 启动 train.py 至 checkpoint 原子保存并 fsync 后计时**，含进程加载、已有编译缓存加载、训练内评测；不含首次编译（数分钟）、23.5GB 受许可原始数据下载、一次性约 6 min 准备、风险片段预检测以及约 10 min 的全库最终评估。首次跑完和确认零失败需要更久。LAFAN1 40 条另有 16.7/9.7 s 连续三点评测达标（完整训练26/11 s），不可混称全库。

### 为什么快：算法与系统共同优化

1. 把参考下一帧关节位置加关节速度前馈项当基础目标，策略仅输出残差；输入最近10帧本体、未来10帧参考编码成32维 latent、未来3帧直接旁路；单卡另外提供23个身体点的位置/速度跟踪误差，输出29关节目标给 PD。策略控制步长 0.02 s，50 Hz。
2. 先扫描参考的七类风险（离地、高度变化、单脚、非足接触、低骨盆、快速转向、首帧穿地）与稀有姿态，不等待策略在这些片段失败。风险只占10.5%却覆盖基线65–99%失败；单卡 850 轮一次仿真筛选，重点练失败/近失败；四卡还进行三次世界模型筛选及两次仿真筛选。MimicNow 主要靠训练时世界模型全库课程，XMimic 单卡把大部分筛选预算前移。
3. SO(3) 积分加残差的世界模型、pseudo-Huber多步预测、HL-Gauss 分布 critic、权重级左右镜像等变（一次前向而不是两次动作平均）、Muon/NorMuon/Polar Express、梯度预条件和 EMA；自碰撞几何惩罚借用 MimicNow 的预训练距离模型。单卡 4096 env、1150 轮，想象32→64步（650轮切换；2048→1024条）；四卡 15360 env、1800轮、40步，AWLL 一卡采样、一卡世界模型与价值学习、两卡策略梯度流水化；具体权重与采样不同，非简单硬件 scaling。
4. JAX/XLA 编译整个训练循环、bf16 矩乘、native FFI CUDA 融合想象和反传、NablaEngine 采集但不用仿真梯度、两层 AOT 缓存与快速启动。单卡41–44ms/轮、四卡约13ms/轮。
5. TRIED.md 截至12月26日 **786 个唯一实验 ID**；多数探索为单次实验且随版本变化，不可相加当因果增益。五种子消融 R94 去风险/稀有采样 327 次失败，I77 去自碰撞惩罚81次失败，N40 去镜像等变21次失败；完整配方0次，但作者注明部分消融在 A100 其它种子，不是同机严格配对。L28 (b) 五个 H100 时间 59.0/57.6/55.6/57.6/58.0 s；四卡800轮虽有一次0失败，但五种子1/1/6/3/2失败。另五个A100种子在训练模拟器1/1/1/2/0失败；延长到15分钟途中4/30 checkpoint有1–2失败。零失败不是所有随机种子、每个时刻的保证。

### 最新源码运行时序图

```mermaid
sequenceDiagram
  participant D as 数据准备 author_mask / pack_bones
  participant L as run_best.sh / time_bones.py
  participant T as train.py
  participant S as single_gpu.run / multi_gpu.run
  participant P as Nabla采样与WM策略更新
  participant E as eval_bones.py
  D->>D: 校验官方动作索引和缓存，风险分组
  L->>T: 选 bones1 或 bones4 预设，启动计时
  T->>S: 初始化并加载编译缓存
  loop 训练迭代
    S->>P: 采样、拟合世界模型、想象轨迹梯度
    P-->>S: 更新策略及EMA，难例筛选
  end
  S-->>L: 原子保存 ckpt NPZ，fsync 后记录时钟和SHA
  L-->>E: 最终 checkpoint 与 clock.jsonl
  E->>E: 校验选择和SHA，转MimicNow格式，调用原Newton评估并汇总
```

- `tools/eval_bones.py` 默认选择900s预算内最后保存点，`--all` 重建曲线；调用 MimicNow `scripts/evaluate.py`，残差/身体点架构通过 `mimicnow_actor.py` 适配，使用同一 Newton evaluator，而不是整个推理模型原样替换。
- `docs/details.md` 要求 H100 80GB、Linux、驱动580+；数据准备约100GB存储，BONES 需自行申请，代码 MIT 不覆盖数据、LAFAN1 衍生物（CC BY-NC-ND 4.0）。本次仓库树未见公开最终 BONES 策略 checkpoint/逐动作评估文件；TRIED.md 是摘要实验台账而非每条原始日志，不能声称全部可复验。
- 源码 `tools/eval_sim2real.py` 实为 CPU MuJoCo 500Hz 的11项扰动仿真测试，不是 G1 硬件 SDK。没有真机实测或跨动作泛化证据。
- 本地 134 个 Python AST、16 项原仓 CPU 单元测试（clock 3、author_mask 3、audit 10）通过；score 测试缺 torch，workflow 2项因缺 JAX/torch 跳过；未完成 GPU 训练、真实数据下载与检查点推理。
- 最新稿还更新 XSoma：单卡4.2s、四卡6.2s 达 Holosoma 速度阈值；32步想象、分布 critic（不同于 v1 无 critic）、已知地形高度场、辅助奖励梯度与 straight-through 终止；粗糙地形仅厘米级高差，非感知越障。本次仅核查联合新稿的 XSoma 内容，未重跑或重新核查 XSoma 代码。

## 结论

**XMimic & XSoma 的价值应以相同任务协议、训练数据与推理测时边界判断，不能仅依据宣传规模或单一成功率。**

1. XMimic 对 LAFAN1 的 40 段参考动作进行 Unitree G1 全身跟踪；与 BlinkMimic 共享世界模型想象的策略梯度思路，使用 JAX/XLA 完整编译并将 actor、世界模型、策略学习和失败探测分流到最多四卡。
2. XSoma 复用 Holosoma 的 G1 地形速度跟踪任务、奖励、随机化与终止条件；先在真实模拟交互采集转移、拟合世界模型，再穿过约一秒预测轨迹直接反传奖励来更新策略，源码明确不使用 critic。
3. XMimic：python train.py --layout AWLP --log_dir runs/awlp；默认单卡入口在 train.py 内转到 xmimic.single_gpu.run，多卡转到 xmimic.multi_gpu.run，结果由 python -m xmimic.evaluate 评估。
4. 2026-12 新配方以以上版本固定预设与审计口径为准，旧命令属于 v1。

## 与其他工作对比

| 对照 | 关键差异 |
|---|---|
| 已有 XMimic 节点 | 早期独立论文和源码版本的知识归档；本页对应 2611.20452 联合论文并补充 XSoma 地形行走。 |
| Holosoma / FastSAC | 同一地形任务的比较基线，必须保持任务指标与计算资源可比。 |

## 局限与风险

- 全部关键成绩来自训练基准中的仿真任务，未证明真机部署的鲁棒性。
- 多卡同步、旧策略/旧世界模型流水陈旧性以及机器资源成本需要单列。
- 本论文以 XSoma 代码 URL 作为主项目入口；XMimic 已在站内有更早独立工作记录，本页不复制其独立论文主身份。

## 关联页面

- [基于模型的强化学习](../methods/model-based-rl.md)
- [强化学习](../methods/reinforcement-learning.md)
- [人形行走](../tasks/humanoid-locomotion.md)
- [早期 XMimic 独立笔记](./paper-xmimic-jax.md)
- [SuperMimic](./paper-supermimic.md)
- [MimicNow](./paper-mimicnow.md) — 同一动作库与 Newton 评估，区分编译缓存与最终评估时间。
- [人形行为模型纵深](../../roadmap/depth-bfm.md)
- [行走强化学习纵深](../../roadmap/depth-rl-locomotion.md)

## 参考来源

- [论文全文归档](../../sources/papers/xmimic-xsoma-2611-20452.md)
- [作者 14 页最新 PDF](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf)
- [XMimic v6 源码与实验归档](../../sources/repos/xmimic-jax.md)
- [arXiv 原文 v1](https://arxiv.org/html/2611.20452v1)
- [官方代码归档](../../sources/repos/xmimic-xsoma-2611-20452.md)

## 2026-11-19 源码与评测补核

- 联合论文正式 arXiv 身份是 **2611.20452**；XMimic [代码](https://github.com/nico-bohlinger/xmimic) 和 XSoma [代码](https://github.com/nico-bohlinger/xsoma) 是两条可独立运行的训练线，不应按两个新论文实体重复建页。
- **XMimic 0.86 分钟**只覆盖 4×H100 NVL 在 40 段 LAFAN1 达到连续检查点目标的学习时间；不含首次 JAX 编译，也不是全流程复现耗时。
- **XSoma 0.77 分钟**对应另一套粗糙地形速度跟踪阈值，不可直接按训练秒数判定两方法孰优；尚无真机部署结果。

## 推荐继续阅读

- [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/abs/2611.20452)
- [官方代码](https://github.com/nico-bohlinger/xsoma)

