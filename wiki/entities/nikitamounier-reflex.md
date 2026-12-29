---
type: entity
project_id: nikitamounier-reflex
project: https://nikitamounier.github.io/reflex/
code: https://github.com/nikitamounier/reflex-code
repository_owner: nikitamounier
weights: https://huggingface.co/nikitamounier/reflex-278m
tags: [repo, robot-policy, vla, flow-matching, action-chunking, latency, manipulation, full-duplex]
status: complete
updated: 2026-12-29
summary: "Reflex 是 278M 名义规模的连续流匹配动作模型，每 200 ms 更新规划、20 Hz 输出未来 1 秒双腕目标；技术博客另剖析 Ora 的动作压缩与记忆，尚非实机验证策略。"
original:
  - ../../sources/blogs/nikitamounier-reflex-full-duplex.md
  - ../../sources/repos/nikitamounier-reflex-code.md
  - ../../sources/models/nikitamounier-reflex-278m.md
sources:
  - ../../sources/blogs/nikitamounier-reflex-full-duplex.md
  - ../../sources/repos/nikitamounier-reflex-code.md
  - ../../sources/models/nikitamounier-reflex-278m.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ./amazon-far-ora-roma.md
  - ./paper-real-time-chunking.md
  - ./paper-hifi-umi.md
---

# Reflex：利用全双工动作模型扩大反应能力

[原文](https://nikitamounier.github.io/reflex/) · [代码](https://github.com/nikitamounier/reflex-code) · [权重](https://huggingface.co/nikitamounier/reflex-278m) · [训练数据](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)

## 一句话定义

Reflex 是 Nikita Mounier 于 2026 年 12 月发布的研究原型，用共享感觉运动 Transformer 和连续流匹配每约 200 ms 生成一段新动作，以更短的观测—执行重叠周期提升对环境扰动的响应潜力；未对机器人数据后训练或报告真实机器人任务成功率。同名[视觉驱动人形反应控制](./paper-reflex-visually-grounded-reactive-humanoid-control.md)不是本项目。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| UMI | Universal Manipulation Interface | 人手持夹爪采集的操作数据 |
| RTC | Real-Time Chunking | 保持已承诺目标的异步动作块衔接 |
| EEF | End Effector | 动作以双腕末端目标表述 |
| DCT | Discrete Cosine Transform | 时间域动作的频率分解 |
| FSQ | Finite Scalar Quantization | Ora 使用的有限标量量化 |
| GDN | Gated DeltaNet | Ora 用于历史压缩的循环层 |

## 为什么重要

仅增加模型的语义智能或动作频率不代表反应更快：旧观测的动作仍可能在执行，且新计划必须遵守已承诺的段。作者倡议将推理委托给异步慢支路并压缩感知/动作，但 Reflex 本身没有独立文本推理器，仍采用全连续 flow matching。所谓 full-duplex 是近似同时感知、规划与执行的工程范式，不是无延迟或真正双并行 token 生成。

## 项目流程（原文与已发布代码）

```mermaid
flowchart LR
  O["双腕 RGB 与时间戳本体状态"] --> E["冻结 DINOv2 与状态编码"]
  L["语言指令"] --> T["冻结 T5 编码"]
  E --> M["共享 Transformer / 4 秒因果历史"]
  T --> M
  N["连续噪声与已承诺动作前缀"] --> M
  M --> F["五步 Euler 流匹配"]
  F --> A["未来 20 步双腕目标"]
  A --> C["每轮推进前 4 步"]
  C --> W["外部动作条件世界模型"]
  W --> O
```

图为公开仿真接口，世界模型需用户提供，并非仓库提供的完整物理机器人闭环；前缀承诺允许重规划时保持尚在执行的 3 个目标。

## 核心机制与部署接口

| 项目 | 已核实值 |
|---|---|
| 规划周期 | 200 ms（5 Hz），不等于 20 Hz 下发速率或端到端实测时延 |
| 双腕 RGB | 每帧左腕、右腕各一幅 RGB；配置为 15 Hz，DINO 输入 224×224，16×16 patch 经 2×2 merge 后每图 8×8 token |
| 本体 | 每手 15 维：0–2 xyz（m），3–8 旋转的两行表示，9 夹爪角（rad），10–14 五个关节角或填零；左手先，valid mask |
| 语言 | 独立指令，T5-base 冻结文本特征，最大 64 token |
| 主干 | 名义 278M，实际权重 275,872,778 参数，24 层 width 1024，16 query / 4 KV heads；另载冻结编码器 |
| 预测 | 20 步 × 2 手 × 10 维 = 400 个连续数；每手 xyz、6D 旋转、夹爪角；5 次 Euler 去噪；20 Hz 共 1 秒 horizon |
| 执行 | 在 `rollout.py` 每轮仅执行前 4 步（200 ms）：完成首步后，对余下已承诺 3 步做固定前缀重规划；下一轮使用重预测后缀 |
| 出口 | 记录坐标系绝对末端姿态/夹爪角，动作时间为 cutoff 后各 50 ms；没有 robot SDK、IK 或关节 PD 接口 |

4 秒可用观测历史保留独立测量与发布时钟；新查询仅看合法历史，不把生成动作查询直接追加到感知 KV。训练用前缀 mask（最长 6 步），首段目标不加流噪声并从损失中排除，后缀 flow target 学习速度场。主干处理动作 query 和历史 token，但这不是 Ora 的自回归离散动作 tokenizer。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant S as sample.py / rollout.py
  participant P as LivePolicy
  participant E as BatchEncoder
  participant M as Reflex
  participant F as sample_actions
  participant W as 外部 WorldModel 协议
  S->>P: reset(instruction)
  P->>E: text_features
  loop 按可用时间传入观测
    S->>P: observe(packet)
    P->>E: encode_images / normalize states
    P->>M: prefill 或 prune + append
  end
  S->>P: predict(cutoff, committed)
  P->>F: 条件流匹配 5 步 Euler
  F->>M: 查询共享主干与观测 KV
  F-->>P: 20×2×10 relative targets
  P-->>S: absolute targets + timestamps
  opt 外部仿真调用
    S->>W: step(首目标)
    W-->>S: 新观测
    S->>P: predict(固定剩余 3 步)
    S->>W: step(剩余已承诺 3 步)
  end
```

## 作者实验：训练伸缩与动作结构

| 实验 | 结果与限定 |
|---|---|
| isoFLOP 拟合 | 等 FLOP 网格 16/32/64 倍预算二次曲线最小值，再拟合 log-loss 对 log-FLOPs；固定参数迁移 CompleteP；独立 CPU 汇总代码重算指数 -0.080631。留出 2.00×、321.17× 的成本点预测损失相对偏差 +0.31%、+1.20%，不等于任务性能可外推 |
| 数据口径 | 作者约 24k 小时；发布 checkpoint 为 HiFi-UMI-2K（约 2,000 h 原始公开数据）和 21,570,048 个 4 秒训练窗口。后者乘积约 23,967 小时，仅为累计窗口时长的计算示例，不是去重录制小时 |
| Reflex 轨迹压缩 | 同场景 PCA 前 4 维解释位置方差 91.21%，跨场景 80.49%；每个腕位置坐标两种低频 DCT（共 12 系数，对应 120 个位置标量）解释 96.63%。 |
| Reflex noise 置换 | 20/400 个线性坡度噪声方向置换产生全维噪声置换的 93.90% 腕轨迹变化（均方位移口径）；随机方向 0.37%。零去其余维度后与原轨迹平均差 3.48 mm，全噪声重采样 18.73 mm。这是敏感性分析，不等于压缩模型的成功率 |
| Reflex 历史 | 在 32 来源、128 窗口的记录人类运动上，更真实的过去 80/160 ms 本体位置使 200 ms 预测误差从 281 降到 144 mm²；交换最新两腕位置 token 读取 value 可传播约 98% 的变化。4 个被选注意力头传递 68%，邻近对照不足 1% |

## 与 Ora 的同篇分析：不要把结果算到 Reflex

博客另对 Amazon FAR Ora（独立 9B 模型）做机制解释。Ora 每轮 167 ms、5 步 × 20 维、5 个 4096 类 action tokens；5 action tokens 与 5 learned time embeddings 输入四层 decoder。第二 action token 可解释左右夹爪关闭变化方差 96.05%/97.87%。最后 token 仍可能决定第一目标（指定形状计数任务的首步位置方差 44.37% 由最后 token 解决）。

速度重建暴露了“平滑轨迹可压缩”与快速修正的矛盾：在记录数据离线编码—解码中，8 mm 整体位置偏移保留约 94%，同幅值的线性速度修正仅 4.5%，连续 latent 绕过量化也仅 5.2%。902 次返回型腕运动中采用当前观测基准时方向重建正确率 56.21%，改用上次目标末端基准得到 96.23%；但目标不一定执行成功/IK 不一定精确，向外运动方向对齐也变弱，因此不能直接当作无条件改造建议。外部读出模型能从 GDN 矩阵恢复 Ora 最近动作 tokens（仿真立即/随机为 99.94%/99.61%；记录 ABC 为 99.60%/98.39%），不是 Ora 本身重建证明。视觉角落 patch 仍可能携带运动，改变 patch 的选择性擦除贡献 95% 仅是固定其他计算的介入结果，未实际丢弃 token。进一步干预见[原文](https://nikitamounier.github.io/reflex/#memory)；这些均非 Reflex 自身功能、实际硬件实时性或任务成功率。

## 工程实践与局限

公开源码 Apache-2.0，模型可下载但模型卡未明确 weights license；官方模型声明仅离线/仿真研究、未验证硬件安全。我们的 CPU 复算通过 `python -m experiments.report` 与 `python -m scaling.fit`，用作者保存结果核对上述数字，未重训、未实际载入权重、未验证真机/仿真闭环。预训练所用 24k h 口径不等于独立录制量；源码 `WorldModel` 需要外部实现，故作者视频不等于可直接运行完整世界模型。

实际部署应先独立量测传感器采样与发布延迟、模型完成与动作生效时刻；检查目标坐标、单位、时间序列、夹爪和关节限位、实际位置误差、超时和低层停机。仅靠预测 20 Hz 或模型重规划 5 Hz 无法保证安全地纠正运动。

## 关联页面

- [Action Chunking](../methods/action-chunking.md)：动作预测与实际执行窗口分开。
- [VLA](../methods/vla.md)：共享模型连续动作和离散 token 路线的区别。
- [Ora](./amazon-far-ora-roma.md)：博客的独立对照模型。
- [RTC](./paper-real-time-chunking.md)：承诺前缀约束的对照。
- [HiFi-UMI](./paper-hifi-umi.md)：训练数据来源，而非新 24k 小时独立数据发布。
- [VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md)：部署与动作时域。

## 参考来源

- [作者博客完整归档](../../sources/blogs/nikitamounier-reflex-full-duplex.md)
- [官方源码归档](../../sources/repos/nikitamounier-reflex-code.md)
- [公开模型卡与权重溯源](../../sources/models/nikitamounier-reflex-278m.md)

## 推荐继续阅读

- [动作压缩与记忆原文](https://nikitamounier.github.io/reflex/#inside)
- [官方代码实验说明](https://github.com/nikitamounier/reflex-code/tree/39b1f3af5a60f1cca8ac6feee8ec15ea59d07f96/experiments)
