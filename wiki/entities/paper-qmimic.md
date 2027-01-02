---
type: entity
project_id: qmimic
arxiv: "2612.49114"
project: https://thomasbi.me/qmimic/
code: https://github.com/thomasbi1/qmimic
tags: [paper, humanoid, motion-tracking, reinforcement-learning, off-policy, unitree-g1, eth, amazon-far]
status: complete
updated: 2027-01-01
summary: "QMimic 放大 HE-FastSAC 与物理全库自测难例采样，单卡 RTX 5090 约10分钟训练10种子各至少一次覆盖129,514条 G1 仿真动作零失败；不依赖动力学模型反传。"
sources:
  - ../../sources/papers/qmimic-arxiv-2612-49114.md
  - ../../sources/sites/qmimic-project.md
  - ../../sources/repos/qmimic.md
original:
  - ../../sources/papers/qmimic-arxiv-2612-49114.md
related:
  - ../methods/sac.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-mimicnow.md
  - ./paper-flashmimic.md
  - ./paper-xmimic-xsoma-2611-20452.md
---

# QMimic：无模型离策略强化学习快速人形动作跟踪

[论文](https://arxiv.org/abs/2612.49114) · [项目页](https://thomasbi.me/qmimic/) · [源码](https://github.com/thomasbi1/qmimic)

## 一句话定义

把 HE-FastSAC 的并行采样、主机回放与网络容量放大，周期性直接在物理仿真筛查全库难动作，用分布式价值函数指导 actor，而非通过世界模型或仿真器梯度反传。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SAC | Soft Actor-Critic | 离策略最大熵强化学习 |
| HE-FastSAC | Heterogeneous-Objective Fast Soft Actor-Critic | 共享网络并行训练不同熵/折扣目标 |
| PD | Proportional-Derivative | 参考位姿加残差后的关节位置伺服 |
| EMA | Exponential Moving Average | 训练后期平滑 actor 与归一化统计 |

## 为什么重要

世界模型能快速做难例筛查和策略优化，但不是分钟级训练的必要条件。QMimic 证明对同一训练动作库，足够大的离策略 learner 和直接仿真筛查也可清除长尾；不必将模拟器接触梯度的准确性当作训练前提。结论不是所有任务都无需世界模型或世界模型路线较差。

| 项目 | 内容 |
|---|---|
| 作者 | Thomas Bi、Carmelo Sferrazza、Raffaello D’Andrea |
| 机构 | 苏黎世联邦理工学院（ETH Zurich）、Amazon FAR |
| 数据 | BONES-SEED 129,514条选定动作（263小时，训练库非未见测试集） |
| 本体 | Unitree G1，NablaEngine 训练仿真 |
| 资源 | Apache-2.0 代码；数据需接受协议；未确认预训练权重 |

## 核心原理

```mermaid
flowchart TD
    A["参考动作与本体历史"] --> B["九目标共享 HE-FastSAC Actor"]
    B --> C["关节参考加残差与 PD"]
    C --> D["32,768 并行 NablaEngine"]
    D --> E["主机紧凑回放"]
    E --> F["随机重标记目标组与 3 步回报"]
    F --> G["分布式双 Critic 更新"]
    G --> B
    B --> H["EMA Actor 每2500迭代物理自测"]
    H --> I["按失败、风险与全库轮转采样"]
    I --> A
```

1. 训练九个熵/折扣组合共享 actor 和 critic；经验跨组复用并随机重标记，部署最低熵、折扣0.99的一组平均 actor。价值网络反传，不对仿真或动力学模型求导。
2. 环境4096→32768，回放4M→32M（33,554,432条），actor四层2048/1024/512/256，双critic四层3072/1536/768/384，batch8192，每迭代8次 critic、4次 actor更新。Muon、bf16、对称网络、最近64步采样占25%。
3. 近期失败额外起点率为 0.1×2^(-t/250)，其余一半轮转、一半按归一化跟踪误差与损失回报乘积平方加权。每2500迭代完整训练库自测约23s；超过30秒的动作按重叠区切片，镜像共享风险。非轮转起点部分安排在失败之前。
4. Actor 读取最近10帧本体与未来10帧参考，总控制步20ms（50Hz）；输出参考的关节残差（最大约1.5 τ_max/k_p）。Critic 额外看到无噪声状态、随机化参数和0.5/1/2/4秒未来参考及剩余时间，不是部署输入。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant T as train.py Trainer
    participant A as HEFastSAC
    participant E as TrackingEnv
    participant R as Replay HostRows
    participant S as SelfTest Sampler
    T->>A: explore actor_input
    A-->>T: action residual
    T->>E: step with reference plus residual
    E-->>T: transition and reward
    T->>R: add draw then write read
    R-->>T: minibatch observations
    T->>A: update random objective groups
    A-->>T: optimized actor critic and EMA
    T->>S: EMA self-test every 2500 iterations
    S-->>T: risk and failure feedback
    T->>T: checkpoint npz CSV
```

独立 `python -m qmimic.evaluate` 通过 NablaPO 评测协议在 MuJoCo Warp 每条完整动作从头至尾回放，不是训练自测。

## 工程实践

官方 [源码](https://github.com/thomasbi1/qmimic/tree/ad691ff2f83618e127ffd8a29642bf62548f1d66) 已核对主要运行入口及核心 learner、采样器。安装需NVIDIA GPU 32GB、RAM 64GB、磁盘60GB、CUDA12、Python3.12；RTX3070 8GB 不满足论文配置。先 `bash tools/setup.sh` 再接受数据协议、运行 `python tools/prepare_data.py bones_seed`；训练 `python -m qmimic.train --log_dir runs/qmimic --iterations 7500`，独立评估 `python -m qmimic.evaluate runs/qmimic --iterations 7500`。32个Python文件静态 AST 解析通过；未执行GPU训练或真机部署。缩放配置只用于分层验证而非10分钟成绩复现。

## 实验与评测

论文表1，动作库相同，但方法各自模拟器、机器人模型与评价；超25cm根高度误差或竖直轴分量差>0.8 判失败。下表是作者转引，不能作为严格控制变量的同一模拟器独立竞赛。

| 方法 | 策略梯度路径 | 训练至零失败 | 15分钟归一化回报 |
|---|---|---|---|
| SuperMimic | 世界模型 | 2×H100 9.8h | 0.896 |
| MimicNow | 世界模型 | RTX5090 15min | 0.954 |
| XMimic v6 | 世界模型 | H100 58s | 0.966（1min） |
| QMimic | critic | RTX5090 10min | 0.958 |

十种子均在约10分钟至少有一次训练仿真自测零失败；不是后续每个checkpoint均为零。训练内自测计时含启动与缓存编译，首次无缓存编译更久；额外曲线测量时间排除。均匀采样消融30min约140条失败；未放大learner约50条失败（迭代更快但准确性差），说明规模和难例采样作用不同。

独立 MuJoCo Warp（附录C）：9.8分钟时7/10种子零失败，12.6分钟时10/10，回报0.953；16.5分钟8/10。此独立模拟器完整轨迹结果不能改称真机或库外泛化。

## 结论

无模型离策略训练已能在同一训练动作库实现分钟级覆盖。
- 最值得复现的是同一训练时间/数据/硬件下，均匀覆盖与难例采样对最后失败片段的影响。
- 按训练内切片自测、独立模拟器整段评测、真机三层报告，不混在单个零失败数值。
- 确认观测历史、参考残差坐标与50Hz时间基，另验收PD与关节顺序。
- 世界模型在XMimic仍取得更快结果；本研究支持一种替代路线，而非否定其作用。

## 与其他工作对比

QMimic 由 critic 提供策略梯度，SuperMimic、MimicNow 与 XMimic 通过世界模型训练策略。各方法的结果使用同一动作库，计时还取决于各自的仿真器、机器人模型和硬件。比较训练成本时，应同时记录每个种子首次零失败的时间和独立仿真复测结果。

## 局限与风险

无真机实验；训练库上的全覆盖不等于新动作泛化。粗失败阈值不等于无碰撞、零位置误差或硬件安全。未做独立相同模拟器同口径速度测试，硬件许可证、数据与内存要求必须核对。开源代码不等于现成策略权重。论文原文已完整通读，源码只核对主要运行链路，未逐行审阅全部辅助模块。

## 关联页面

- [SAC](../methods/sac.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [MimicNow](./paper-mimicnow.md)、[FlashMimic](./paper-flashmimic.md)、[XMimic/XSoma](./paper-xmimic-xsoma-2611-20452.md)
- [行为基础模型纵深路线](../../roadmap/depth-bfm.md)

## 推荐继续阅读

- [HE-FastSAC 作者项目](https://thomasbi.me/hefastsac/)
- [官方 QMimic](https://thomasbi.me/qmimic/)

## 参考来源

- [论文全文归档](../../sources/papers/qmimic-arxiv-2612-49114.md)
- [项目归档](../../sources/sites/qmimic-project.md)
- [代码归档](../../sources/repos/qmimic.md)
