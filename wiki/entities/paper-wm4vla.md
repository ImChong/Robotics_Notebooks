---
type: entity
project_id: wm4vla
tags: [paper, vla, world-model, real-time, metaworld, kinetix]
status: complete
updated: 2027-01-02
arxiv: "2612.17132"
project: https://wm4vla.github.io/
code: https://github.com/ky-ji/WM4VLA
summary: "按执行时刻对齐世界模型预测与 VLA 动作块，并区分预测时延和完整部署链路时延"
original: ../../sources/papers/wm4vla_arxiv_2612_17132.md
sources:
  - ../../sources/papers/wm4vla_arxiv_2612_17132.md
  - ../../sources/repos/wm4vla.md
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
authors:
  - "Kangye Ji"
  - "Lei Bai"
  - "Huanan Liu"
  - "Ye Li"
  - "Hanyun Cui"
  - "Liuyang Song"
  - "Chenglei Wu"
  - "Hongbo Zhang"
  - "Yuan Meng"
  - "Zhi Wang"
---

# WM4VLA：用世界模型前视补偿执行时延 | Real-Time VLAs with World Model Foresight

> 署名核对（2027-01-02）：[arXiv:2612.17132v2 作者元数据](https://arxiv.org/abs/2612.17132v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

用仍将执行的旧动作预测新动作块开始时的画面，再让视觉语言动作模型按预测画面生成下一块动作。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLA | Vision-Language-Action | 由观察与指令生成动作 |
| WM | World Model | 按动作和时域预测未来观测 |
| RTC | Real-Time Chunking | 基于动作 inpainting 的对照 |
| VAE | Variational Autoencoder | 图像潜变量编码／解码 |

## 为什么重要

异步执行避免机器人停下来等策略，但不能消除输入图像随时间过期。物体在传送带上移动时，动作块晚到和所用画面过旧是不同的失败源。

## 核心原理

**机构**：清华大学、北京大学、Velabot AI。

调度把世界模型与 VLA 串行推理放在旧块执行期间，其预测跨度同时覆盖两部分延迟。动作条件是已承诺动作前缀，时域条件指定只预测目标帧，无须生成每一帧。去掉 CFG、单步 DMD2 蒸馏、LightVAE、编译和选择性解码共同减少视觉预测开销。WM4VLA 使用冻结策略；WM4VLA+ 另对预测观测适配，不能把两者的成绩混用。

## 流程总览

```mermaid
flowchart LR
  A[旧块继续执行] --> B[取当前观测与已承诺动作]
  B --> C[估计完整预测跨度]
  C --> D[世界模型直接生成目标帧]
  D --> E[VLA 生成下一块]
  E --> F[到执行边界切换]
```

## 实验与评测

- §5.4 Table 4：单张 RTX 4090 的预测链路从 4178.7 ms 降至 31.3 ms；不是机器人一轮推理的总时间。Kinetix 预测符号状态，Meta-World 预测视觉观测。
- §5.2 Figure 4：Kinetix 在策略延迟 8 步、预测延迟 1 步的单个设置中，WM4VLA 解题率 68.3%，朴素异步约 36%；这里预测符号状态，不是 RGB 图像。
- §5.2 Table 2：Meta-World MT50 跨所测延迟与难度组的宏平均，适配版 WM4VLA+ 为 63.17%，REMAC 为约 55.74%（据表 2 四档延迟列等权计算）；冻结版 WM4VLA 为 55.91%，不能将适配后的增益全部归于预测。
- §5.2 Table 3：Franka FR3 传送带取网球、放进碗，单方法 50 次；WM4VLA 31/50（平均完成时间 18.04 秒），RTC 26/50，同步 23/50，朴素异步 20/50。附录 D.3 的完整部署平均 144.71 ms、P95 157.74 ms；RTC 平均 341.18 ms。WM4VLA 相对于普通异步增加总延迟，而不是所有设置都更快。
- §C.2：Meta-World 50 项按任务等权的配对分析，WM4VLA+ 相对未适配版平均 61.97%→67.52%；并非主表按难度分组的宏平均。

## 与其他工作对比

RTC 通过对动作块修补来对齐执行，WM4VLA 改的是给动作模型看的观测。视觉更清晰并不是所有任务收益的充分条件。

## 源码运行时序图

[Kinetix 符号状态评测](../../sources/repos/wm4vla.md)的源码路径，不是 31.3 ms 视觉 benchmark 或真机时序：

```mermaid
sequenceDiagram
  participant E as eval_wm4vla_env
  participant W as PrefixActionMLP
  participant P as Flow Policy
  participant S as Kinetix 局部扫描
  E->>S: simulate_prefix 获取仿真未来机器人分量
  E->>W: 正常路径传旧观测、动作前缀与时延特征
  W-->>E: 预测环境状态，与机器人掩码分量合并
  E->>P: policy.action 生成下一动作块
  P-->>E: 未来动作
  E->>S: 旧块前缀和新块前段执行并更新历史
```

历史不足的 warm-up 直接走仿真未来观测分支。这是受控评测路径，不能作为真机可访问未来真值的证据。

## 工程实践

复核时把源图像时间戳、执行块交接、预测/VLA 推理、通信和控制 deadline 分开。项目公开代码和 Meta-World MT50 权重入口；这里没有下载权重或复现结果。

## 局限与风险

单款实机、单动态任务与同一策略的对照不能推出任意机体都有效；长时域的预测误差、超出已承诺动作覆盖的突发扰动仍需处理。

## 结论

按执行时刻对齐世界模型预测与 VLA 动作块，并区分预测时延和完整部署链路时延；应按原论文的输入、评测和运行条件解读。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [arXiv:2612.17132v1](https://arxiv.org/abs/2612.17132v1)
- [官方全文归档](../../sources/papers/wm4vla_arxiv_2612_17132.md)
- [作者项目页](https://wm4vla.github.io/)
- [固定源码归档](../../sources/repos/wm4vla.md)
- [项目仓所列 Meta-World 权重](https://huggingface.co/Kerwin0001/WM4VLA)

## 推荐继续阅读

- [视觉语言动作模型](../methods/vla.md)
- [论文作者项目页](https://wm4vla.github.io/)
