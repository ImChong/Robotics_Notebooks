---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
doi: "10.52202/079017-1915"
venue: "NeurIPS 2024"
summary: "以带时序先验和虚拟帧的最优传输对齐同一任务的多段视频，训练可用于无监督步骤发现的帧表示。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_noarxiv_130_opel-optimal-transport-guided-procedure.md
sources:
  - ../../sources/papers/sun_awesome_ego_noarxiv_130_opel-optimal-transport-guided-procedure.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# OPEL：最优传输引导的流程学习

**OPEL: Optimal Transport Guided ProcedurE Learning**，Sayeed Shafayet Chowdhury、Soumyadeep Chandra、Kaushik Roy，NeurIPS 2024。[正式论文](https://papers.nips.cc/paper_files/paper/2024/hash/6e4b14e76d0d4f42a9dff031a7a8417b-Abstract-Conference.html) · [源码补件](https://papers.nips.cc/paper_files/paper/2024/file/6e4b14e76d0d4f42a9dff031a7a8417b-Supplemental-Conference.zip)。

## 一句话定义

OPEL 从同一任务的多段视频学习帧表示，再按这些表示聚类得到关键步骤；它用软对齐处理执行速度、顺序与背景差异，不要求两段录像逐帧对应。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
| --- | --- | --- |
| OT | Optimal Transport | 为候选帧对分配软匹配权重 |
| C-IDM | Contrastive-Inverse Difference Moment | 同一视频内的时间邻域对比约束 |
| IoU | Intersection over Union | 对齐后的帧级步骤预测和真值交并比 |

## 为什么重要

同样是装配，演示可能在不同时间开始或交换可并行步骤。若把两条时间轴硬拉成对角线，学习到的相似性就可能主要是视频进度。OPEL 把“特征吻合”和“时间接近”作为不同证据，也允许把无对应帧分给虚拟帧。

## 核心机制

1. 同任务视频分别抽样，用 ImageNet 预训练 ResNet-50 和局部时间上下文构建帧嵌入。先用熵正则 OT 求初始软对齐。
2. 由初始传输峰值构造一个 Laplace 最优性先验，由归一化时间对角线构造另一个先验；混合后二者通过 KL 项参与传输优化，时序接近项和虚拟帧同时控制匹配。虚拟帧允许背景与无对应帧不强行对齐。
3. 训练时合并传输目标、视频内 C-IDM 和视频间的最佳/最差传输对比；评测以聚类得到的匿名步骤编号，经 Hungarian 匹配后再算帧级指标。作者给出了多种聚类或分割设置，不是一个天然的语义标签预测器。

```mermaid
flowchart LR
    V["同一任务的两段视频"] --> E["抽样并提取有上下文的帧表示"]
    E --> P["初始软传输与时序混合先验"]
    P --> T["虚拟帧与正则化传输"]
    T --> L["对比目标训练编码器"]
    L --> C["嵌入聚类"]
    C --> M["匹配真值步骤并计算帧级指标"]
```

## 评测与对比

- §4 表 1 在 EgoProceL 的六个数据组中，以帧级 F1/IoU 给出结果；例如 MECCANO 上 OPEL **39.2/20.2**，GPL-w/o BG **20.7/10.0**；EGTEA-GAZE+ 的 IoU **13.2** 低于同一对照的 **16.0**，不能表述为每项都领先。
- 原文摘要中的 **IoU +22.4%、F1 +26.9%** 是作者相对历史方案的平均改善表述，不是百分点，也不能当作机器人端任务成功率；附录 A.3 的约 12 GB 显存、约 12 h 取自其 15–20 视频任务训练示例。
## 工程实践

- 官方会议 ZIP 的 `README.txt` 要求另备原始视频与 CSV 标注，YAML 覆盖路径，训练生成检查点。脚本含 CUDA 硬调用，即使设置了设备选择也不应当作可直接 CPU 运行；补件没有发现许可证或模型权重，本次仅静态核对。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant Y as 配置与视频数据
    participant T as main_otuprel_exp.py
    participant E as 模型与 OT 损失
    participant P as procedure_learning_eval.py
    Y->>T: 加载 YAML；VideoAlignmentLoader 提供帧对
    T->>E: 编码两段帧并调用 all_loss_otuprel_exp
    E-->>T: 返回损失；累积梯度后更新
    T-->>P: 检查点路径由配置指定
    Y->>P: 读取评估视频与帧级标注
    P->>E: 生成或读取已缓存嵌入
    P->>P: 分割或聚类；对齐后记录指标
```

## 常见误区与局限

- §6 指出：同一步骤采用明显不同物体时，相似性可能不可靠；预设步骤数与评估用真值映射也限制了开放词汇解释。没有输出机器人动作、接触或执行约束。
- NeurIPS 补件的训练/评估代码并不等于完整实验环境；数据许可及使用条件须分别核对。

## 结论

OPEL 用可跳过无对应帧的软传输学习视频步骤表示。结果只支持特定数据上的帧级程序发现，不能视为开放词汇识别，更不能当作可直接执行的机器人策略。

## 关联页面

- [HiERO：第一人称活动层级表征](../entities/paper-sa-ego-127-hiero-understanding-the-hierarchy-of-human-behav.md)：表 2 将 OPEL 与冻结预训练视觉骨干上的不同设定分开比较。
- [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) · [模仿学习](../methods/imitation-learning.md) · [操作任务](../tasks/manipulation.md)。

## 参考来源

- [会议原文与代码核对归档](../../sources/papers/sun_awesome_ego_noarxiv_130_opel-optimal-transport-guided-procedure.md)

## 推荐继续阅读

- 先读论文 §3 和附录 A.1，区分软对齐训练目标与评估时用真值做的编号映射；再读 §4 检查适用数据组。
