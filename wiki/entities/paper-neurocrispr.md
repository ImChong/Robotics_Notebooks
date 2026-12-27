---
type: entity
project_id: neurocrispr
tags: [paper, weight-space-programming, model-compression, pruning, whole-body-control, vla]
status: complete
updated: 2026-12-26
arxiv: "2612.29914"
project: https://neurocrispr.github.io/
original: ../../sources/papers/neurocrispr_arxiv_2612_29914.md
sources:
  - ../../sources/papers/neurocrispr_arxiv_2612_29914.md
related:
  - ../methods/ai-model-compression.md
  - ../methods/robot-policy-learning.md
  - ../methods/vla.md
  - ./paper-supermimic.md
  - ./paper-pi05-open-world-vla.md
  - ./paper-lewm.md
  - ./paper-weightcode.md
summary: "NeuroCRISPR 用广义舒尔补估算释放活动通道后的不可恢复误差并补偿保留权重，复用释放通道写入受条件控制的行为；压缩、局部编辑与回滚共享机制。"
---

# NeuroCRISPR：通过广义舒尔补的权重空间编程

南京大学与 LogicOrigin，[arXiv:2612.29914v2](https://arxiv.org/abs/2612.29914v2)（v1 名为 ASPIRE，改名不另建论文）。[项目主页](https://neurocrispr.github.io/)。本文是 21 项跨机器人、视觉、语言、音频、科学计算的技术报告；以下突出机器人与工程边界，完整实验见原文归档。

## 一句话定义

某些正在工作的神经元输出可以由其他神经元近似重构，将原贡献搬到保留通道，就能把空出来的通道用于压缩或写入新规则。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WSP | Weight-Space Programming | 在权重中写入行为 |
| G-Schur | Generalized Schur-Complement Absorption | 广义舒尔补补偿 |
| OBS | Optimal Brain Surgeon | 二阶剪枝与补偿 |
| RMSE | Root Mean Square Error | 重构误差 |
| OOD | Out of Distribution | 分布外 |

## 为什么重要

传统直接剪枝即使选中低幅值通道，也可能误伤下游关节动作。G-Schur 根据特征相关和输出权重计算可吸收的部分，估计释放代价并拟合保留权重。与全网络微调不同，小规模可解释编辑可以利用已有特征，但不能凭空学习任意复杂行为。

## 核心原理

### 1. 释放容量

校准激活矩阵 A∈R^(N×d)，输出权重 W∈R^(q×d)，S为保留通道、R为释放通道。对原本被移除的贡献 A_R W_R^T，用 A_S U^T 最小二乘重构。设 G=A^T A/N：

- U*=W_R G_RS G_SS^-1
- W'_S=W_S+U*，W'_R=0
- 最小平方误差为 trace[W_R (G_RR−G_RS G_SS^-1 G_SR) W_R^T]。

条件是给定校准特征与固定 bias；奇异矩阵使用伪逆，深层需要考虑偏差、正则与输出敏感度，依次拟合实际修改后的上游特征。误差下界对固定局部问题成立，不是机器人全局成功率的数学保证。

### 2. 写入新行为

利用释放列设置输入行/偏置做目标与保护条件的门控，输出列给出目标修正；目标/保护特征必须可区分。有效编辑容量不是空闲通道数量，而是目标响应矩阵在保护响应零空间上的秩。Schur-Bus 利用已有连接传递上游特征，并在接收端联合局部条件。

### 3. 组合与恢复

共享补偿与各规则私有权重切片分开储存，可关闭直接修正、返回补偿模型，或者恢复所有原始权重字节。三者不同；回滚还需处理受影响的缓存。新规则仍需校准、独立验证与共同触发测试。

## 流程总览

```mermaid
flowchart TD
  A["预训练模型及校准样本"] --> B["采集激活与原输出"]
  B --> C["G-Schur 估计组删除代价"]
  C --> D["选择通道并顺序补偿"]
  D --> E["部署精度残差检查"]
  E --> F["删除通道获得窄模型"]
  E --> G["复用通道进行门控和输出修正"]
  G --> H["可选跨层 Schur-Bus"]
  H --> I["验证目标、保护及重叠条件"]
  I --> J["保存切片支持撤销"]
```

## 机器人实验与基线对比

| 试验 | 原文结果和条件 |
|---|---|
| π0.5 宽度剪枝 | 移除65.6% FFN，联合 G-Schur 33/40、统一 Wanda-SP 27/40、混合14/40；50%剪枝38/40 |
| π0.5 部署 | LIBERO 383/400→380/400；RTX PRO 5000 46.67→14.21ms，非 embedding 2.83B→0.923B；额外减深减头和轨迹蒸馏1500步，不是仅 G-Schur |
| ProgVLA v2 | Meta-World同索引剪枝250/600、补偿588/600、原模型590/600；FFN 4096→1024，三种子配对 |
| SuperMimic | simulated G1 320/328→307/328，幅值剪枝247/328；参数减少30.2%，Xeon ONNX 单线程中位2.216→1.875ms |
| G1 独立行走策略 | 98维输入、29维输出、策略50Hz、仿真PD500Hz；三组手势72/72平地及171/192扰动。另一编辑0.42秒计算后，32/32仿真后空翻落脚、31/32恢复前进 |
| LeWM-Cube | 24个匹配初始条件联合避障与到达3→15，OOD腕重置仅4/24；新增49 head units及局部2200步，不能说全闭式零参数 |
| π0.5 临时腕相机故障 | LIBERO 32/200→179/200；2000正常帧估计缺失特征并补偿25矩阵，0.05ms仅回退 pointer 的时间，不含观测和推理 |

G1 判据是仿真完成，速度跟踪会退化，扰动失败集中在地形；0.42 秒不是训练一个新运动控制器的时间，也非真机验证。SuperMimic与独立行走模型是两个实验。F.3 输入为730维参考编码32维后与1017维历史拼接，而非 MimicNow 的 observation schema。

## 工程实践

仅 [ProgVLA-GSchur-MetaWorld](https://huggingface.co/wdashidsdfd/ProgVLA-GSchur-MetaWorld/tree/cddd0cf39d483d0fedaf35d3bbbd2266530a48d6) 子实验公开可读取源码、三种子 base 和部分压缩模型，Apache-2.0；基础 checkpoint 哈希前缀与 F.2 一致，但公开 P2 日志96/95.5/98.5%，不同于 v2 配对补偿的 197/194/197 每200次，不能冒充最新版同一精确结果。全21项统一框架源码与编辑后权重尚未确认公开；公开资产不能直接用于任意机器人。此页不宣称实际运行模型。

### 源码运行时序图（仅 ProgVLA 子实验源码）

```mermaid
sequenceDiagram
    participant C as compress_progvla_gschur
    participant O as compute_obs_order
    participant R as solve_gschur_refit
    participant B as CompactBusResFFNBlock
    O-->>C: 预计算通道代价与顺序
    C->>C: 选择预算和保留索引
    loop 各残差块
        C->>R: 参考残差和保留激活
        R-->>C: 新权重和 bias
        C->>B: 物理切片构造窄块
    end
    C-->>C: 可选读出补偿并返回 compact policy
```

公式 NumPy 小矩阵校验只确认局部 Schur cost 与残差一致；不等于模型复现。作者报告的其他视觉、LLM、音频和科学实验以及全部附录性能边界见 [原文归档](../../sources/papers/neurocrispr_arxiv_2612_29914.md)。

## 局限与风险

- 参数吸收可闭式，但部分新行为需局部迭代或蒸馏（π0.5、VGGT、LeWM 等）。分布外校准覆盖、保护子空间与非线性传播限制可编辑范围。
- 动作误差不等于闭环稳定性，速度/接触/地形扰动仍须验证；无真机 G1 后空翻验收，不建议直接把仿真编辑权重部署实机。
- 原始权重恢复需要保存完整修改字节和缓存管理，快速指针切换不是完整恢复时延；语言权限和隐私实验不是系统级安全保证。

## 结论

功能冗余构成可释放容量，但真正可编程能力还取决于目标可识别性、响应独立性及校准覆盖。它提供有条件的压缩与局部编辑工具，而非通用无需训练的技能生成器。

## 关联页面

- [AI 模型压缩](../methods/ai-model-compression.md) / [机器人策略学习](../methods/robot-policy-learning.md) / [VLA](../methods/vla.md)
- [SuperMimic](./paper-supermimic.md) / [π0.5](./paper-pi05-open-world-vla.md) / [LeWorldModel](./paper-lewm.md)
- [WeightCode](./paper-weightcode.md)

## 参考来源

- [原文归档（v2 PDF 实际82页，附录 A–G）](../../sources/papers/neurocrispr_arxiv_2612_29914.md)
- [官方项目](https://neurocrispr.github.io/)
- [ProgVLA 子实验资产](https://huggingface.co/wdashidsdfd/ProgVLA-GSchur-MetaWorld)

## 推荐继续阅读

- [SuperMimic](./paper-supermimic.md)
- [WeightCode](./paper-weightcode.md)
