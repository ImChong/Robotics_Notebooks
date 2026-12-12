---
type: entity
project_id: cemir-vs-fiser
tags:
  - paper
  - vla
  - policy-learning
status: complete
updated: 2026-12-12
arxiv: "2610.32022"
code: https://github.com/CEMIR-Project/CEMIR
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-181.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-181.md
  - ../../sources/papers/cemir_vs_fiser_arxiv_2610_32022.md
  - ../../sources/repos/cemir_vs_fiser.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "CEMIR vs. FISER（arXiv:2610.32022）：CEMIR与FISER在HandMeThat v2上对比图文扩充与结构化推理；多重比较校正后未见显著差异，提示文本派生图像未必带来新的意图信息。"
---

# CEMIR vs. FISER（arXiv:2610.32022）

**CEMIR vs. FISER**（*CEMIR vs. FISER: a comparative study of reasoning-based and enrichment-based approaches to pragmatic intent recognition*，[arXiv:2610.32022](https://arxiv.org/abs/2610.32022)，[代码](https://github.com/CEMIR-Project/CEMIR)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「VLA、智能体与策略后训练」组。

## 一句话定义

**CEMIR与FISER在HandMeThat v2上对比图文扩充与结构化推理；多重比较校正后未见显著差异，提示文本派生图像未必带来新的意图信息。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CEMIR vs. FISER | CEMIR vs. FISER: a comparative study of reasoning-based and enrichment-based approaches to pragmatic intent recognition | 本文方法 / 基准的简称 |

## 为什么重要

- 合成图文未必补得上未明说的意图。
- 开源结论：**已开源**（步骤 2.5，2026-10-29）。仓库可达（git ls-remote）。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.32022](https://arxiv.org/abs/2610.32022) |
| **开源** | **已开源** |
| **要点** | CEMIR与FISER在HandMeThat v2上对比图文扩充与结构化推理；多重比较校正后未见显著差异，提示文本派生图像未必带来新的意图信息。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 核心流程图

依据原论文方法部分整理，具体实验设置与局限请参阅原文。

```mermaid
flowchart TD
  A["HandMeThat v2 文本轨迹与指令"] --> B["FISER：社会与具身推理提示"]
  A --> C["逐步生成场景叙述"]
  C --> D["FLUX.1 根据叙述生成图像"]
  A --> E["CEMIR：原文本、叙述与图像"]
  C --> E
  D --> E
  B --> F["相同模型与测试集评估"]
  E --> F
  F --> G["配对检验与多重比较校正"]
```

## 源码运行时序图

以下为按仓库入口（`CEMIR-Project/CEMIR`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as CEMIR-Project/CEMIR
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 CEMIR vs. FISER 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**合成图文未必补得上未明说的意图：CEMIR与FISER在HandMeThat v2上对比图文扩充与结构化推理；多重比较校正后未见显著差异，提示文本派生图像未必带来新的意图信息。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：CEMIR与FISER在HandMeThat v2上对比图文扩充与结构化推理；多重比较校正后未见显著差异，提示文本派生图像未必带来新的意图信息。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

比较语用识别时按不同难度和模型报告分层结果，并区分未显著与效果相同。

## 局限与风险

单模型消融并不证明所有骨干与数据里的优势，成功率指标不是实际物理机器人完成率。

### 原文核对：证据与适用边界

Table 1 是总体成功率，Table 3 对每种模型采用显著性检验，Table 4 的消融仅针对 Qwen2.5-Omni-3B。

单模型消融并不证明所有骨干与数据里的优势，成功率指标不是实际物理机器人完成率。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-181.md)

- [cemir_vs_fiser_arxiv_2610_32022.md](../../sources/papers/cemir_vs_fiser_arxiv_2610_32022.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.32022](https://arxiv.org/abs/2610.32022)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.32022)
- [https://github.com/CEMIR-Project/CEMIR](https://github.com/CEMIR-Project/CEMIR)
