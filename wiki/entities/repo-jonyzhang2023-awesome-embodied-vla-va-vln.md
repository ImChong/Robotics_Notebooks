---
type: entity
status: complete
project_id: repo-jonyzhang2023-awesome-embodied-vla-va-vln
updated: '2026-12-10'
tags:
- repo
- github
summary: jonyzhang2023/awesome-embodied-vla-va-vln 的独立仓库级详情；收录 700+ 篇 VLA、WAM、VLN、VA 与 MLLM 具身智能文献及仿真基准的 Awesome List 单页索引仓库。
code: https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln
repository_owner: jonyzhang2023
original:
- ../../sources/repos/repo-jonyzhang2023-awesome-embodied-vla-va-vln.md
sources:
- ../../sources/repos/repo-jonyzhang2023-awesome-embodied-vla-va-vln.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# awesome-embodied-vla-va-vln 仓库详情 | jonyzhang2023/awesome-embodied-vla-va-vln

## 一句话定义

`jonyzhang2023/awesome-embodied-vla-va-vln` 是以单份 `README.md` 维护的具身智能研究文献与开源资源导航清单（Awesome List），聚焦视觉-语言-动作（VLA）、世界动作模型（WAM）、视觉-语言导航（VLN）与视觉-动作（VA）等方向。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 视觉-语言-动作模型，融合多模态理解与机器人动作输出的研究主线 |
| WAM | World-Action-Model | 世界动作模型，联合建模物理环境演化预测与动作生成的具身模型类别 |
| VLN | Vision-Language Navigation | 视觉-语言导航，结合自然语言指令与视觉观测的具身导航任务 |
| MLLM | Multimodal Large Language Model | 多模态大语言模型，用于高层具身规划与推理的研究分支 |

## 为什么重要

具身基础模型（VLA / WAM / VLN）在 2024–2026 年间论文与开源项目迭代极快，分散于 arXiv、会议主页与企业博客中。`jonyzhang2023/awesome-embodied-vla-va-vln` 在单一清单内将综述、核心模型（按年份归类）以及上游基准/仿真器集中索引并标注论文、项目页和代码入口，适合用于按时间线与任务范式快速定位原始工作线索。

## 核心机制与资料入口

该仓库仅包含 `README.md` 一个文件，不含有任何代码、模型权重或自动化脚本。其目录表将文献索引分为十大板块：
1. **Survey**：收录 2021–2026 年间具身 AI、世界模型、VLA 动作分词（Action Tokenization）、扩散策略与物理仿真器的综述论文；
2. **VLA & WAM Models**：主索引板块，按年份（2026、2025 等）梳理工业界与学术界代表模型（如 OpenVLA 衍生、$\pi_0$/$\pi_{0.5}$/$\pi_{0.6}$、GR00T N1/1.7、RDT2、UniVLA、Genie Envisioner 等）并附 `[paper]`、`[project]`、`[code]` 或 `[blog]` 链接；
3. **VLN Models**、**VA Models** 与 **MLLM-based Embodied Learning**：按导航、视觉动作策略（含扩散策略）与多模态大模型推理归类；
4. **Physics-aware Policy**、**Sim-to-Real Transfer**、**Benchmark**、**Simulator** 与 **Related Works**：提供评测基准、仿真引擎与关联 Awesome 列表的交叉跳转。

### 索引结构

```mermaid
flowchart LR
  README["README.md 单页文献清单"] --> SURVEY["Survey 综述板块"]
  README --> MODELS["核心模型索引<br/>(VLA & WAM / VLN / VA / MLLM)"]
  README --> INFRA["评测与迁移基础设施<br/>(Physics-aware / Sim-to-Real / Benchmark / Simulator)"]
  MODELS --> LINKS["跳转外部论文 (arXiv/PDF)、项目页与 GitHub 代码库"]
```

## 源码运行时序图

**不适用**：本仓库在提交 `b5786e73` 下目录树仅包含单一 `README.md` 文件，属于纯文献链接导航清单（Awesome List），不包含任何可执行源码、脚本或依赖构建文件。

## 工程实践

- **检索与核对方式**：仓库通过 GitHub PR / Issue 持续增补条目；阅读 `README.md` 时需注意其中部分条目按年份归类（较新条目有时列在年份段下方），检索特定论文建议使用页面关键词查找并直接核对其附带的 arXiv 编号与官方代码仓。
- **二次核实原则**：该清单不提供独立的代码可用性验证或基准复现数据，且存在少量外部链接书写格式瑕疵（例如局部多方括号嵌套）及条目分类主观性，进入工程选型前必须点开原始论文与代码仓库核实许可协议和实验条件。

## 局限

- 本页是对提交 `b5786e73` 下 `README.md` 前 40,000 字符的静态核对（`README.md` 总长超过缓存截断阈值，后半段 VLN/VA/Benchmark 具体列表未在本次文本窗口中完全展开）。
- 仓库未附带 `LICENSE` 文件，仅作为外部公开论文与项目链接的聚合目录，不承载可执行代码或基准测试结果。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln)
- [核对的 README](https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln/blob/b5786e73fd0ffeb57783cdc1e4776b636bc24f86/README.md)
- [档案与版本信息](../../sources/repos/repo-jonyzhang2023-awesome-embodied-vla-va-vln.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
