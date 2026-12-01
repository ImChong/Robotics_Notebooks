# Awesome Agentic Robots — 《Towards Agentic Robots》官方动态文献索引

- **名称：** Awesome Agentic Robots
- **类型：** repo / literature-index / agentic-robotics / survey-companion
- **官方仓库：** <https://github.com/chonghanqin/Awesome-Agentic-Robots>
- **对应论文：** [Towards Agentic Robots（arXiv:2610.20442v1）](../papers/towards_agentic_robots_arxiv_2610_20442.md)
- **官方说明：** README 自称该综述的 companion repository，组织 Model / Data / Environment / Harness 四功能域与 17 个非互斥类别。
- **开源状态（2026-11-16 核对）：** README、文献数据与索引生成/校验工具公开；LICENSE 为 MIT。**非机器人学习方法代码**，没有本论文独立的训练、推理、ROS 或真机控制流水线。
- **数据入口：** [data/papers.yaml](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/data/papers.yaml)、[data/additional_papers.yaml](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/data/additional_papers.yaml)、[data/publications.yaml](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/data/publications.yaml)、[data/tables.yaml](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/data/tables.yaml)。
- **文献维护工具：** [scripts/validate.py](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/scripts/validate.py)、[scripts/generate_readme.py](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/scripts/generate_readme.py)、[scripts/sync_from_overleaf.py](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/main/scripts/sync_from_overleaf.py)。
- **核对范围：** 2026-12-01 核对固定提交 `56f77326c08b9cc5918d50d379f2c35955bcc2a5` 的 README 说明、分类、各类目录表与引用规则，阅读 CONTRIBUTING，并对两份作品 YAML 做全记录校验、核对覆盖台账与详情路径。仅指定目录，不包括 330 篇原文或全部项目外链。
- **通读：** 已完成
- **一句话说明：** 用于持续按四域十七类检索 agentic-robotics 研究；**不能把当前 main 的新增论文倒推为 2026-10-14 的 v1 论文引用**。

## 使用规则

1. **固定的论文证据：** 引述定义、Table 1、Figure 1/2/7、四项 Outlook 时，请使用 [arXiv 固定 v1](https://arxiv.org/html/2610.20442v1)。
2. **持续更新的索引：** 追踪后续工作用仓库 README 和数据清单，记录查询日期、论文首次公开版本与链接；需要量化/方法结论时再回各篇一手论文。
3. **代码边界：** 这里的 Python 文件负责文献清单同步/校验/生成 README，**不应生成或推断机器人运行时序图**。

## 对 wiki 的映射

- [唯一的综述论文实体节点](../../wiki/entities/paper-towards-agentic-robots-survey.md)：固化 v1 定义与系统分工，提供动态检索资源入口。

## 独立节点补全进度

- [307 条固定快照分批台账](../../docs/checklists/awesome-agentic-robots-node-coverage.md)：记录候选与验收状态，详情链接统一回各自的论文实体。
- [PAFF 独立详情](../../wiki/entities/paper-paff-2212-07398.md)：第一批完成原文与相关源码入口核查。

## Stub 优先阶段补充

按用户要求先保留独立节点与地址。固定快照同时读取主清单 307 条和 additional_papers.yaml 23 条，共 330 条。[全量入口](../../wiki/overview/awesome-agentic-robots-node-index.md)及[逐条台账](../../docs/checklists/awesome-agentic-robots-node-coverage.json)记录来源地址、复用节点与缺失地址。arXiv 摘要/Comments 及部分 HTML 仅用于提取入口，**不代表通读原文**。新节点不生成未经核实的方法或源码图。


## 固定快照复核（2026-12-01）

- [固定提交](https://github.com/chonghanqin/Awesome-Agentic-Robots/tree/56f77326c08b9cc5918d50d379f2c35955bcc2a5)的 `data/papers.yaml` 307 条与 `data/additional_papers.yaml` 23 条合计 330 个不同作品 ID。
- 实跑作者的 `python3 scripts/validate.py`，报告 330 项作品、17 张表、410 个展示条目（作品可跨类）；随后重新生成 README，已跟踪文件没有差异。
- JSON 台账作品 ID 与上游两份 YAML 的顺序相同，本地导航 330 个详情路径与台账逐条相同，全部存在且未重复。项目外链未逐站复查。
