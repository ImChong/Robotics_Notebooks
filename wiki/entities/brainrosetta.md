---
type: entity
project_id: brainrosetta
project: https://brainrosetta.baai.ac.cn/home
tags: [dataset, neuroscience, tokenization, multimodal, baai]
status: complete
updated: 2026-12-25
summary: "BrainRosetta 是 BAAI 的神经科学数据目录和标准化词元数据平台，按物种、模态与访问级别查找，逐步释放 BrainToken 编码数据包。"
original:
  - ../../sources/sites/brainrosetta.md
sources:
  - ../../sources/sites/brainrosetta.md
  - ../../sources/repos/brainmu-mcp.md
related:
  - ./brainmu-mcp.md
  - ../methods/unified-multimodal-tokens.md
  - ../methods/robot-learning-data-pipelines.md
---

# BrainRosetta：AI-Ready 神经科学数据共享平台

## 一句话定义

将来自不同物种、实验范式和记录尺度的既有神经记录经过统一预处理、时钟对齐和词元化，再按数据集组织可发现、可申请、可本地导入的归档。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EEG | Electroencephalography | 脑电电压记录 |
| fMRI | Functional Magnetic Resonance Imaging | 功能磁共振时间体积 |
| MCP | Model Context Protocol | 平台目录与本地分析可通过工具接口调用 |
| QC | Quality Control | 对样本、事件、归档完整性进行质量检查 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京智源人工智能研究院（BAAI） |
| 平台 | [BrainRosetta](https://brainrosetta.baai.ac.cn/home) |
| 数据入口 | [Dataset](https://brainrosetta.baai.ac.cn/dataset)，公开目录逐步发布数据包 |
| 数据工具 | [Brainμ-MCP](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp) · [官方下载器](https://pypi.org/project/brainrosetta-downloader/) |
| 许可 | 按具体原始数据与平台条款判断；MCP 代码 Apache-2.0，不可套用至平台数据 |
| 机器人动作重定向 | 不适用。公开目录按物种和模态检索神经科学记录，BrainToken 用于神经信号的词元建模。 |

## 为什么重要

分离原始记录的尺度、单位及采样差异与模型输入接口，可让研究者不必每次重新处理全部数据。对机器人学习工程的借鉴是保持统一 token 接口的同时保留物理时序、实体 ID、采集场次、许可和 split；不是供机器人实时控制的策略或具身动作训练集。

## 核心机制与流程

```mermaid
flowchart LR
  RAW["原始神经记录及实验事件"] --> PRE["标准预处理与刺激时钟对齐"]
  PRE --> TOK["BrainToken 编码"]
  TOK --> CAT["平台目录及陆续释放的归档"]
  CAT --> AUTH["按条目核对许可、就绪和访问权限"]
  AUTH --> LOCAL["合法下载到本机"]
  LOCAL --> BUNDLE["导入 IDs、码本向量、事件窗"]
  BUNDLE --> EVAL["按场次及留出试次分析"]
```

- 目录按物种、模态、用途或关键词筛选，详情提供数据包就绪、许可、预览与平台标注大小；公开页可匿名查找，下载前仍需账户登录。
- 2026-12-25 实测官方公开 catalog 接口两页总计 **253 条：Human 167、Monkey 56、Mouse 30**。165 Open Access、88 Request Access，235 标注 Open-Source Data。不可把目录数量或标签等同于已就绪可匿名下载、每个数据集都开源、或 BrainToken 训练集规模。
- 匿名详情抽查三个 fMRI 条目均标记 ready、Open Access、CC0，平台自报数据大小从约 1.46 GB 至 30.45 GB；未下载。完整逐节点许可与样本文件未验证。
- 以 neurotoken_dataset_v1 为例，归档 manifest 列出 session、模态、分片及模型指纹；码本元数据核对物种与权重身份，token IDs 每个码本大小 4096，共 8 个，查表得到 64 维向量。按源 sample 的 QC、事件、时间、split 选择窗口，并保存实际不完整窗口。并非每个目录都采用这套归档格式。

## 源码运行时序图

平台后端源码未公开核实，下图是实际公开 Brainμ-MCP 客户端访问与本地归档读取路径，而非平台服务端实现。

```mermaid
sequenceDiagram
  autonumber
  participant U as 研究者
  participant C as MCP catalog.py
  participant R as BrainRosetta
  participant D as download.py
  participant A as archive.py
  U->>C: 调用 search_brainrosetta_datasets
  C->>R: 查询目录或指定 URI 详情
  R-->>C: 返回访问级别和就绪信息
  C-->>U: 返回目录及申请条件
  Note over U,D: 用户先完成所需账号登录与数据审批
  U->>D: 指定 URI 和新建目录
  D->>R: 调用官方下载授权客户端
  R-->>D: 授权后的文件传输
  D->>A: 校验归档、码本及分片存在性
  A-->>U: 提供本地归档检查与导入接口
```

源码见[固定提交](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/tree/c5e7aa55358312177dd7d24572225270331d9a7e/src/brainmu_mcp/brainrosetta)。本次只完成匿名查询及官方本地合成归档测试，未运行授权下载。

## 工程实践

1. 用公开目录检索 URI，再针对 URI 查看 access、data_ready、license、reported_bytes；先估算磁盘空间。即便标注 Open Access 也须按官方说明登录获取访问凭据；Request Access 需获批准。
2. 在本地按官方指南获取数据，不把 Access Key / Secret Key 放进对话、工具参数、公共代码或日志。检查所选模态、下载结果及样本覆盖，不能拿文件数量当有效数据质量。
3. 已有归档由 inspect_brainrosetta_dataset 检查本地有效 session，再用 import_brainrosetta_session 生成 NeuralBundle。已有 IDs 与 codevec 可 CPU 查表，无需模型权重；若选 fMRI 重建则需相应模型。
4. 事件裁剪和归一化上下文不同：所取短窗可能共享更长编码段信息。预测验证按受试者、会话或原始 split 留出，避免将重叠片段泄漏至测试集。

## 局限与风险

目录及详情状态会变化，字段是平台报告，非第三方复现。数据项的许可与伦理条件需逐项审核，脑信号及受试者信息属于敏感科研数据，不能因共享平台而放宽数据治理。公开服务含 AI agent 入口，不代表其行为正确、结果成为医学诊断或此平台自带可用机器人 policy。

## 关联页面

- [Brainμ-MCP](brainmu-mcp.md)：本地搜索、导入、选择与分析工具。
- [统一多模态 Token](../methods/unified-multimodal-tokens.md)：共享接口与实际时间语义的区别。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：跨领域比较记录、时间对齐、数据版本和划分。

## 参考来源

- [平台官方原始资料及匿名查询记录](../../sources/sites/brainrosetta.md)
- [固定版本 MCP 客户端源码归档](../../sources/repos/brainmu-mcp.md)

## 推荐继续阅读

- [官方目录与数据访问](https://brainrosetta.baai.ac.cn/dataset)
- [官方本地归档操作](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/docs/guide_CN.md#rosetta)
