---
type: entity
title: "WebDataset: Sharded Training Data · TAR 分片与流式训练数据"
updated: 2026-12-10
status: complete
tags: [tooling, data-pipeline, webdataset]
project_id: webdataset
project: https://github.com/webdataset/webdataset
code: https://github.com/webdataset/webdataset
summary: "WebDataset 用 TAR 分片保存同键样本组件，顺序读取并在训练侧分配、打乱和组批；不负责硬件视频解码。"
original:
  - ../../sources/sites/webdataset-primary.md
sources:
  - ../../sources/sites/webdataset-primary.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/robot-policy-learning.md
  - ./nvidia-dali.md
  - ./nvidia-nvdec.md
  - ./cosmos-curator.md
---

# WebDataset: Sharded Training Data · TAR 分片与流式训练数据

## 一句话定义

WebDataset 是一种 TAR 分片组织约定及 Python 数据管线。同一样本的组件用同一个基本名称，例如 `000001.mp4`、`000001.json`，在同一分片中连续存放。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TAR | Tape Archive | 把多个样本成员打包进分片 |
| I/O | Input/Output | 从存储读取成员字节 |

## 为什么重要

将大量小文件变成较少的顺序读，能减少对象请求和小文件打开开销。图像、视频和标注到手时仍可能是编码字节；要不要解码、选择哪种后端，由接入方决定。

## 核心机制

```mermaid
flowchart LR
  A["观测与标注"] --> B["按同一键写入 TAR 分片"]
  B --> C["按训练 rank 和 worker 分片"]
  C --> D["顺读并拼成样本"]
  D --> E["可选打乱、解码、组批"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant Train as PyTorch 迭代器
  participant DS as WebDataset
  participant Store as 远端流或本地缓存
  Train->>DS: 开始迭代
  DS->>DS: 选择 rank 与 worker 的分片
  DS->>Store: 打开一个分片
  Store-->>DS: 返回 TAR 字节流
  DS->>DS: 逐成员读取并合并连续同键成员
  DS-->>Train: 返回样本或经后续算子组批
```

## 工程实践

- 分开配置分片级顺序和样本缓冲区打乱。多节点训练要显式指定 rank 拆分或重采样策略；审阅的实现默认多节点不允许隐式通过。
- 机器人视频建议保存 episode ID、源时间戳与动作关联键；按 episode 划分训练/评测，避免窗口跨分割边界。

## 局限与风险

顺序读不等于随机寻址；缓冲区打乱不是全局均匀排列。分片数量、尺寸、坏样本过滤和每轮长度都影响各 worker 的有效样本数。`wids` 是独立的索引式读取路径，这里不把它当作默认行为。代码与文档已审，未做存储吞吐实测。

## 关联页面
- [CounterStrike-10K 多视角数据](dataset-counterstrike-10k.md)：同一回合打包、索引取窗并标记视角缺失的公开案例。

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [NVIDIA DALI](./nvidia-dali.md)
- [NVIDIA NVDEC](./nvidia-nvdec.md)
- [Cosmos Curator](./cosmos-curator.md)

## 参考来源

- [上游 README · 固定提交](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/README.md)
- [上游详细文档](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/docs/index.md)
- [Python 管线入口](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/compat.py#L353-L426)
- [TAR 解包与按键分组](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tariterators.py#L128-L267)
- [一手资料核对记录](../../sources/sites/webdataset-primary.md)

## 推荐继续阅读

- [训练数据管线](../methods/robot-learning-data-pipelines.md)：先固定样本、时间戳和动作语义，再定位存储与算子瓶颈。
- [NVIDIA Physical AI 工具链](../overview/nvidia-physical-ai-toolchain-technology-map.md)：区分数据生成、策展、训练与部署。
