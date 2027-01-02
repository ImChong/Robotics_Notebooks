---
type: entity
tags:
  - paper
  - vla
  - benchmark
  - evaluation
  - deployment
status: complete
updated: 2027-01-02
arxiv: "2609.25562"
code: https://github.com/xiaoqi-7/IndustrialVLA-Bench
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../queries/vla-deployment-guide.md
  - ./fluxvla-engine.md
  - ../overview/collab-wm-12-papers-technology-map.md
original:
  - ../../sources/papers/industrialvla-bench_arxiv_2609_25562.md
sources:
  - ../../sources/papers/industrialvla-bench_arxiv_2609_25562.md
  - ../../sources/repos/industrialvla_bench.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md
summary: "IndustrialVLA-Bench（arXiv:2609.25562）：多轴可追溯 VLA 评测：LIBERO / LIBERO-Plus / LIBERO-Para 分测干净能力、视觉鲁棒与指令敏感，并记录延迟、显存与证据等级。"
authors:
  - "Yiqi Wang"
  - "Zhifeng Rao"
  - "Jiaqi Zhang"
  - "Xiaoyang Li"
  - "Zhangkai Wu"
  - "Yiqun Duan"
  - "Mingkai Zheng"
  - "Fei Wang"
  - "Shan You"
  - "Taotao Cai"
---

# IndustrialVLA-Bench（arXiv:2609.25562）

**IndustrialVLA-Bench**（*IndustrialVLA-Bench: A Traceable Multi-Axis Evaluation of Open Robot Policy Models*，[arXiv:2609.25562](https://arxiv.org/abs/2609.25562)，[代码](https://github.com/xiaoqi-7/IndustrialVLA-Bench)）来自 [具身智能小站 12 篇盘点](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)。

> 署名核对（2027-01-02）：[arXiv:2609.25562v2 作者元数据](https://arxiv.org/abs/2609.25562v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**多轴可追溯 VLA 评测：LIBERO / LIBERO-Plus / LIBERO-Para 分测干净能力、视觉鲁棒与指令敏感，并记录延迟、显存与证据等级。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| LIBERO | Lifelong Robot Learning Benchmark | 操作基准套件 |
| Bench | Benchmark | 评测协议与工具链 |
| SR | Success Rate | 任务成功率 |

## 为什么重要

- 六个系统 clean LIBERO 平均仅差 1.58 分，但鲁棒性与改写指令摘要可差 14.62 与 31.08 分——部署选型不能只看单一成功率。
- 开源结论：**已开源**（步骤 2.5，2026-09-23）。
- 与 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md) 中同类工作可横向对照。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.25562](https://arxiv.org/abs/2609.25562) |
| **开源** | **已开源** |
| **要点** | 三套件分轴评测；每任务 3 随机种子；protocol-faithful / near-reproduction / pending-verification 分层。 |
| **文内指标** | 官方仓库含环境、启动脚本、逐种子结果与延迟/显存日志；权重与部分仿真资产需按各项目说明下载。 |

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户/脚本
  participant R as 官方仓库
  participant M as 训练/推理
  participant E as 仿真或真机
  U->>R: clone + 安装依赖
  U->>M: 加载配置/权重
  U->>E: rollout / 评测
  M-->>E: 动作或轨迹
  E-->>U: 指标日志
```


## 实验与评测

**原文证据核对：** 表 3 Robust Avg. 只汇总六项非语言扰动；语言专测看表 4 LIBERO-Para，表 3 Language 不池化。NR/PV 行是暂定证据。

- 官方仓库含环境、启动脚本、逐种子结果与延迟/显存日志；权重与部分仿真资产需按各项目说明下载。
- **读法：** 索引级摘要；逐项对照与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md)；与同 arXiv 节点不重复造页。

## 结论

**IndustrialVLA-Bench 把「谁更强」从排行榜变成诊断式协议；复现前核对证据等级与运行成本列。**

1. 开源边界：**已开源** — 以项目页实际链接为准（入库日 2026-09-23）。
2. 核心机制：三套件分轴评测；每任务 3 随机种子；protocol-faithful / near-reproduction / pending-verification …
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 工程实践

复测固定 checkpoint、三个 run 种子和环境预算；将平均墙钟推理耗时、峰显存、模拟成功率分列。

## 局限与风险

只覆盖特选六个 checkpoint 和模拟任务，清洁条件总分差仅 1.58 个百分点，不能直接定义真实产线排序。

## 关联页面

- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [vla-deployment-guide](../queries/vla-deployment-guide.md)
- [fluxvla-engine](./fluxvla-engine.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ③ 策略任务成功率层并带 ④ 真机校准：工业场景 VLA 成功率与部署约束同测

## 参考来源

- [industrialvla-bench_arxiv_2609_25562.md](../../sources/papers/industrialvla-bench_arxiv_2609_25562.md)
- [wechat_embodied_station_12_papers_collab_wm_2026-09-23.md](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)
- [arXiv:2609.25562](https://arxiv.org/abs/2609.25562)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.25562)
- [https://github.com/xiaoqi-7/IndustrialVLA-Bench](https://github.com/xiaoqi-7/IndustrialVLA-Bench)

