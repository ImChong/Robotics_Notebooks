---
type: entity
tags:
  - visuo-tactile
  - tactile-sensing
  - embodied-data
  - robot-manipulation
  - dataset
  - sim2real
  - texas-am
  - google-deepmind
  - cmu
  - stanford
  - yale
  - microsoft
  - nvidia
  - meta
  - uw
  - northwestern
  - sony
  - georgia-tech
  - berkeley
status: complete
updated: 2026-12-08
original:
  - ../../sources/papers/touchscale_arxiv_2610_10288.md
project_id: touchscale-visual-tactile-dataset
arxiv: "2610.10288"
project: https://touch-scale.github.io/
code: https://github.com/phai-lab/touchscale
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/visuo-tactile-fusion.md
  - ../concepts/contact-rich-manipulation.md
  - ./paper-n0-vtla.md
sources:
  - ../../sources/papers/touchscale_arxiv_2610_10288.md
  - ../../sources/datasets/touchscale_huggingface.md
  - ../../sources/sites/touch-scale-github-io.md
  - ../../sources/repos/phai-lab-touchscale.md
summary: "TouchScale 是统一穿戴式采集流程下的人类视觉-触觉交互数据集；论文描述全量约 500 小时，截至 2026-10-19 数据卡托管 100 小时，代码已公开。"
---

# TouchScale: 500 Hours of Human Vision and Touch for Visual-Tactile Learning

## 一句话定义

**TouchScale** 是一个把头戴 RGB-D、双腕 RGB 和双手全掌触觉数据同步记录的人类接触丰富交互数据集，用于视觉-触觉学习和机器人操作研究。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB-D | Red-Green-Blue plus Depth | 彩色图像和深度图 |
| Taxel | Tactile Pixel | 触觉阵列中的单个感测单元 |
| cIoU | Contact Intersection over Union | 预测接触区域与真实接触区域的交并比 |
| CoP | Center of Pressure | 压力中心位置 |
| VTLA | Vision-Tactile-Language-Action | 视觉、触觉、语言与动作联合策略 |

## 为什么重要
第一视角视频记录手如何移动，却不能直接告诉模型手指在哪里接触、压力如何变化。TouchScale 用同一可穿戴采集流程同步记录头部 RGB-D、两侧腕部 RGB 和双手触觉，提供对接触状态的直接监督。它关注的是人类交互数据如何帮助触觉预测、视觉表征学习及后续机器人操作。

## 核心原理
论文描述的 full TouchScale 包含约 500 小时、约 87,000 episodes、约 2,000 个任务描述和 1,500+ 个物体。采集覆盖日常活动及结构化操作任务；每只手套有 880 个 taxels，记录手指和掌心的法向压力信号。统一的设备与时间同步流程使多个传感流能按 episode 对齐。

当前公开仓库的范围与论文全量不同：截至 2026-10-19，Hugging Face 数据卡显示已发布 100 小时、15,324 episodes、929 个任务描述、22 种场景和 905+ 个物体；全量 500 小时仍标记为计划在 2026 年 11 月前发布。下载数据文件需要同意分享联系信息。

论文列出的作者机构包括：得克萨斯农工大学、Google DeepMind、CMU、斯坦福大学、耶鲁大学、微软、Overfit Lab、NVIDIA、利物浦大学、Meta、华盛顿大学、西北大学、索尼、佐治亚理工学院和加州大学伯克利分校。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 录制批次
  participant S as check_sync
  participant Q as run_qc
  participant I as integrity.check
  participant V as verdict.run_episode
  U->>S: 提供头戴和手套时间戳
  S->>U: 报告对齐误差与缺帧
  U->>Q: 交入待检 episode
  Q->>I: 核验各流完整性
  Q->>V: 对通过检查的 episode 逐手判定
  V->>Q: 返回判定和原因
```

图覆盖公开的录制后同步检查与触觉质检。

> 核对依据（2026-12-08）：[`phai-lab/touchscale@5bcfd286`](https://github.com/phai-lab/touchscale/tree/5bcfd2862325b14f728cdd8e4e95a2ae72c82b67) 的 [`qc/check_sync.py`](https://github.com/phai-lab/touchscale/blob/5bcfd2862325b14f728cdd8e4e95a2ae72c82b67/qc/check_sync.py)、[`qc/run_qc.py`](https://github.com/phai-lab/touchscale/blob/5bcfd2862325b14f728cdd8e4e95a2ae72c82b67/qc/run_qc.py)、[`qc/touchscale_qc/integrity.py`](https://github.com/phai-lab/touchscale/blob/5bcfd2862325b14f728cdd8e4e95a2ae72c82b67/qc/touchscale_qc/integrity.py)、[`qc/touchscale_qc/verdict.py`](https://github.com/phai-lab/touchscale/blob/5bcfd2862325b14f728cdd8e4e95a2ae72c82b67/qc/touchscale_qc/verdict.py)。

## 工程实践
论文没有把人手动作重定向成机器人动作。TouchScale 被用于机器人策略的视觉-触觉 mid-training，之后再用机器人示范做本体相关后训练。作者在四个真实接触丰富操作任务上报告平均成功率从 22.5% 提升至 57.5%。

触觉预测结果需按比较口径读取：

- **同规模比较：** 约 16 小时 TouchScale 对 EgoTouch 的训练数据，在未见过的 EgoTactile 传感器上 contact IoU 分别为 0.181 和 0.134。
- **TouchScale 数据扩展：** 从约 10% 到完整训练集时，论文报告 cIoU 从 0.311 增至 0.383。
- **策略 mid-training：** 四个任务平均真实机器人成功率比较是 22.5% 与 57.5%，属于论文设定的 mid-training 和机器人后训练流程。

因此，摘要中“0.134 到 0.383”的简写不是同规模数据对照；做技术比较时应引用论文中匹配规模的具体实验表格。

## 官方代码与开放范围

TouchScale 官方代码仓库公开了数据质量检查流程，以及 N0-VTLA 的视触觉 mid-training 和机器人 post-training 入口。README 提供 `train_stage1.sh` 和 `scripts/posttrain.sh` 的运行说明；训练依赖相应数据、归一化文件与模型权重。

代码仓库主体采用 MIT License，但 `n0-vtla/` 派生部分沿用 CC BY-SA 4.0，N0-VTLA 权重受 Gemma Terms of Use 约束。数据集另采用 CC-BY-NC-4.0，且访问文件前需同意分享联系信息。代码、权重与数据许可应分别核对；公开代码不代表数据已全量发布或可商业使用。

## 数据示意

```mermaid
flowchart LR
  A["人类双手操作任务"] --> B["统一可穿戴采集"]
  B --> C["头戴 RGB-D"]
  B --> D["左右腕部 RGB"]
  B --> E["双手触觉手套"]
  C --> F["共享时间戳与 episode"]
  D --> F
  E --> F
  F --> G["触觉预测与视觉表征学习"]
  G --> H["机器人策略视觉-触觉 mid-training"]
  H --> I["机器人示范后训练与真机评测"]
```

## 常见误区或局限
当前 Hugging Face 数据卡标注 CC-BY-NC-4.0，且访问文件前需要同意分享联系信息。非商业许可对商业机器人训练、产品开发或服务部署有实质影响；使用前应直接核对数据卡的完整条件。论文里的 500 小时是全量数据集规模，当前公开的 100 小时应单独标注，不能把计划发布写成已经可获取。

## 关联页面

- [触觉感知](../concepts/tactile-sensing.md)
- [视觉-触觉融合](../concepts/visuo-tactile-fusion.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [N0-VTLA](./paper-n0-vtla.md)
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 人类交互预训练与机器人示范后训练是两个阶段，须分别检查动作监督来源。
- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md) — 压力时序可供接触反馈研究参考，但人类手套读数需先完成传感器与机器人接口对齐。

## 参考来源

- [TouchScale 论文归档](../../sources/papers/touchscale_arxiv_2610_10288.md)
- [TouchScale 数据集发布归档](../../sources/datasets/touchscale_huggingface.md)
- [TouchScale 项目页核查](../../sources/sites/touch-scale-github-io.md)
- [TouchScale 官方代码归档](../../sources/repos/phai-lab-touchscale.md)
- [arXiv:2610.10288 v2](https://arxiv.org/abs/2610.10288)
- [Hugging Face 数据集卡](https://huggingface.co/datasets/2077AIDataFoundation/TouchScale)
- [项目主页](https://touch-scale.github.io/)

## 推荐继续阅读

- [TouchScale 官方代码仓库](https://github.com/phai-lab/touchscale)
- [TouchScale Hugging Face 数据集卡](https://huggingface.co/datasets/2077AIDataFoundation/TouchScale)
