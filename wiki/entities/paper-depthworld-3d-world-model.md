---
type: entity
project_id: depthworld-3d-world-model
tags:
  - paper
  - world-model
  - depth
  - 3d
  - manipulation
status: complete
updated: 2027-01-02
arxiv: "2610.08780"
project: https://www.jaibardhan.com/depthworld
code: https://github.com/Jai2500/depthworld
related:
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
  - ./paper-meco-wam-4d-geometry-cotraining.md
  - ../overview/embodied-station-2026-10-13-34-papers-technology-map.md
sources:
  - ../../sources/papers/depthworld_3d_world_model_arxiv_2610_08780.md
  - ../../sources/repos/depthworld_3d_world_model.md
  - ../../sources/sites/depthworld-3d-world-model.md
  - ../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md
summary: "DepthWorld（arXiv:2610.08780）：先联合校准机器人运动学与多视角外参，再以潜变量空间拼接预测颜色和深度；同预算下优于仅颜色基线。"
original:
  - ../../sources/papers/depthworld_3d_world_model_arxiv_2610_08780.md
authors:
  - "Jai Bardhan"
  - "Josef Sivic"
  - "Vladimir Petrik"
institutions: [cvut]
---

# DepthWorld（arXiv:2610.08780）

**DepthWorld**（*DepthWorld: 3D World Model for Robot Manipulation*，[arXiv:2610.08780](https://arxiv.org/abs/2610.08780)，[项目页](https://www.jaibardhan.com/depthworld)，[代码](https://github.com/Jai2500/depthworld)）来自 [具身智能小站 2026-10-13 盘点](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)，属「世界模型与仿真」组。

> 署名核对（2027-01-02）：[arXiv:2610.08780v1 作者元数据](https://arxiv.org/abs/2610.08780v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2610.08780v1) 中明确匹配的已注册机构：Czech Technical University in Prague。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**先联合校准机器人运动学与多视角外参，再以潜变量空间拼接预测颜色和深度；同预算下优于仅颜色基线。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 世界模型 |
| RGB-D | Color + Depth | 彩色与深度 |
| Extrinsics | Camera Extrinsics | 相机外参 |

## 为什么重要

- 几何一致性需要深度参与世界模型预测。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。项目页链接的 GitHub 仓库可达。
- 同期同组工作见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.08780](https://arxiv.org/abs/2610.08780) |
| **开源** | **已开源** |
| **数据校准** | 多视角初值后联合优化同一台机器的轨迹、相机和关节偏差，将深度接到机器人参考系。 |
| **世界模型** | 同一视角的 RGB 与度量深度潜变量横向拼接，多视角纵向堆叠；可选 PM-DPT 辅助头对机器人坐标点图做监督。 |

## 源码运行时序图

以下对照 [固定提交中的评估脚本](https://github.com/Jai2500/depthworld/blob/6823c13ddcd96484de04604da7d52c9e12f5c86c/scripts/eval_horiz_rollout.py)。动作来自留出轨迹而非闭环策略；闭合的是模型对预测历史的反馈。

```mermaid
sequenceDiagram
  participant Entry as eval_horiz_rollout.py
  participant Data as Dataset_mix_horiz_with_meta
  participant Pipe as CtrlWorldDiffusionPipeline
  participant Metric as eval_horiz_utils
  Entry->>Entry: build_horiz_model 并载入 checkpoint
  Entry->>Data: 取 latent、记录动作和文本
  loop 每个 rollout chunk
    Entry->>Entry: sparse history 与未来记录动作组成条件
    Entry->>Pipe: action_encoder 后生成未来 latent
    Pipe-->>Entry: pred_lat
    Entry->>Entry: 最后一帧写回历史；拼接时去重复锚帧
  end
  Entry->>Metric: decode_horiz_latents 并计算 RGB、深度误差
```

## 工程实践

使用冻结的估计协议先保存相机外参、腕部手眼变换与深度尺度；对外部和腕部视角分开报告误差。仓库给出 RGB+D 两种权重和评估入口；复现还需原始 DROID、DROID-3D 资产与 SVD/CLIP 等资源，未运行权重。

## 局限与风险

自回归存在曝光偏差，长序列中预测误差会积累；贴近物体的腕部视角运动较快且易遮挡，深度准确率较低。视觉预测改善不等于策略成功率或真机安全性提高。

## 实验与评测

- **标定表 1：** 995 个场景上相机间重投影误差 5.84→0.25 px，腕外重投影误差 13.19→1.03 px。这里是作者标定协议，不是机器人抓取精度。
- **预测表 2：** 256 条留出轨迹，各 10 个自回归预测块；RGB-only 外部/腕部 PSNR 22.63/16.98 dB，RGB+D PM-DPT 24.11/18.00 dB。PM-DPT 的优势主要体现在腕部深度；几何指标对比第 3 节生成的目标深度，不是每帧激光真值。

## 与其他工作对比

- 横向索引见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**加深度的世界模型值得在同训练预算下对照仅颜色基线。**

1. 开源边界：**已开源** — 项目页链接的 GitHub 仓库可达。
2. 核心机制：以几何一致性为重点。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [world-action-models](../concepts/world-action-models.md)
- [paper-meco-wam-4d-geometry-cotraining](./paper-meco-wam-4d-geometry-cotraining.md)
- [embodied-station-2026-10-13-34-papers-technology-map](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)
- [Manipulation](../tasks/manipulation.md)：对照融合三维几何校准与深度预测的世界模型所服务的机器人操作任务场景。

## 参考来源

- [depthworld_3d_world_model_arxiv_2610_08780.md](../../sources/papers/depthworld_3d_world_model_arxiv_2610_08780.md)
- [wechat_embodied_station_34_papers_mulligan_2026-10-13.md](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)
- [arXiv:2610.08780](https://arxiv.org/abs/2610.08780)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.08780)
- [项目页](https://www.jaibardhan.com/depthworld)
- [https://github.com/Jai2500/depthworld](https://github.com/Jai2500/depthworld)
