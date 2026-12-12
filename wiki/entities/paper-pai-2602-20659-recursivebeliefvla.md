---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2602.20659"
summary: "将历史压缩成固定大小的递归信念，用它维持遮挡下的任务进度并条件化扩散动作策略。"
related:
  - ../methods/robot-policy-learning.md
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/pai-audit-2602-20659.md
sources:
  - ../../sources/papers/pai-audit-2602-20659.md
  - ../../sources/papers/pai_awesome_2602_20659_recursive-belief-vla.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 递归信念视觉语言动作模型 | Recursive Belief Vision Language Action Models

## 一句话定义

将历史压缩成固定大小的递归信念，用它维持遮挡下的任务进度并条件化扩散动作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| VLM | Vision-Language Model | 视觉语言模型 |
| RGB | Red Green Blue | 实机唯一感知图像模态 |

## 为什么重要

表 II 是不同上下文帧数下的相对显存，不是全栈延迟；表 III 列出删掉帧编码目标、随机潜变量、信念条件的逐步消融。

## 核心机制（归纳）

当前帧表示与既往信念和行动共同更新潜状态；学习随机潜动态以及未来视觉/运动目标，扩散策略从当前信念推导动作，不用每步把完整视频史送回 VLM。

## 流程总览

```mermaid
flowchart LR
  A["读取当前观察和动作"]
  B["更新递归信念"]
  C["条件化扩散动作"]
  D["在遮挡下检查阶段进度"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Vaidehi Bagaria、Bijo Sebastian、Nirav Patel |
| arXiv | 2602.20659 |
| 原文 | [核对版本](https://arxiv.org/pdf/2602.20659v3) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

仿真每任务 40 次，表 I 双物体拾放 77.5%（π0 25.0%）、多物体堆叠 80.0%（42.5%）。UR5 用 RGB 相机，实机 17/25；扩散策略另用 100 条实机轨迹微调，不能写成零样本迁移。

## 与其他工作对比

表 II 是不同上下文帧数下的相对显存，不是全栈延迟；表 III 列出删掉帧编码目标、随机潜变量、信念条件的逐步消融。

## 工程实践

在可见与固定时长遮挡条件下单独跑评估，记录放置后是否重复抓取、碰撞和提前结束；固定历史长度与相同图像预算，确认状态在新回合重置。

## 结论

将历史压缩成固定大小的递归信念，用它维持遮挡下的任务进度并条件化扩散动作策略。

- 复现时落实输入与协议：在可见与固定时长遮挡条件下单独跑评估，记录放置后是否重复抓取、碰撞和提前结束；固定历史长度与相同图像预算，确认状态在新回合重置。
- 对外引用分清证据口径：仿真每任务 40 次，表 I 双物体拾放 77.5%（π0 25.0%）、多物体堆叠 80.0%（42.5%）。UR5 用 RGB 相机，实机 17/25；扩散策略另用 100 条实机轨迹微调，不能写成零样本迁移。
- 不外推超出原文的结论：仅覆盖文中 RoboSuite/LIBERO-Long 与小规模 UR5；固定存储不保证所有关键信息都保留，长时间动态变化与失败恢复仍需验证。

## 局限与风险

仅覆盖文中 RoboSuite/LIBERO-Long 与小规模 UR5；固定存储不保证所有关键信息都保留，长时间动态变化与失败恢复仍需验证。

## 关联页面

- [方法入口](../methods/vla.md)
- [任务或方法入口](../methods/robot-policy-learning.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2602-20659.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2602_20659_recursive-belief-vla.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2602.20659v3)
