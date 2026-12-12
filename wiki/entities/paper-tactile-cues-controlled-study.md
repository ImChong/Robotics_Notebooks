---
type: entity
project_id: tactile-cues-controlled-study
tags:
  - paper
  - manipulation
  - imitation-learning
status: complete
updated: 2026-12-12
arxiv: "2611.06673"
project: https://xuhaoqin02.github.io/lerobot-tactile/
related:
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../overview/embodied-station-2026-11-06-20-papers-technology-map.md
original:
  - ../../sources/papers/tactile_cues_controlled_study_arxiv_2611_06673.md
sources:
  - ../../sources/papers/tactile_cues_controlled_study_arxiv_2611_06673.md
  - ../../sources/sites/tactile-cues-controlled-study.md
  - ../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md
summary: "Tactile Cues Controlled Study（arXiv:2611.06673）：同一批示范、同一策略骨干下，三项真机任务各测 30 次。"
---

# Tactile Cues Controlled Study（arXiv:2611.06673）

**Tactile Cues Controlled Study**（*Which Physical Tactile Cues Matter for Contact-Rich Imitation Learning? A Controlled Real-Robot Study*，[arXiv:2611.06673](https://arxiv.org/abs/2611.06673)，[项目页](https://xuhaoqin02.github.io/lerobot-tactile/)）来自 [具身智能小站 2026-11-06 盘点](../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md)，属「操作策略与数据」组。

## 一句话定义

**同一批示范、同一策略骨干下，三项真机任务各测 30 次。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Tactile Cues Controlled Study | Which Physical Tactile Cues Matter for Contact-Rich Imitation Learning? A Controlled Real-Robot Study | 本文方法 / 基准的简称 |

## 为什么重要

- 夹爪接触物体后，哪种触觉最有用。仅用视觉成功 52/90 次，加入触觉标记点位移后为 67/90 次，在单独加入的触觉线索中表现最好。
- 开源结论：**公开项目网站，未核实可运行实现**。
- 同期同组工作见 [按路段调速的规划、虚拟房间到真机的人形动作与人类视频缩放：具身智能小站 11-06 期 20 篇阅读坐标](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)。

## 核心机制

将同一视触觉流拆成原始 RGB、法向/深度和标记位移，再与相同外部视觉搭配。第一组固定骨干与融合比较线索；第二组固定全触觉、改变编码器和拼接/交叉注意力，回答不同问题。

## 源码运行时序图

不适用：官方发布链接固定于 a6012ef7620180d135846f2f38032ea985e4b150 时仅为静态项目网站（HTML 与视频），未找到训练或部署实现入口。正文说明实验流程，不作源码执行时序推断。

## 实验与评测

表 I 每任务每设置 30 次，视觉 52/90、全触觉 71/90，单一线索以标记流汇总最高（67/90）。全触觉对每任务最佳单线索仅各多一个成功。表 II 将全触觉保持不变，ResNet 拼接/交叉注意力 71/90→77/90，Sparsh-DINO 75/90→79/90，不能把后者当第一组输入消融数字。

## 与其他工作对比

- 横向索引见 [按路段调速的规划、虚拟房间到真机的人形动作与人类视频缩放：具身智能小站 11-06 期 20 篇阅读坐标](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**夹爪接触物体后，哪种触觉最有用：仅用视觉成功 52/90 次，加入触觉标记点位移后为 67/90 次，在单独加入的触觉线索中表现最好。**

1. 开源边界：核对的是项目网页及实验说明，不是已经开放的训练配置。
2. 核心机制：同一批示范、同一策略骨干下，三项真机任务各测 30 次。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

采集时保留视触觉原图、同步时间戳和派生信号地址；观察接触建立、持续调节与任务完成的失效阶段，而非只保留最终成功。该实验没有直接实测接触力，标记运动不是力传感真值。

## 局限与风险

仅单一视触觉传感器与平行夹爪、三项台面任务；前端结构不完全相同，且没有直接测力。汇总提升不能推出在其他硬件、任务或接触力控制中的因果效果。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)
- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [embodied-station-2026-11-06-20-papers-technology-map](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)

## 参考来源

- [tactile_cues_controlled_study_arxiv_2611_06673.md](../../sources/papers/tactile_cues_controlled_study_arxiv_2611_06673.md)
- [wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md](../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md)
- [arXiv:2611.06673](https://arxiv.org/abs/2611.06673)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.06673)
- [项目页](https://xuhaoqin02.github.io/lerobot-tactile/)
