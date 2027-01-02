---
type: entity
project_id: dexhot
tags:
  - paper
  - dexterous
  - imitation-learning
status: complete
updated: 2027-01-02
arxiv: "2611.05119"
project: https://dex-hot.github.io/
related:
  - ../methods/imitation-learning.md
  - ../concepts/dexterous-kinematics.md
  - ../tasks/manipulation.md
  - ../concepts/motion-retargeting.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/dexhot_arxiv_2611_05119.md
sources:
  - ../../sources/papers/dexhot_arxiv_2611_05119.md
  - ../../sources/sites/dexhot.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "DexHOT（arXiv:2611.05119）：下一步能否接着转动物体，取决于手指落在哪里。"
authors:
  - "Zhewei Gui"
  - "Anthony Bolton"
  - "Jiyao Zhang"
  - "Zeyuan Chen"
  - "Qiyang Yan"
  - "Tianyu Wang"
  - "Hao Dong"
---

# DexHOT（arXiv:2611.05119）

**DexHOT**（*DexHOT: Learning Hand-Object Configuration Transfer for Dexterous Manipulation*，[arXiv:2611.05119](https://arxiv.org/abs/2611.05119)，[项目页](https://dex-hot.github.io/)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「灵巧操作与示范学习」组。

> 署名核对（2027-01-02）：[arXiv:2611.05119v2 作者元数据](https://arxiv.org/abs/2611.05119v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**下一步能否接着转动物体，取决于手指落在哪里。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DexHOT | DexHOT: Learning Hand-Object Configuration Transfer for Dexterous Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 给灵巧手同时指定物体朝向和手指姿势。DexHOT 把手形和物体姿态一起设为目标，学会短距离调整再串联动作，真机上 200 次姿态转换成功了 123 次。
- 开源结论：**实现待发布**。作者仓库固定快照只提供 README。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

策略的目标是手与物体的配置关系，不是固定抓取姿态；先用近邻目标训练可复用控制器，测试时由贪心选择器将大幅度调整拆成有界配置子目标。每个端点已验证也不能保证端点间动态可行，论文把完成率作为经验检验。

## 源码运行时序图

不适用。作者项目页指向 [DexHOT-Code](https://github.com/dex-hot/DexHOT-Code/tree/3ac38349e203b8c8a10676dfc3c13a776ed64c06)，固定快照仅 README 宣布代码待发布；不把论文流程当已公开执行链。

## 实验与评测

表 I 同一策略在 40 个训练物、40 个未见实例、40 个未见类别上的近远 Any2Any 均值为 80.5%、74.4%、64.4%。真机 200 次配置转移整体成功 61.5%；六项长程任务每项五回，完成分数须与前者分别解释。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**给灵巧手同时指定物体朝向和手指姿势：DexHOT 把手形和物体姿态一起设为目标，学会短距离调整再串联动作，真机上 200 次姿态转换成功了 123 次。**

1. 开源边界：**实现待发布**。不能从 README 复跑训练或真机执行。
2. 核心机制：下一步能否接着转动物体，取决于手指落在哪里。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

记录起始配置复现与后续转移失败。论文定义到目标的配置距离不超过 20 mm、连续维持 10 步且不掉物才成功。长程试验的手用冻结策略闭环运行，手臂仍跟随示范得到的腕部轨迹，不是全身自动规划。

## 局限与风险

测试新物体也需要为对象生成配置池；贪心拼接和估计器都会失败。细长工具可能卡在手指间，FoundationPose 也可能失去跟踪；无对象特定权重不等于无物体模型依赖。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [manipulation](../tasks/manipulation.md)
- [motion-retargeting](../concepts/motion-retargeting.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 参考来源

- [dexhot_arxiv_2611_05119.md](../../sources/papers/dexhot_arxiv_2611_05119.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05119](https://arxiv.org/abs/2611.05119)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05119)
- [项目页](https://dex-hot.github.io/)
