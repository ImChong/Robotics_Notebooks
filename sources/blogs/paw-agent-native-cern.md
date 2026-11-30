# Chapter 2: Towards an Agent-Native CERN of AI Robotics · 智能体与真机复现实验

- **类型：** 第一方技术博客
- **机构：** 机器人实验团队（Poke & Wiggle）
- **发布日期：** 2026-10-14
- **原文：** <https://pokeandwiggle.com/blog/agent-native-cern-of-ai-robotics>
- **核对范围：** 通读官方文章全部正文及两次 DSD 修订；核对官方研究复现门户、公开轨迹卡和实验仓库目录，静态追踪 DSD 分支的预设、训练、推理与校验入口。
- **通读：** 已完成

## 核对摘要

- Poker 平台衔接实验智能体和有人运营的机器人农场；论文复现通常选 3–5 项匹配任务，每项训练方法与基线，再在相同初始场景上比较。
- 续跑恢复 BIN 的 1%–99% 分位归一化与裁剪后，该团队报告 DSD 对该基线的 SR 增益为 13.3 个百分点；方向损失权重与原作者实现不同，结论不能归因为裁剪。
- 公开分支可检查部分实验代码，轨迹可审计 Agent 过程。这些材料不足以自托管 Poker、复位服务和整个机器人农场。

## 知识库映射

- [对应章节详情](../../wiki/entities/paw-agent-native-cern.md)
