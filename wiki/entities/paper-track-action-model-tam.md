---
type: entity
project_id: track-action-model-tam
arxiv: "2612.22942"
project: https://cvlab-kaist.github.io/TAM/
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/track-action-model-tam-arxiv-2612-22942.md
sources:
  - ../../sources/papers/track-action-model-tam-arxiv-2612-22942.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
summary: "从 TrackCraft3R 初始化；把图像、深度、稠密点轨迹、TCP 与夹爪标签对齐在 MuJoCo 合成示范中。训练动作头时保留轨迹监督，避免点运动预测退化。"
---

# 把三维点跟踪器改造成操作策略 | Track Action Model: Repurposing a 3D Point Tracker as a Generalizable Manipulation Policy

## 一句话定义

从 TrackCraft3R 初始化；把图像、深度、稠密点轨迹、TCP 与夹爪标签对齐在 MuJoCo 合成示范中。

## 英文缩写速查

- **TCP**（Tool Center Point）：工具中心点。

## 为什么重要

倾倒等任务需要协调转运与转腕时机，不能只判断目标物是否被抓住。

## 核心机制

从 TrackCraft3R 初始化；把图像、深度、稠密点轨迹、TCP 与夹爪标签对齐在 MuJoCo 合成示范中。训练动作头时保留轨迹监督，避免点运动预测退化。

```mermaid
flowchart LR
    A["单帧 RGB-D 与任务指令"] --> B
    B["预测稠密三维点轨迹"] --> C
    C["读取任务相关位置的运动潜变量"] --> D
    D["整段 TCP 位姿与夹爪命令"]
```

## 实验与评测

附录 D 的零样本真机每种工况、每方法 10 次，共用对应初始状态；MolmoBot 未参加倾倒。表 1 的 10 条示范另用于适配，按每种摆放 5 次试验列完全与部分成功。

## 与其他工作对比

TAM 直接从运动表征输出动作，不像 NovaFlow 先生成视频再抽三维流。官方仓库有预览，但 README 写明代码和数据待发布，TrackCraft3R 的代码不是 TAM 的实现。

## 工程实践

分开记录完全成功、部分成功与失败，并记录各方法是否参加同一工况。

## 局限

依赖 RGB-D；预训练跟踪器可获取不等于派生策略可运行。

## 结论

从 TrackCraft3R 初始化；把图像、深度、稠密点轨迹、TCP 与夹爪标签对齐在 MuJoCo 合成示范中。

## 推荐继续阅读

复查§3、§4.2–4.3、表 1、附录 D。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [模仿学习：核对示范和执行条件](../methods/imitation-learning.md)

- [方法入口](../concepts/world-action-models.md)
- [应用与验证](../tasks/manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22942v1) · [作者项目页](https://cvlab-kaist.github.io/TAM/) · [官方发布预告](https://github.com/cvlab-kaist/TAM/tree/0e6225135f639bed724eb81ccfe8c6e25898b318)（非实现）
- [核查归档](../../sources/papers/track-action-model-tam-arxiv-2612-22942.md)
