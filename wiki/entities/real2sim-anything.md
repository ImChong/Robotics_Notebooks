---
type: entity
status: complete
project_id: real2sim-anything
updated: 2026-12-18
repository_owner: ucwxb
code: https://github.com/ucwxb/Real2Sim-Anything
tags: [repo, robotics, manipulation]
summary: "从操作录像生成可编辑 OpenUSD 资产，对照录像在 Newton 调整场景物理，导出带验证器的 Harbor 任务。"
sources:
  - ../../sources/repos/real2sim-anything.md
original:
  - ../../sources/repos/real2sim-anything.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-software-integration.md
  - ../tasks/manipulation.md
---

# Real2Sim-Anything：从录像重建可评分的仿真任务 | Video-to-OpenUSD Reconstruction and Scored Simulation Tasks

## 一句话定义

从操作录像生成可编辑 OpenUSD 资产，对照录像在 Newton 调整场景物理，导出带验证器的 Harbor 任务。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| USD | Universal Scene Description | 场景、机器人及物体的可编辑描述 |

## 为什么重要

同一个项目把场景复原、物理校准和轨迹验收拆成独立产物，比较时可定位失败在哪一环。

## 核心机制

```mermaid
flowchart LR
    A["相机录像、标定及可选录制动作"] --> B["OpenUSD 重建与 Newton 物理校正"]
    B --> C["Harbor 任务与评分"]
```

## 工程实践与评测

团队：ucwxb（官方仓库所有者）；仓库将 e2RUA 列为引用论文。2026-12-18 08:56 北京时间 Upstar Robotics 日榜第 5，24 小时 +30 星；周榜第 8，7 天 +284 星。官方提供 DROID microwave 和 bottle 示例，分别回放已有 Franka 控制并导出评分记录。

[robot-assets-v1](https://github.com/ucwxb/Real2Sim-Anything/releases/tag/robot-assets-v1)独立发布五类共 25 个机器人描述，包含目录 JSON、压缩资产和 SHA-256 清单。可读目录和资产可校验不等于任一机型的物理参数已验证。[e2RUA](./paper-e2rua.md)是 README 引用的研究；项目与 [RoboQuiz](./paper-roboquiz-1.md)的引用关系不代表共用全部评测。

## 局限与对比边界

回放已有录制不等于新模型闭环成功；场景精校有独立模型与渲染器依赖，未在本次运行。代码 Apache-2.0，第三方资产保留上游许可。

## DROID 回放源码时序

固定版本的 [examples/droid/run.py](https://github.com/ucwxb/Real2Sim-Anything/blob/f6bd385d56a15025d1b2b2f218a5cd1029ec7fe5/examples/droid/run.py) 在回放后调用任务验证器。未运行。

```mermaid
sequenceDiagram
    participant D as DROID 示例入口
    participant P as Pipeline
    participant N as Newton
    participant V as 任务验证器
    D->>P: 准备场景与录制轨迹
    P->>N: replay_recorded
    N-->>D: 保存回放产物
    D->>V: evaluate 读取回放目录
    V-->>D: 汇总评测到 eval_record.json
```
## 关联

- [相关方法](../methods/sim2real-transfer-workflow.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/repos/real2sim-anything.md)

## 继续阅读

先确认录制回放的可视化和 grade/eval_record.json，再区分运行自主策略时引入的新变量。
