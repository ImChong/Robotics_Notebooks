---
type: entity
project_id: kbl13350-kartsim
code: https://github.com/kbl13350/KartSim
repository_owner: kbl13350
tags: [repo, game-simulation, reinforcement-learning]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/kbl13350-kartsim.md
sources:
  - ../../sources/repos/kbl13350-kartsim.md
related:
  - ../methods/ppo.md
  - ../methods/reinforcement-learning.md
summary: "网页版 KartSim 在同一游戏客户端基础上提供离线卡丁车训练和回放，训练模块用 PyTorch 实现 PPO。"
---

# KartSim：网页版卡丁车与 AI 驾驶训练 | Browser Kart Racing and AI Driver Training

## 一句话定义

kbl13350/KartSim 是网页版《跑跑卡丁车》复刻项目；同仓库的 `kart-train` 把游戏驾驶接到离线训练、成绩分析和操作序列回放。它与同名商业模拟器无关。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| PPO | Proximal Policy Optimization | 从采样回合更新驾驶策略 |
| GAE | Generalized Advantage Estimation | 用回报和价值估计计算优势 |
| Hz | Hertz | 文档中用于区分动作更新频率与物理步进 |

## 为什么重要

驾驶策略的成绩不只是模型的结果。赛道、车辆、速度档、操作频率和环境后端都可能改变回合。这个项目适合观察如何把游戏客户端、训练环境和浏览器回放接起来，以及怎样验证训练成绩能否在另一条执行路径上重现。

## 核心机制

训练模块使用同仓库客户端源码构建环境。策略采样离散驾驶按键，经环境步进取得观测、奖励和终止状态。Python 侧汇总多个环境的样本，以 GAE 和 PPO 更新策略，再导出模型或操作序列供回放。训练入口支持 JS 后端，也可以在部分赛况使用 C++ 后端；不支持时可回退到 JS，比较成绩应记录实际后端。

```mermaid
flowchart LR
    A["赛道、车辆与驾驶配置"] --> B["游戏物理训练环境"]
    B --> C["观测、奖励和终止状态"]
    C --> D["PPO 更新与保存"]
    D -->|"下一轮驾驶动作"| B
    D --> E["浏览器回放与成绩核对"]
```

## 工程实践

固定赛道、车型、速度档和动作频率后再比成绩。作者文档给出的默认动作更新为 31.25 Hz，并可通过不同动作重复数调整；不能当成渲染帧率。以下是静态核对的默认 JS 训练路径，不是联网赛事流程。

```mermaid
sequenceDiagram
    participant P as train.py 策略
    participant V as VecEnv
    participant W as Worker
    participant E as JS env-server
    P->>V: reset 并取得初始观测
    V->>W: 分发策略采样的动作
    W->>E: 将动作交给游戏环境步进
    E-->>P: 经 Worker 返回观测、奖励和结束标记
    P->>P: 汇总回合、计算 GAE 并更新 PPO
```

## 局限

这是游戏内驾驶训练，不是实车自动驾驶基准。未独立安装或运行训练。固定快照未发现根目录明确的软件许可证；作者也注明游戏资源权利归原权利人，不能因为可公开读取仓库就推定可再分发素材。

## 关联页面

- [PPO](../methods/ppo.md)：理解训练入口如何从轨迹更新策略。
- [强化学习](../methods/reinforcement-learning.md)：把模拟器反馈、奖励定义和评测成绩分开记录。

## 参考来源

- [作者仓库](https://github.com/kbl13350/KartSim) · [训练文档](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/kart-train/README.md) · [源码归档](../../sources/repos/kbl13350-kartsim.md)

## 推荐继续阅读

先看训练文档与作者回放格式，再对照源码，确认同一成绩的环境和计时口径。
