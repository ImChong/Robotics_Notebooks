---
type: entity
project_id: embodied-olympics
project: https://embodied-olympics.embodied-first-exam.ai/
code: https://github.com/mll-lab-nu/embodied-olympics
tags: [benchmark, robot-learning, agentic, simulation]
status: complete
updated: 2026-12-11
summary: "在 18 个仿真运动项目（16 个实时）里评测编码智能体搭建、部署和迭代机器人控制程序，并通过保存版本的复赛分离自身改进与对手变化。"
original:
  - ../../sources/papers/embodied-olympics-2026.md
sources:
  - ../../sources/papers/embodied-olympics-2026.md
  - ../../sources/repos/embodied-olympics.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
  - ./embodied-first-exam.md
  - ./olympicbench.md
---

# 具身奥运：实时竞赛中的智能体机器人基准 | Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition

## 一句话定义

让编码智能体在限定预算内写出机器人控制程序，让程序实际参加仿真比赛，再用比赛记录与固定对手的复赛验证改动是否有用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SSL | Small Size League | 轮式足球采用的小型机器人足球赛制 |
| HSL | Humanoid Soccer League | 人形足球赛制，组队项目有单机器人智能体 |
| CSI | Competitive Self-Improvement | 在固定对手当前或下一版本的对照下，估计自身每次更新带来的平均收益 |

## 为什么重要

一局赢了，可能是自己的程序变强，也可能是对手改坏了。同样，智能体在日志里说“修好了”，不等于程序在新种子上更强。这里把正式赛果、固定对手复赛和对手也更新时的版本交叉赛分开。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 西北大学（Northwestern University）、斯坦福大学、卡内基梅隆大学 |
| 作者 | Chi Gui、Pingyue Zhang、Kangrui Wang、Changhe Chen、Qineng Wang 等 |
| 规模 | 6 种仿真载体、18 项运动；实时项目 16 个，冰壶和台球是轮流制 |
| 榜单 | Season 1 有 16 个奖牌项目；网球与沙滩排球为表演赛。首次开放排名仅轮式足球，固定测试与持续学习分榜 |
| 开源 | 基准代码 MIT，第三方另许可；官方记录、复赛与参赛协议见仓库 |

## 核心原理

官方比赛只向参赛程序提供带延时的感知、本体和裁判信息；开发席私有练习环境的权限与正式场不同。程序发低层命令。在实时项目的比赛阶段，动作迟到也不会让世界等；准备期与得分后的复盘窗则会暂停比赛进程。

- **Episodic：** 每局重新开工作区。仍可在局内复盘和换程序，不等于冻结控制代码。
- **Continual：** 系列内保留代码、训练权重、笔记和先前比赛证据。开放排名协议 v1.5 的轮式足球为每系列七局。系列之间从空工作区重开，不把其他系列记忆带进来。
- **Checkpoint Evaluation：** 将部署过的初末版本与固定对手配对复赛；研究中的双边改进还比较跨版本对阵。复赛过程不重新调用模型来开发程序。

## 流程总览

```mermaid
flowchart LR
  Seat["预算内搭建和练习"] --> Game["正式仿真比赛"]
  Game --> Review["暂停复盘，可换控制程序"]
  Review --> Game
  Game --> Evidence["保存部署版本与比赛轨迹"]
  Evidence --> Judge["复核赛果"]
  Evidence --> Cross["冻结版本与固定对手或相邻对手版本复赛"]
  Cross --> Report["单独报告程序改进"]
  Judge --> Report
```

## 源码运行时序图

固定提交的[本地轮式足球入口](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/tools/play_local.py) 是无需语言模型的参考程序测试，与正式有模型开发过程的赛程不同。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as tools/play_local.py
  participant PL as 项目插件
  participant Run as core.local.play
  participant Log as 本地记录目录
  participant Replay as core.episode 新进程
  CLI->>PL: 读声明并加载轮式足球插件
  CLI->>Run: 传入 MatchConfig 与内置玩家
  Run->>PL: 提供观测及推进比赛，应用玩家动作
  Run->>Log: 保存 episode.jsonl 与结果摘要
  Run-->>CLI: 返回得分、胜者和状态摘要
  CLI->>Replay: 单独请求回放已记录动作
  Replay-->>CLI: 返回 state_sha，与原 digest 比对
```

## 工程实践

先用本地无模型示例确认记录可以复播；正式条目另锁定比赛版本、容器、对手、种子、席位和预算。复播状态哈希一致只说明记录可核验，并不重现模型的开发决策或证明它能迁移到真机。

## 评测

| 论文证据 | 结果 | 读法 |
|---|---|---|
| Season 1 Episodic | Fable 5.2 获 12/16 金牌 | 不是 12/18 项实时成功，也不是持续学习赛季成绩 |
| 局内初末版本 | 固定对手复赛中，232 个可比较席位场次仅 17 个显著改善 | 有版本又可复赛的子集，不是全部场次 |
| 轮式足球对固定冠军软件 | GPT-6.2 Astra 前 5 局败、末 2 局胜；冻结版本离线平均比赛积分 0.06→0.50 | 冠军软件是 TIGERs Mannheim 的 Sumatra；不是与实物球队对抗，也不是七局中五成胜率 |
| 自评与实测 | 321 次可分析更新中，78% 自称更好，13% 复赛测得改善 | 自述与统计检验不等价 |

## 结论

这里最值得复用的是把“比赛赢了”和“程序改好了”拆成两项可核验的结果。

- 保存入场程序与每个部署版本，不能只保存最后一个赢家。
- 对同一固定对手、不同种子和换边条件比较，再单列变化的对手。
- 分开记录工作区继承、追加工程时间与模型预算，不把赛季增益全部归因于比赛经验。

## 与其他工作对比

[OlympicBench](./olympicbench.md) 以 Unitree G1 体育任务控制器为主；[Embodied First Exam](./embodied-first-exam.md) 也有同名任务套件，两者都不等同于这个独立竞赛的榜单。

## 局限与风险

所有竞技在仿真里完成；项目所说的实时与真实硬件约束均不等于真机验证。Episodic 每对智能体在每项目只有一场正式对战；复赛不重跑开发过程。七局双边更新实验只覆盖轮式足球，行为注释也有模型评审偏差。此处未运行模型、仿真或比赛。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身评测纵深路线](../../roadmap/depth-embodied-eval.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 归入其 ③ 策略任务成功率评测层，补充固定对手复赛与版本交叉赛口径

## 参考来源

- [官方论文全文核对](../../sources/papers/embodied-olympics-2026.md)
- [官方实现、许可与开放榜单协议](../../sources/repos/embodied-olympics.md)

## 推荐继续阅读

- [开放排名协议 v1.5](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/docs/OPEN_RANKING_PROTOCOL.md)：看正式排名、预匹配选手和冻结程序池如何区分。
