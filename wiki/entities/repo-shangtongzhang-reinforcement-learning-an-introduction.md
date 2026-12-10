---
type: entity
status: complete
project_id: repo-shangtongzhang-reinforcement-learning-an-introduction
updated: '2026-12-10'
tags:
- repo
- github
summary: ShangtongZhang/reinforcement-learning-an-introduction 的独立仓库级详情；Sutton & Barto 强化学习教材第 2 版第 1–13 章图表的独立 Python 复现集合。
code: https://github.com/ShangtongZhang/reinforcement-learning-an-introduction
repository_owner: ShangtongZhang
original:
- ../../sources/repos/repo-shangtongzhang-reinforcement-learning-an-introduction.md
sources:
- ../../sources/repos/repo-shangtongzhang-reinforcement-learning-an-introduction.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# reinforcement-learning-an-introduction 仓库详情 | ShangtongZhang/reinforcement-learning-an-introduction

## 一句话定义

`ShangtongZhang/reinforcement-learning-an-introduction` 是 Sutton & Barto 教材《Reinforcement Learning: An Introduction (2nd Edition)》第 1 至第 13 章例题与曲线图表的自包含 Python 复现代码集。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 强化学习，全仓围绕 Sutton & Barto 教材各章节算法展开 |
| TD | Temporal Difference | 时序差分学习，涵盖第 6/7/9/12 章的单步、n 步与 TD(λ) 复现 |
| UCB | Upper Confidence Bound | 上置信界动作选择策略，对应第 2 章多臂赌博机图 2.4 复现 |
| ETD | Emphatic Temporal Difference | 强调时序差分算法，对应第 11 章 Baird 反例图 11.7 |

## 为什么重要

学习经典强化学习理论时，许多收敛特性、探索-利用权衡以及离策略发散现象（如 Sarsa 与 Q-learning 在悬崖行走中的路径差异、Baird 反例的发散与收敛、资格迹 $\lambda$ 效应）仅靠公式推导较难建立直觉。该仓库由 Shangtong Zhang 维护，以极其精简且零框架耦合的 NumPy 脚本逐图复现了教材绝大部分实验图表，是对照教材验证算法实现细节的常用教学参考仓。

## 核心机制与资料入口

- **按章节独立组织的自包含脚本（`chapter01/` – `chapter13/`）**：`README.md` 强调所有脚本均为 self-contained，彼此不共享外部包结构，覆盖内容与教材章节一一对应：
  - 第 1–4 章：井字棋（`tic_tac_toe.py`）、10 臂赌博机（$\epsilon$-greedy / 乐观初值 / UCB / 梯度赌博机）、网格世界与动态规划（策略迭代、Jack 租车、赌徒问题）；
  - 第 5–8 章：蒙特卡洛（21 点与重要度采样方差）、时序差分（随机游走、有风网格、`cliff_walking.py` 中的 Sarsa/Expected Sarsa/Q-learning/Double Q-learning）、n-step TD 与 Dyna-Q 规划；
  - 第 9–13 章：线性与瓦片编码函数逼近、山地车与排队控制、Baird 反例（TDC / ETD）、$\lambda$-return / TD($\lambda$) / Sarsa($\lambda$) 资格迹，以及短走廊 REINFORCE 策略梯度。
- **典型脚本内部结构（以 `chapter06/cliff_walking.py` 为例）**：每个脚本在顶部定义环境常量与转移函数 `step(state, action)`，实现核心算法循环（如 `sarsa`、`q_learning`），在 `figure_6_4()` / `figure_6_6()` 中运行多轮独立实验取均值，并通过 `matplotlib.use('Agg')` 离屏绘制 PNG 图表存回 `../images/`。

### 组织与运行方式

```mermaid
flowchart LR
  BOOK["Sutton & Barto 教材章节<br/>(Chapter 01 - 13)"] --> SCRIPT["独立自包含脚本<br/>(如 chapter06/cliff_walking.py)"]
  SCRIPT --> ENV["内置小型状态转移 step() <br/>与策略 choose_action()"]
  ENV --> LOOP["多轮 runs / episodes 仿真统计"]
  LOOP --> IMG["matplotlib (Agg) 生成图表<br/>保存至 images/*.png"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "学习者 CLI"
  participant Script as "chapter06/cliff_walking.py"
  participant Env as "step() & choose_action()"
  participant Algo as "sarsa() / q_learning()"
  participant Plot as "matplotlib.pyplot (Agg)"
  User->>Script: "在 chapter06/ 下运行 python cliff_walking.py"
  Script->>Script: "调用 figure_6_4() 与 figure_6_6()"
  loop "r = 0 .. runs-1 (独立重复实验)"
    loop "i = 0 .. episodes-1"
      Script->>Algo: "执行 sarsa(q_sarsa) 与 q_learning(q_q_learning)"
      loop "state != GOAL"
        Algo->>Env: "epsilon-greedy choose_action() 并调用 step()"
        Env-->>Algo: "返回 next_state, reward"
        Algo->>Algo: "更新 Q 表并累计回报"
      end
    end
  end
  Script->>Plot: "绘制学习曲线并 savefig('../images/figure_6_4.png')"
```

*图依据：基于 `README.md`、`requirements.txt` 与 `chapter06/cliff_walking.py` 源码整理。*

## 工程实践

- **运行目录约定**：因脚本内部使用相对路径（如 `plt.savefig('../images/figure_6_4.png')`），建议进入对应 `chapterXX/` 子目录后执行 `python <script>.py`，确保相对路径指向仓库根目录下的 `images/`。
- **轻量依赖与采样妥协**：`requirements.txt` 仅需 `numpy`、`matplotlib`、`seaborn`、`tqdm` 与 `scipy`（README 记录测试环境为 Python 3.6）；部分脚本注释（如 `cliff_walking.py` 的 `figure_6_6`）说明为节省个人电脑算力将运行轮次缩减为 `10 runs × 1000 episodes`（而非书中的 50,000 runs），复现高精度平滑曲线时可按需调大参数。

## 局限

- 本页是对提交 `96bc2036` 的静态核对，未实际运行各章节 Python 脚本重新生成 `images/` 图表。
- 作者在 `README.md` 中明确声明本仓库仅复现教材正文算例与插图，不包含教材各章课后习题（exercises）解答；此外代码面向经典表格与低维连续状态教学，不直接对接深度学习或机器人物理仿真器。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction)
- [核对的 README](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction/blob/96bc203617a70eba6b7784a8f876aaf218b2c914/README.md)
- [依赖列表 requirements.txt](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction/blob/96bc203617a70eba6b7784a8f876aaf218b2c914/requirements.txt)
- [悬崖行走示例 chapter06/cliff_walking.py](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction/blob/96bc203617a70eba6b7784a8f876aaf218b2c914/chapter06/cliff_walking.py)
- [档案与版本信息](../../sources/repos/repo-shangtongzhang-reinforcement-learning-an-introduction.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
