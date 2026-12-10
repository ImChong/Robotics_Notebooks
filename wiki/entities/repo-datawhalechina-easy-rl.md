---
type: entity
status: complete
project_id: repo-datawhalechina-easy-rl
updated: '2026-12-10'
tags:
- repo
- github
summary: datawhalechina/easy-rl 的独立仓库级详情；强化学习中文开源教材《蘑菇书》与配套阅读站源码，记录章节结构、许可证与验证边界。
code: https://github.com/datawhalechina/easy-rl
repository_owner: datawhalechina
original:
- ../../sources/repos/repo-datawhalechina-easy-rl.md
sources:
- ../../sources/repos/repo-datawhalechina-easy-rl.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# easy-rl 仓库详情 | datawhalechina/easy-rl

## 一句话定义

`datawhalechina/easy-rl` 是 Datawhale 开源的中文强化学习入门与进阶教程《Easy RL：强化学习教程》（蘑菇书）仓库，以 `docs/` 静态文档站形式整理了从基础概念、值函数与策略梯度到模仿学习及论文导读的完整学习体系。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 本教程系统讲解的强化学习理论与算法体系 |
| MDP | Markov Decision Process | 第二章用于建模状态、动作与奖励转移的数学框架 |
| PPO | Proximal Policy Optimization | 第五章重点讲解的近端策略优化算法 |
| DQN | Deep Q-Network | 第六至第八章覆盖的值函数深度强化学习方法 |
| DDPG | Deep Deterministic Policy Gradient | 第十二章针对连续动作空间的确定性策略梯度算法 |

## 为什么重要

对中文机器人与人工智能初学者而言，直接阅读英文课程与原始论文存在术语与推导断层。`easy-rl` 将李宏毅《深度强化学习》、周博磊《强化学习纲要》等经典课程体系与算法实战案例统一整理为连贯讲义，并按章节配齐自测习题关键词与勘误修订表，在开源社区和高校入门学习中具备高复用参考价值。

## 核心机制与资料入口

仓库结构围绕 `docs/` 在线站点（Docsify 风格侧边栏 `_sidebar.md`）组织，无独立打包的可执行算法库：

1. **基础与核心算法主线（第 1–12 章）**：`docs/chapter1/` 至 `docs/chapter12/` 依次涵盖强化学习基础（附 `RL_example.py` 演示 Gym `MountainCar-v0` 回合交互）、马尔可夫决策过程、表格型方法（附 Q-learning 悬崖寻路项目）、策略梯度、PPO、DQN（基础、进阶与连续动作，附 `CartPole-v0` 项目）、Actor-Critic、稀疏奖励、模仿学习以及 DDPG（附 `Pendulum-v0` 项目）。每章配套 `*_questions&keywords.md` 巩固概念。
2. **扩展前沿专题（第 13–16 章）**：`docs/chapter13/` 至 `docs/chapter16/` 收录 AlphaStar 论文解读（含 PDF 原文副本）、ICLR 2025 MineCraft 相关解读、视觉强化学习论文清单（Awesome Visual RL）以及世界模型专题文章。
3. **发布形态与修订机制**：`docs/README.md` 提供在线阅读入口、Releases PDF 下载、出版纸质版勘误页 `docs/errata.md` 链接以及章节/习题/代码导航表。

### 学习路线流程

```mermaid
flowchart LR
    A["第1-3章：RL 基础、MDP 与表格型方法 (Q-learning)"] --> B["第4-5章：策略梯度与 PPO"]
    B --> C["第6-8章：DQN 基础、进阶技巧与连续动作"]
    C --> D["第9-12章：Actor-Critic、稀疏奖励、模仿学习与 DDPG"]
    D --> E["第13-16章：AlphaStar、视觉 RL 清单与世界模型导读"]
```

## 源码运行时序图

**不适用**：本仓库主体为强化学习中文教材（蘑菇书）的 Markdown 文档与在线阅读站源码，仅在 `docs/chapter1/RL_example.py` 等教学章节附带少量独立 Gym 示例脚本，并非可部署的系统级或框架级代码工程。

## 工程实践

- **分清文档站与算法代码边界**：本仓库主要承载教程文本与习题解答，实际算法实战代码需按 `docs/README.md` 内容导航跳转对应配套项目链接并独立核对 Gym/PyTorch 版本兼容性。
- **注意非商业授权协议**：根目录 `LICENSE` 明确采用 **CC BY-NC-SA 4.0**（知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议），复用讲义或插图需遵守署名与非商业限制。
- **结合勘误表阅读**：出版与在线版同步维护 `docs/errata.md`，核对数学推导与公式符号时建议优先对照最新在线版或勘误页。

## 局限

本文档仅在固定提交 `e40ddcf` 对教材目录、侧边栏索引、许可文件及入门示例脚本进行静态核对，未逐章审校全部数学推导与外部配套代码仓的运行状态；鉴于本仓库为教材内容，不可将其直接视为工业级强化学习框架或机器人控制实测依据。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/datawhalechina/easy-rl)
- [核对的 docs/README.md](https://github.com/datawhalechina/easy-rl/blob/e40ddcf777d46a37b67f7cd0dec26c9b5f3d4494/docs/README.md)
- [章节侧边栏 docs/_sidebar.md](https://github.com/datawhalechina/easy-rl/blob/e40ddcf777d46a37b67f7cd0dec26c9b5f3d4494/docs/_sidebar.md)
- [第1章入门示例 RL_example.py](https://github.com/datawhalechina/easy-rl/blob/e40ddcf777d46a37b67f7cd0dec26c9b5f3d4494/docs/chapter1/RL_example.py)
- [档案与版本信息](../../sources/repos/repo-datawhalechina-easy-rl.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
