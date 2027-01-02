---
type: entity
project_id: beating-neural-nets-with-code
title: "Beating Neural Nets with Code"
project: https://trinkle23897.github.io/beating-neural-nets/
code: https://github.com/Trinkle23897/beating-neural-nets
repository_owner: Trinkle23897
tags: [heuristic-learning, code-as-policy, coding-agent, mujoco, dexterous-manipulation, policy-optimization]
status: complete
updated: 2027-01-02
summary: "Jiayi Weng 的个人实验博客：用编码智能体在开发期生成、迭代非神经网络程序，冻结后在运行时执行；报告 ImageNet 66.0%、MuJoCo 11项7胜1平3负，12月28日补充 Dex5-S 接落笔并自由转笔仿真 913/1024。"
original:
  - ../../sources/blogs/beating-neural-nets-with-code.md
  - ../../sources/blogs/learning-beyond-gradients.md
sources:
  - ../../sources/blogs/beating-neural-nets-with-code.md
  - ../../sources/repos/beating-neural-nets.md
  - ../../sources/blogs/learning-beyond-gradients.md
  - ../../sources/notes/heuristic-learning-drone-racing-pending.md
related:
  - ./paper-heuristic-learning-leaves-behind.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/reinforcement-learning.md
  - ./paper-agencode.md
  - ./unitree-dex5s-pen-spin.md
---

# Beating Neural Nets with Code｜用代码构建非神经策略

[作者博客（中英文）](https://trinkle23897.github.io/beating-neural-nets/) ｜ [公开源码与记录](https://github.com/Trinkle23897/beating-neural-nets) ｜ [复现附录](https://trinkle23897.github.io/beating-neural-nets/#en-appendix)

Jiayi Weng，2026-12-24 发表个人实验博客，2026-12-28 补充 Unitree Dex5-S 自由转笔实验。不是同行评审论文，不代表雇主官方项目，也没有证明通用人工智能可以完全脱离神经网络。

## 一句话定义

让编码智能体基于任务约束、仿真/数据反馈反复修改**策略程序和统计参数**，冻结后让程序独立执行，不必在每次控制时调用大模型。作者称之为 Heuristic Learning（HL）。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HL | Heuristic Learning | 开发期搜索并改进可执行启发式程序 |
| NN | Neural Network | 神经网络 |
| MCTS | Monte Carlo Tree Search | 蒙特卡洛树搜索 |
| KRR | Kernel Ridge Regression | 核岭回归 |
| RSI | Recursive Self-Improvement | 递归自我改进研究设想 |

## 为什么重要

对于机器人控制，编码智能体可在离线阶段发现并调整 CPG、有限状态机、PD、解析 IK 或接触反馈等策略结构；部署时只执行代码。这与 [AGenCode](./paper-agencode.md) 的开发/执行分离相关，但不同实验的任务、允许的优化手段、硬件与泛化证据都要独立核验。**零运行时 token 不是零开发成本；不用神经网做控制，也不等于开发阶段不使用神经网或梯度。**

### 前置思想：Learning Beyond Gradients（2026 年 5 月）

作者早期博客区分 Heuristic Learning（更新过程）与 Heuristic System（带明确反馈、记录、测试和记忆的可执行程序系统）。在固定评测下保留旧能力、记录失败并简化结构，是程序迭代能否长期维持的关键；不应仅以代码大小或单次仿真成绩衡量。此博客的公开材料覆盖 Atari、MuJoCo 等实验，并非新近转述的无人机竞速演示。后者已作为[待核线索](../../sources/notes/heuristic-learning-drone-racing-pending.md)独立记录，不纳入本页已验证成果；测试时生成 S0 仍为研究设想。

## 核心机制

```mermaid
flowchart LR
  A["任务约束与训练环境"] --> B["编码智能体生成策略"]
  B --> C["仿真或数据评测"]
  C --> D["反馈与调整程序参数"]
  D --> B
  C -->|"冻结通过的版本"| E["独立留出评测"]
  E --> F["运行固定策略"]
```

- **MuJoCo v5：** 11 个任务各用专用规则，公共观测和 step 进入策略，可维护历史；固定后不再访问大模型。EnvPool 1.4.0 的源代码使用关节反馈、步态相位、几何与力矩控制，官方开发说明明确包括参考步态、轨迹拟合、进化搜索及策略梯度调参，不能把全部控制实验称为无梯度训练。Humanoid-v5 是 17 个关节的标准仿真模型，不是 G1；其策略以 15 ms 行动步长读取根姿态/速度、关节位置/速度，按步态分配支撑力矩并输出归一化电机命令。
- **ImageNet：** 6.3 Astra 方案在九个图像尺度上计算局部颜色/边缘描述，992 个分量、每个 241 维的 Fisher 统计向量（239,072 维），经有正则的线性方程求解分类权重；1/2 bit 主方向及 4 bit 二次重排方向量化，结合 512 其他类别分数校正原始前 25 名。代码使用 CUDA PyTorch 张量数学但无神经网络层、无梯度下降；训练仍需图片和标签。
- **Go：** 编码智能体从自我对弈记录和外部对手三个胜率反复选择/修改程序，MCTS + 局部模式、树和区域评估，不直接获得外部对弈落子轨迹作为开发反馈。最后选定 C++ 程序独立下棋；36,000 局自我对弈和 300 轮候选改进并非零计算成本。

## 工程实践：Dex5-S 365 字节自由转笔

这是作者 **2026-12-28 独立仿真实验**，和 [Unitree 官方参考跟踪策略](./unitree-dex5s-pen-spin.md) 的定义不同：

| 环节 | 具体接口 |
|---|---|
| 机器人 | 固定腕、22 关节零位；释放一根 230×16 mm、35 g 的圆柱笔 |
| 输入 | 释放时仅一次 6 维带噪观测：掌坐标系笔心位置经 0.25 tanh(4p) 编码；笔轴单位方向。每轴位置偏差±8 mm及噪声±2 mm，方向有两次随机微旋转 |
| 输出 | 22 维绝对关节目标角（rad）、每 20 ms 一次，偶数编号位置伺服器；物理 dt=5 ms（200 Hz），控制 50 Hz，decimation=4 |
| 策略 | 365 字节 Python 只含 176 个量化角的编码、初始相位选择；8 个姿态，每个持续 120 ms，48 tick（0.96 s）循环。释放后不再观察笔，开环高层目标配合底层位置伺服 |
| 成功判定 | 60 s 内手笔接触、全程不触地且累计至少 10 个有效净圈；按5 ms轴向叉积的 z 分量累加，正反抵消，非低频画面计数；数值异常计失败 |

公开 CPU 回放路径：`unitree/eval.py` 的 `drop` 产生一次 eye → `run_path(...)["play"]` 生成 intro/loop → 对 3000 控制 tick、每次 4 物理 substep 施加目标 → 检查手笔接触、笔底高度与有效净圈。

```mermaid
sequenceDiagram
    participant E as eval.py
    participant P as play(eye)
    participant M as MuJoCo
    E->>M: 随机释放并读取一次带噪观测
    E->>P: 6 维 eye
    P-->>E: 48 tick 的 22 维目标循环
    loop 3000 次控制 tick
      E->>M: 应用偶数编号位置目标
      M-->>E: 4 物理步状态及接触
    end
    E->>E: 按全过程轨迹判定接触 触地和有效净圈
```

### 作者实验与实际核验分开

| 试验 | 作者报告 | 条件 |
|---|---|---|
| 16 mm 原笔 | 913/1,024 (89.2%) | GPU MuJoCo Warp 随机落笔；官方神经跟踪器加 reference selector 为 71/1,024 (6.9%)，原本任务以笔在手中跟踪参考动作，非同训练目标 |
| 17.6 mm 笔，原代码 | 869/1,024 (84.9%) | 相同落笔、只增加直径 |
| 17.6 mm 笔，调整代码 | 923/1,024 (90.1%) | 从原笔 8 秒模拟运动计算新角，作者计 1.3 s；不是包括初始策略生成与全部训练的时间 |

本次核验：固定仓库 `e474aa9`，实际取得 4,351,182 byte 的 scene.npz 并与 LFS SHA-256 核对；MuJoCo 3.15.0 CPU / NumPy 2.3.5（非作者指定的 2.2.6），取官方 CPU 种子前 32 个 845230–845261 三组配对，原笔 29/32（90.6%），增粗未调整 30/32（93.75%）、调整 30/32（93.75%），两种粗笔逐 seed 通过/失败完全一致（30 同通过、2 同失败）。仅前 32 个留出种子的小样本独立回放，未跑完默认 128 或原作者 GPU 1024，**不能确认调整后提高成功率，更不能外推真机**。两份代码均 365 byte；各 32 个合成观测结构断言、19 个所选 Python AST 通过。

## 评测与结果

| 实验 | 结果 | 比较边界 |
|---|---|---|
| Atari 57 共同任务 | 对早期 LBG 53 胜2平2负；对 Agent57 19胜1平37负 | 104 灰度与8 Raw 策略各31 starts（3,472）；对手开局、预处理不同；部分开局参与调参，sticky actions 关闭；Montezuma 0.25 sticky 独立协议得分 15,973，不能混作 389,348 |
| MuJoCo 11 | 对 Minari SAC/TQC 7胜1平3负；Ant 6572.79 vs 5828.89，Humanoid 9716.81 vs 10370.10，HalfCheetah 14720.18 vs 17633.86 | 每任务 256 相同种子（2,816 HL episodes），均值而非显著性结论；Pusher 和 Reacher 的优势未超过两个配对标准误，HumanoidStandup 有选模种子重用 |
| ImageNet-1K | 6.3 32,997/50,000=65.994% top-1、83.896% top-5；AlexNet 56.5%，ResNet-18 69.8% | 完整训练集重拟合；开发集选模之后官方验证，H200 warmup 单图 p95 20.77 ms，62.18 MiB 部署参数；不是此硬件上的独立推理 |
| ImageNetV2 | 6.3 52.12% top-1；6.2 44.20% | 单独 10,000 图，非论文主图验证 |
| 4 项视觉任务 | Fashion-MNIST 93.61 vs CNN 94.77%；Omniglot 90.00 vs93.25%；CamVid mIoU45.1 vs55.2；NYU V2 RMSE .83 vs .71m | 四项均不优于同数据 CNN；均重新训练 |
| Go | 6.3 选定策略 Pachi/GNU/KataGo 384/512、279/512、64/512；6.3 直接对 Pachi 6/32 | 约 34.9 MiB 学得参数，独立配对种子；对手是限定强度，不是击败顶级围棋模型 |
| CIFAR-100 | 1,624,148 byte 7,207/10,000=72.07%；保存训练图像版 79,925,292 byte，7,966/10,000=79.66% | 包含专用运行时文件大小，不含通用运行环境，后者峰值 RAM 41.2 GiB；不与所有强神经模型等同 |

上述作者数据中，实际运行原仓 `verify.environment()`、`verify.vision()`、`verify.go()`、`verify.go_elo()` 重算已归档记录；CIFAR no-imports 作者 recount + SHA-256 检查全部 32 行预测和文件长度记录，确认主要数值。没有重新训练 ImageNet/Go、跑 H200、重新进行全部围棋比赛或 11 个 MuJoCo 环境 rollout。公开记录核对与独立仿真复跑是不同证据。

## 局限与风险

- 文章关于 Heuristic AGI、持续学习、自动生成控制器及 RSI 的讨论是作者预测，不是验证结果。代码空间可表达某类函数不保证搜索能够高效找到，也不证明安全性或泛化。
- Unitree 的任务定义被改为接随机落笔与自由转动，不能用 89.2% vs 6.9% 宣称击败原始参考跟踪设置。仿真抓落笔成功不证明真实传感器、电机和接触下鲁棒。
- 代码公开但固定主仓未定位根 LICENSE，不能默认可商用；EnvPool 代码 Apache-2.0，Unitree 资产自带 BSD-3-Clause，其他数据、ROM、对手引擎分别授权。
- 核验固定程序、训练成本和最终独立评测三种层次，尤其在修改规则后检查遇到异常输入与训练分布偏移的行为。此处无真机测试。

## 关联页面

- [What Heuristic Learning Leaves Behind](./paper-heuristic-learning-leaves-behind.md) — 进一步用受控对照研究分组、观测、更新法则与探测预算，非本博客的新版本。

- [RUHL：机器人操作启发式学习](./ruhl.md) — 将 Heuristic Learning 思路延伸至 RoboDojo 双臂操作（纯 Python 策略，MIT 已开源）
- [CBWBT](./cbwbt-heuristic-whole-body-tracking.md)：另一团队将 HL 用于人形全身跟踪，模型控制器冻结后独立计算，14 身体仿真证据与本项目的转笔/标准 Gym 试验不同。

- [AGenCode](./paper-agencode.md)
- [Unitree Dex5-S Pen Spin](./unitree-dex5s-pen-spin.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [强化学习](../methods/reinforcement-learning.md)

## 推荐继续阅读

- [智能体机器人纵深 Stage 2](../../roadmap/depth-agentic-robotics.md)：区分在线代码生成与冻结控制器。
- [EnvPool 固定版本 MuJoCo 规则式策略](https://github.com/sail-sg/envpool/blob/3baecd0ce50c0e9b1664b4a9e291ed0c8e68dd74/envpool/mujoco/gym/heuristic.py)。

## 参考来源

- [前置原始博客及仓库核对](../../sources/blogs/learning-beyond-gradients.md)
- [无人机竞速演示待核线索（非已核实成果）](../../sources/notes/heuristic-learning-drone-racing-pending.md)

- [原始博客及附录归档](../../sources/blogs/beating-neural-nets-with-code.md)
- [公开源码与独立核验归档](../../sources/repos/beating-neural-nets.md)
