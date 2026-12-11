---
type: entity
project_id: solve-sparse-ordered-keyposes
arxiv: "2611.34750"
project: https://serenos.github.io/solve-website/
tags: [paper, manipulation, agentic, robotics, tsinghua, nvidia]
status: complete
updated: 2026-12-04
summary: "多模态 LLM 每轮提交一小段有序的绝对末端位姿；稀疏度量深度、运动规划和执行反馈支撑机器人闭环，避免逐步请求模型。"
original:
  - ../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md
sources:
  - ../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md
  - ../../sources/sites/solve-sparse-keyposes.md
  - ../../sources/sites/robodojo-agent-solve-evidence-2026-12-04.md
  - ../../sources/papers/zhang_gpt6_astra_unexpected_robot_policy_2609_24170.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
  - ./paper-x-harness.md
  - ./robodojo.md
  - ./paper-gpt-6-astra-embodied-policy.md
---

# SOLVE：稀疏有序关键位姿机器人智能体 / SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulators

## 一句话定义

让大模型描述末端需要依次到达的少量绝对位姿，交给规划器补足运动；执行完成或失败后再观察并决定下一段，而不是每个伺服步都调用模型。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| LLM | Large Language Model | 多模态智能体决定观测、补测和下一段关键位姿 |
| 6-DoF | Six Degrees of Freedom | 末端三维位置与方向，另指定夹爪开度 |
| IK | Inverse Kinematics | 将笛卡尔运动目标映射到可执行的关节目标 |
| NCC | Normalized Cross-Correlation | 校准多视图中沿极线寻找匹配，用于稀疏度量查询 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 清华大学（Tsinghua University）电子工程系、英伟达（NVIDIA） |
| 资料 | [arXiv:2611.34750v1](https://arxiv.org/abs/2611.34750v1)，2026-11-25；[作者项目页](https://serenos.github.io/solve-website/) |
| 平台 | RoboDojo-Sim 双 ARX-X5、RoboLab-120 Franka、真机 UR12e 配腕部双目和固定第三视角 |

## 为什么重要

在自由空间，模型通常不需要逐帧告诉机械臂怎样走；而在遮挡、抓取或接触位置不准时，一个固定的开环程序也很难纠错。论文用稀疏有序的动作接口折中：保持执行层连续控制，减少语言模型等待，并在一段动作之后重新观测。对 [DROID](https://droid-dataset.github.io/) 中 57,534 条有效成功遥操作的压缩分析说明抓取或释放区段往往可以近似成少量关键节点，而不是用这些轨迹训练策略。附录 C.1 提醒：缺少物体状态，压缩只衡量几何近似，不能用来断言压缩后重放也能成功。

## 核心原理

1. **查询少量空间点。** 由模型选择与下一段操作有关的像素，通过多视图极线匹配和三角化估计世界坐标，匹配失败用单目深度后备；真机可读腕部双目。结果附测量来源，模型可重测而不必接受每个结果。
2. **输出绝对、有序的关键位姿。** 单次移动调用通常最多 5 个位姿，真机绘画放宽到 30 个。未指定的位置、方向或开度维度保持不变，按段规划并在到达后才改变夹爪；无法规划或出现滑移时把失败点和新观测带回模型。
3. **经验保存为文本，不改模型。** 对模拟难题，从与评测不同的布局收集试跑反思，合并为有限条规则，测试前冻结。真机不使用任务经验笔记或指南；某些模仿任务仍会在上下文中展示一次人类动作。

```mermaid
flowchart TD
  O["任务、相机图像、机械臂状态与上轮结果"] --> A["多模态 LLM 选择一个工具"]
  A -->|空间不确定| Q["查询相关像素的世界坐标与测量来源"]
  Q --> A
  A -->|执行| K["提交少量绝对末端关键位姿"]
  K --> P["分段规划与执行，到位后操作夹爪"]
  P --> F["采集新观测和执行或失败反馈"]
  F --> O
```

## 工程实践与评测

| 环境 | 作者报告 | 读数边界 |
|---|---:|---|
| RoboDojo-Sim 论文表 1 | 74.5% SR | 当时组织方运行的 seed 3，42 个任务 × 50 回合；五维含 Open，Open 无指南 |
| RoboDojo Agent 现行榜单 | SOLVE*，不含 Open 的 Score 79.50、SR 74.96% | 官方公告口径；星号为规则差异披露，不作为现行合规排名 |
| RoboLab-120 | 79.8% → 84.5% | 120 个任务各 5 回合；仅加入不同布局写成的经验笔记，不是模型训练 |
| UR12e 真机 | 75/85，约 88%；平均 6.6 分钟/回合 | 自设 16 个任务，无预采训练示范；不等于高速操作或工业节拍 |
| API 成本 | SOLVE Astra 约 $1.7 / 回合；逐步 Astra $21.1 / 回合 | 前者跨 RoboDojo 与 RoboLab 取均值，后者来自 50 个 RoboDojo 回合；按 token 与缓存价计，非完整部署成本 |

评估动作接口时，可把「每次请求几个关键位姿」与任务成功、错误恢复次数、模型等待、执行时间分开记录。论文表 5 的消融从 22.9%（逐步）到 49.5%（加入关键位姿）、62.2%（加入点查询）及 68.3%（加入笔记），它与官方榜的任务平均与种子不同，不宜相减。

### 如何对读榜单与对照

- [RoboDojo 现行规范](https://robodojo-benchmark.com/leaderboard/protocol?lang=en)允许在当前回合内用新观测修改动作计划，但禁止将 RoboDojo 布局的试跑反馈用于迭代提交系统，也不允许测试前准备额外任务专用提示或跨回合记忆。论文在不同于评测的布局写经验后冻结，是历史实验设计，不能据此推定符合新规。
- [RoboProbe 的 GPT-6 Astra 逐步控制](https://arxiv.org/abs/2609.24170v2)覆盖相同的 42 个仿真任务、每项 50 回合，报告 22.48% SR（SOLVE 表 1 四舍五入为 22.5%）；比较固定了模型家族，但方法同时改变动作接口、点查询与经验，不能把整个差距归给单一组件。表 5 单独展示逐项增益，且不计随机 Generalization。
- 作者另在附录 E.3 报告 RoboTwin 2.0 Easy 94.6%、Hard 95.0%（两个设置均为 50 任务 × 10 回合）。该批次在同任务回合间积累笔记，且示范使用方式、每任务回合数不同于公开榜，不当作同协议榜首成绩。

### 源码运行时序图

**不适用**：已核对 arXiv:2611.34750 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 与其他工作对比

- [X-Harness](./paper-x-harness.md) 比较代码、运动原语及冻结 VLA/WAM 的职责分配，可把常规测试压到零 VLM 调用。SOLVE 保留决策模型在每段之后的闭环，依赖度量观测与运动规划，不需训练好的 VLA 执行每段；长程效率用不同口径评测。
- [Show-Harness](./paper-show-harness.md) 同样通过工具给视觉语言模型提供机器人执行接口；SOLVE 的重点是一次移动调用容纳**多关键位姿**，并在几何查询与执行器之间显式回传结果。不能把同类接口视作等同的评测协议。

## 局限与风险

- 段间反馈不能替代段内连续力控；插入等接触操作仍受深度误差、运动学与推理等待影响。论文未验证接触敏感任务中的无限制通用执行。
- 测试结果依赖相机和机器人的匹配配置、模型及提示；模拟中使用经验并不等同于完全无准备。
- **源码运行时序图：不适用。** 截至 2026-12-04，作者项目页代码按钮仍是占位；本文流程图根据论文，未复验公开运行实现。

## 结论

稀疏关键位姿适合作为高层规划与连续执行之间的接口，尤其是大段自由空间运动与局部精细操作交替的任务。

- 先把时序相邻的多个末端目标打包，再按环境反馈推进。
- 对关键接触点记录深度来源，不能把单目回退当精确标签。
- 段间视觉、段内伺服及接触保护应分别验证；不能用成功率代替节拍或安全评估。

## 关联页面

- [智能体机器人操作策略](../methods/agentic-manipulation-policies.md) · [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [机器人操作任务](../tasks/manipulation.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文全文归档](../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md)
- [作者项目页与演示归档](../../sources/sites/solve-sparse-keyposes.md)
- [官方榜单、SOLVE 星号与评测规范归档](../../sources/sites/robodojo-agent-solve-evidence-2026-12-04.md)
- [RoboProbe 论文 v2](https://arxiv.org/abs/2609.24170v2) · [DROID 数据集主页](https://droid-dataset.github.io/)

## 推荐继续阅读

- [论文 §3–4 与附录 B：位姿接口、工具及评测协议](https://arxiv.org/html/2611.34750v1)
- [作者演示与不同任务实际耗时](https://serenos.github.io/solve-website/#demos)
