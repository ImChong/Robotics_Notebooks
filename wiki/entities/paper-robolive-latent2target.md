---
type: entity
project_id: robolive-latent2target
tags: [paper, robotics, robot-learning, uiuc]
status: complete
updated: 2026-12-29
arxiv: "2612.15093"
project: https://robolive-latent2target.github.io/
code: https://github.com/robolive-latent2target/RoboLive
original:
  - ../../sources/papers/robolive-latent2target.md
sources:
  - ../../sources/papers/robolive-latent2target.md
  - ../../sources/sites/robolive-latent2target.md
  - ../../sources/repos/robolive-latent2target.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
summary: "冻结 VLM 事件编排动作块，从 prefill 注意力读取连续三维目标，异步伺服；已公开探针、训练、仿真和真机接入代码。"
---

# 从 VLM 潜特征定位的实时操作 / RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding

## 一句话定义

冻结 VLM 负责决定做什么，Latent2Target 从其注意力读出目标在哪里，程序化控制器持续执行，而非每次移动都等待语言生成。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言模型 |
| RGB-D | Red Green Blue and Depth | 彩色及对齐深度观测 |
| TCP | Tool Center Point | 工具控制点 |
| SR | Success Rate | 任务成功率 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 伊利诺伊大学厄巴纳-香槟分校（UIUC） |
| 作者 | Bingxuan Li、Yizhuo Wu、Siqi Song、Rui Yang、Tong Zhang、Huan Zhang |
| 原文版本 | arXiv v1，2026-12-09，13 页，§§1–5、图 1–7、表 1–6；2026-12-29 复核 |
| 官方源码 | [RoboLive](https://github.com/robolive-latent2target/RoboLive)，MIT；12 月 15 日提交 `117c72c`，不同于静态项目站 |

对 RUA 而言，关键是把目标定位与任务推理分出两个计算路径，并让控制器在推理期间继续工作。不需要动作示范训练执行策略，但探针需要仿真空间标签，动作块是人为定义的控制逻辑。

## 核心原理

1. **事件编排**：输入任务、场景/腕部图像、夹爪状态和近期反馈，冻结 VLM 在计划将耗尽或检查失败时给出短 JSON 计划；论文设置最多 5 个动作块、80 token，末块结束前提前请求。
2. **Latent2Target**：动作条件查询使抓取指向物体、放置指向容器。末 8 个 prompt 位置 × 12 个全注意力层 × 24 heads = 每视图 2304 个 16×16 注意力图。0.22M 参数卷积探针混合至 64 通道，视角 embedding 与两层残差 3×3 卷积预测 256 个 cell logits 和二维偏移，取最大 logit 的 cell 中心加偏移。训练损失为交叉熵（label smoothing 0.05）与 Smooth L1（偏移权重 2）；仿真真值投影成像素标签，论文 AdamW、5e-4、batch 64、12 epochs。
3. **几何与异步执行**：定位约 4–5 Hz。一般腕视图注意力质量至少 35% 时优先腕视图，关系查询使用场景视图；结合深度、内参和相机到基座变换反投影三维目标。共享状态包含当前动作、已接受目标、执行结果；50 ms 一次的伺服读取最新目标，定位间隔内用 patch tracker 跟踪。深度、夹爪开口和运动检查决定是否推进或重规划。

```mermaid
flowchart LR
  OBS["场景和腕部 RGB-D 与本体状态"] --> PLAN["事件驱动 VLM 编排"]
  OBS --> PREF["冻结 VLM prefill 注意力"]
  PLAN --> QUERY["当前动作及目标描述"]
  QUERY --> PREF
  PREF --> PROBE["0.22M 探针像素定位"]
  LABEL["仿真真值投影标签"] -.训练监督.-> PROBE
  PROBE --> DEPTH["深度与相机标定反投影"]
  DEPTH --> TARGET["共享目标和跟踪状态 4–5 Hz"]
  OBS --> TARGET
  TARGET --> CTRL["程序运动块与 20 Hz 伺服"]
  CTRL --> ARM["仿真或 xArm6"]
  ARM --> OBS
  ARM --> CHECK["夹爪与深度结果检查"]
  CHECK --> PLAN
```

## 评测与证据

以下均为论文作者报告，成功时间仅统计成功回合；不能把单模块提速当作整机提速。

| 试验条件 | RoboLive | 对照与读法 |
|---|---|---|
| LIBERO-PRO 15 suites、300 episodes，仿真不停等模型，20 Hz pacing | 20/50/100/500 s 内首次达到目标 69.0/80.2/82.3/84.1%；500 s 成功时间中位数 11.7 s、空闲均值 5.5 s | CaPtain 100/500 s 46.3/78.0%，68.7 s、47.3 s；MotorMind 181.1 s；不同模型/工具配置不等于只改一个组件 |
| 300 个留出定位样本（表 4） | 中位误差 21 mm，90% <4 cm、相似实例 90%，每次 0.19 s | 文本框 36 mm/3.3 s，约 17.4 倍定位速度；文本点 40 mm/0.48 s；SAM 3 有 198/300 无有效 mask，37 mm 仅在有效预测上 |
| 全 2880 留出读取 | 中位误差 18.7 mm、89.0% <4 cm | 样本口径不同于 300 帧表 4 |
| 20 种传送带/转台任务，3 种非零速度，共 120 episodes/轮，90 s | 32.3%（4 轮均值）；1 Hz 19.4%，去 tracker 15.3%，换 SAM 3 11.4%（各 3 轮） | 其他被测 agentic 基线与 DynamicVLA 均为 0%；1 倍速度 1.5–3.8 cm/s，不可外推到高速运动 |
| RoboLab 8 个组合指令任务 | 6/8 | 作者沿用 RoboLab 的 DROID 微调 VLA 报告分数，样本口径不完全等同 |
| xArm6 五任务各 5 次，含中途移动方块 | 24/25，成功任务平均墙钟时间 13.4–38.2 s | MotorMind 25/25，101.0–348.0 s；ASPIRE 13/25；相对最快成功基线逐任务 2.7–8.0 倍；CaP-X 于 1300 s 内未完成 |

## 结论

直接从注意力读取连续目标，可以显著减少定位等待与机器人空闲，但不替代姿态/力控、真实深度及执行层的工程设计。

- 0.19 s 定位时间约相当于 4 个 50 ms 控制周期；20 Hz 命令频率并非 20 Hz 新目标。
- 按任务执行耗时、首次达成、终止时成功分开验收；不要仅比较成功样本的速度。
- 动态场景使用独立时间戳、观测年龄、连续目标有效性和控制间隔统计；预测与跟踪失效时需要拒绝过期目标并安全停机。
- 论文的冻结 VLM 不等于零训练系统：仿真监督训练探针，技能由解析控制块执行。
- 部署仍需本体 profile、RGB-D 标定、桥接与现场安全验收；源码参考实现不等于直接可用的真机固件。

## 与其他工作的对比

- **文本坐标解码/RUA**：省去连续坐标的自回归文本输出；保留离散事件推理。
- **VLA / WAM 动作块**：RoboLive 不用学习动作轨迹的策略头，目标点由探针产生，再由程序化技能执行；不应与流匹配的单步去噪加速混为一谈。

## 源码运行时序图

固定版本为 [117c72c](https://github.com/robolive-latent2target/RoboLive/tree/117c72ccc378fb0332ec1e8ea5e1dc0e91375874)。评估入口 `eval/closed_loop.py`，真机任务入口 `eval/real_mission.py`，训练入口见归档；两个线程与主控制循环共享状态，以下并行分支不代表严格同步。

```mermaid
sequenceDiagram
  participant E as eval/closed_loop.py 或 real_mission.py
  participant R as Runner.run
  participant D as Runner._decide_loop
  participant P as planner/subgoal.py 与 Vlm
  participant L as LocateMixin 与 Locator
  participant S as SGLang locator 和 ProbeHead
  participant B as Sim 或 RealRobot
  E->>R: 构造 backend 与 Locator.configured
  par 事件编排
    R->>D: 启动线程
    D->>P: 请求短 JSON 计划
    P-->>D: 经 schema 验证的 Goal 列表
    D->>R: 运行运动块并更新目标描述
  and 连续定位
    R->>L: 启动定位线程
    L->>S: capture 图像与动作查询
    S-->>L: 共享内存注意力与探针像素
    L->>R: 通过几何反投影及检查更新目标
  and 主控制循环
    loop 约 50 ms 每周期
      R->>B: 获取状态与按需采图
      R->>R: 更新 reference 与 twist
      R->>B: send_twist 和夹爪命令
      B-->>R: 状态与反馈
    end
  end
  R-->>E: 日志与控制间隔
```

## 工程实践

- 官方仓库现有 `probes/probe_joint.pt` 和 `probe_pl2_drawer.pt`（各约 0.89 MB），以及训练和评测入口；`train/frames.py → capture.py → fit.py` 从仿真标注到探针拟合。模型服务为同一 Qwen3.8-Flash-Next-FP8 的独立 planner、locator，每个服务使用两张 GPU；不能把 0.22M 探针视为整套 VLM 的显存需求。
- 当前源码与论文接口有差异：`MAX_PLAN_STEPS=8`、`MAX_TOKENS=150`，JSON 包装为 `{"steps":[...]}`；locator 的 `capture` 使用 `max_new_tokens=1` 请求 SGLang，但目标位置来自 prefill attention，不消费生成坐标。两 rank 注意力文件以请求 ID 匹配并拼接。
- `eval/closed_loop.py` 每 10 个控制 tick 读取一次评分谓词（名义 0.5 s），终止时另评一次；`pro_score.py` 区分首次观测达成与终止成功。实际 20 Hz 是否稳定取决于 `control_timing_stats` 的间隔与超期统计。
- 本次静态核对 89 个主要 Python 文件；对实际源码进行 3 项反投影/深度拒绝、1 项控制时序、3 项计划解析及 300 个评估 case 清单断言，均通过。没有安装 GPU 服务、加载模型或连接硬件；不是论文独立复现。

## 局限与风险

- 官方发布探针、训练/仿真评测、真机 host client 与 mock bridge；实物 robot PC 的生产桥实现、原始注意力捕获数据及在机器人运行时采集探针样本的 recorder 不在公开包，LIBERO 约 617 MB 网格纹理须另备。
- 发布 README 披露，释放的探针用过 LIBERO-10 bank 种子 1、2 与运行时采集数据；公开重训脚本排除 1、2，但重新拟合不能精确重现已发布权重。该披露不同于论文「所有评估 seed 未见」的表述，不等于已经证明评估样本泄漏；复现实验应核查任务/场景/种子级重叠。
- 对齐深度误差、标定漂移、遮挡、快速目标及动作块覆盖范围都会限制闭环表现；25 次真机实验不构成普遍安全保证。
- MIT 是 RoboLive 代码许可，底座 Qwen 使用 Qwen Community License 1.0，SGLang 补丁 Apache-2.0，xArm6 URDF 按 UFACTORY 许可，资产及上游依赖需分别核对。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [Agentic 操作策略](../methods/agentic-manipulation-policies.md)
- [VLA 纵深](../../roadmap/depth-vla.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文原文归档](../../sources/papers/robolive-latent2target.md)
- [官方项目入口](../../sources/sites/robolive-latent2target.md)
- [官方代码归档](../../sources/repos/robolive-latent2target.md)

## 推荐继续阅读

- [论文 HTML](https://arxiv.org/html/2612.15093v1)
- [官方实现与 README](https://github.com/robolive-latent2target/RoboLive)
