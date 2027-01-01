---


type: entity
authors:
  - "Yitang Li"
  - "Zhengyi Luo"
  - "Tonghe Zhang"
  - "Cunxi Dai"
  - "Andrea Tirinzoni"
  - "Anssi Kanervisto"
  - "Haoyang Weng"
  - "Kris Kitani"
  - "Mateusz Guzek"
  - "Ahmed Touati"
  - "Alessandro Lazaric"
  - "Matteo Pirotta"
  - "Guanya Shi"
institutions: [tsinghua, cmu, meta]
tags: [paper, humanoid, rl, motion-control, body-system-stack, bfm, behavior-foundation-model, meta, cmu]
status: complete
updated: 2027-01-02
arxiv: "2511.04131"
venue: "2025 · arXiv"
code: https://github.com/LeCAR-Lab/BFM-Zero
original:
  - ../../sources/papers/bfm_awesome_bfm_zero_arxiv_2511_04131.md
summary: "BFM-Zero：latent prompt 统一目标姿态、奖励优化、恢复与少样本适配；在 RL 身体系统栈属参考跟踪层，在 BFM 谱系属 Forward-backward 表征。"
related:
  - ./egalahad-sim2real.md
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-05-promptable-control.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-01-forward-backward-representation.md
  - ../concepts/behavior-foundation-model.md
  - ../entities/paper-behavior-foundation-model-humanoid.md
  - ../entities/paper-tech-humanoid-control.md
  - ../entities/paper-i-bfm.md
  - ../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md
  - ./paper-p-bfm.md
  - ./paper-bejepa.md
  - ./paper-latentbfm.md
sources:
  - ../../sources/papers/humanoid_rl_stack_19_bfm_zero_a_promptable_behavioral_foundation_mode.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/bfm_awesome_bfm_zero_arxiv_2511_04131.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md
---

# BFM-Zero

**BFM-Zero**（*A Promptable Behavioral Foundation Model for Humanoid Control*，arXiv:2511.04131）训练可提示的行为基础模型，用 latent prompt 统一目标姿态、奖励优化、恢复与少样本适配。

> **同主题深读：** [paper-behavior-foundation-model-humanoid](../entities/paper-behavior-foundation-model-humanoid.md) — 同题材（人形 BFM）的另一篇论文深读页，两者并非同一工作；本页保留本文的 survey 坐标与交叉引用。

> **相关新工作：** [BeJEPA](./paper-bejepa.md) — 进一步把世界位置与朝向纳入人形目标条件行为模型，并用 Dynamic / Successor 双预测器拆分即时物理变化与长期行为。

> 署名核对：[arXiv:2511.04131v2 论文首页](https://arxiv.org/pdf/2511.04131v2)（2027-01-02）。按 v2 PDF 首页顺序（Andrea Tirinzoni 在 Anssi Kanervisto 前），含清华 IIIS 实习作者署名机构。

## 一句话定义

BFM-Zero 是这批论文里概念最值得单独拎出来的一篇。它的目标是训练一个 promptable behavioral foundation model for humanoid control。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **02 参考跟踪 · 通用控制**（#19/42）。
- BFM-Zero 是这批论文里概念最值得单独拎出来的一篇。它的目标是训练一个 promptable behavioral foundation model for humanoid control。
- 它不是为每个任务单独训练策略，而是通过无监督强化学习学一个统一 latent space，让运动追踪、目标姿态、奖励优化等任务都能映射到同一个行为空间。
- 它的关键思想是 Forward-Backward representation。给定某类 reward 或 prompt，系统可以在 latent space 里找到对应的 z，策略再以 z 为条件执行行为。

## 核心信息

| 字段 | 内容 |
|------|------|
| 论文 | <https://arxiv.org/abs/2511.04131> |
| 项目页 | <https://lecar-lab.github.io/BFM-Zero/> |
| 代码 | <https://github.com/LeCAR-Lab/BFM-Zero> |
| 机构 | CMU；Meta |

### 在 42 篇 RL 运动控制身体系统栈中

| 字段 | 内容 |
|------|------|
| 编号 | 19/42 |
| 系统栈层 | 02 参考跟踪 · 通用控制 |
| 索引来源 | [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) |

### 在 BFM 41 篇技术地图中

| 字段 | 内容 |
|------|------|
| 编号 | 01/41 |
| 分组 | 01 Forward-backward 表征 |
| 索引来源 | [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) |

## 核心机制（归纳）

### 1）策展导读要点

BFM-Zero 是这批论文里概念最值得单独拎出来的一篇。它的目标是训练一个 promptable behavioral foundation model for humanoid control。

### 2）策展导读要点

它不是为每个任务单独训练策略，而是通过无监督强化学习学一个统一 latent space，让运动追踪、目标姿态、奖励优化等任务都能映射到同一个行为空间。

### 3）策展导读要点

它的关键思想是 Forward-Backward representation。给定某类 reward 或 prompt，系统可以在 latent space 里找到对应的 z，策略再以 z 为条件执行行为。

### 4）策展导读要点

语言模型有 token，视觉模型有 patch，人形机器人可能也需要一种行为 token 或 latent action。上层系统不一定直接输出 29 个关节目标，而是输出“向前走、低重心、右手支撑、保持柔顺、恢复站立”这类身体意图的 latent prompt。

## 源码运行时序图

官方仓库 [LeCAR-Lab/BFM-Zero](https://github.com/LeCAR-Lab/BFM-Zero)（Humanoidverse）：训练入口 `uv run python -m humanoidverse.train`；推理分 `tracking_inference` / `goal_inference` / `reward_inference`；可导出 ONNX。LaFan 等运动数据经 Git LFS / HF 拉取。一次完整运行如下（命令以仓库 README 为准）：

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant DATA as LaFan / motion pkl<br/>humanoidverse/data
    participant TR as humanoidverse.train
    participant ENV as Humanoidverse 环境
    participant BFM as BFM-Zero agent<br/>可提示潜变量
    participant INF as tracking / goal /<br/>reward_inference
    participant ONNX as ONNX 导出
    U->>DATA: 拉取运动与任务数据
    U->>TR: uv run python -m humanoidverse.train
    loop 训练迭代
        TR->>ENV: 批量交互
        ENV-->>BFM: 轨迹缓冲
        BFM->>BFM: 更新可提示行为基础模型
    end
    U->>INF: 指定 tracking / goal / reward 模式
    INF->>BFM: 采样 / 条件 latent z
    INF-->>U: 仿真回放
    U->>ONNX: 导出部署权重
    ONNX-->>U: exported/*.onnx（sim2sim / 真机）
```

- **同一模型多推理头**：训练一次，推理脚本按任务接口切换，而不是为每个下游重训整网。
- **ONNX 为部署边界**：Python 训练与导出后的仿真/真机栈解耦。

## 常见误区与局限

1. Motion tracking 论文的泛化常指 **参考分布内**；换数据源或接触条件仍可能崩塌。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 对比

| 路线 | 条件与输出 | 与 BFM-Zero 的区别 |
|---|---|---|
| 每个技能单独训练跟踪策略 | 针对具体参考动作优化一个策略 | BFM-Zero 通过 Forward–Backward 表征学习共享行为潜空间，以 latent prompt 复用策略 |
| 传统 AMP 风格运动先验 | 通过运动分布约束策略动作风格 | BFM-Zero 的潜变量还承担目标姿态、奖励条件与行为检索接口，不只是风格正则 |
| 上层 VLA 直接输出低层动作 | 由任务条件生成关节或末端动作 | BFM-Zero 主要提供可提示的身体行为控制层，不能直接等同于视觉语言任务规划 |

本表比较接口和训练目标，不宣称未核对的成功率优势；参见 [论文](https://arxiv.org/abs/2511.04131)、[来源归档](../../sources/papers/bfm_awesome_bfm_zero_arxiv_2511_04131.md)。


## 结论

**真正重要的是用 Forward-Backward 表征学统一 latent prompt 空间，让跟踪、目标姿态、奖励优化与恢复映射到同一行为条件；次要的是为每个任务单独训一套策略。**

1. **行为 token 视角** — 上层不必直接出 29 个关节目标，而输出「向前走 / 低重心 / 恢复站立」一类身体意图的 latent \(z\)；策略以 \(z\) 为条件执行。
2. **统一接口** — 无监督 RL 学共享行为空间后，运动追踪、目标姿态、奖励优化等任务都映射到同一 latent，再条件化执行。
3. **工程复用** — 官方栈训练一次，推理按 `tracking` / `goal` / `reward` 切换；ONNX 导出把 Python 训练与仿真/真机部署解耦。
4. **选型坐标** — 在 42 篇栈属参考跟踪·通用控制（#19），在 BFM 41 篇属 Forward-backward 表征（#01）；与「每技能一策略」的 mimic/tracking 路线对照读。
5. **量化读原文** — 本页评测节未抄表；benchmark / 消融 / 真机数字以 PDF 与项目页为准，勿把参考分布内泛化外推到任意接触条件。

## 关联页面

- [LatentBFM](./paper-latentbfm.md) — 在 FB-CPR 类在线预训练中改用双路 TD-JEPA 与共享参考度量，统一姿态、跟踪、奖励提示。

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。
- RL 身体系统栈：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- BFM 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- [I-BFM](./paper-i-bfm.md) — 把 FB 行为基础模型从人形身体运动扩展到物体与接触耦合的交互控制。
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 同框架 TLDR 姊妹线：[TeCH（RoboParty Lab）](./paper-tech-humanoid-control.md)
- 同实验室少样本域适应：[FADA（Planner–IDM）](./paper-fada-humanoid.md)（arXiv:2606.28476）
- AMP 姊妹篇：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)
- Real2Sim 适配器语境：[Agentic Real2Sim](./paper-agentic-real2sim.md) — 人形适配器引用 BFM-Zero 风格运动上下文（arXiv:2607.19190）
- 本体多项式条件插件：[PRISM](./paper-prism.md) — 对 `history_actor` 做因式分解多项式交互，降低跟踪 EMD（arXiv:2607.23473）
- 任务空间坐标对照：[FB / BFM-Zero / INTACT / Mimic / VLA](../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md) — 拟人子流形 + 防坍缩 + off-policy \(Z\) 采样的统一读法
- [P-BFM](./paper-p-bfm.md) — 同属 FB + 无监督 RL 路线，扩展到深度感知地形适应与全局根运动指令（ERI）

## 工程实践

以下数字均出自论文 ICLR 2026 版（arXiv:2511.04131v2）正文与附录 Table 1；官方代码未在本页复现。

- **仿真与数据：** IsaacLab 中的 Unitree G1，仿真 200 Hz、控制 50 Hz；行为数据为重定向到 G1 的 LAFAN1（40 段、数分钟长，切成 10 秒片段），按 EMD 跟踪误差做指数优先级采样；回合初始状态混合随机跌倒姿态（概率 0.3）与动捕状态。AMASS 仅作分布外测试，另在 Booster T1 上验证通用性。
- **训练规模（Table 1）：** 1024 个并行环境、batch 1024、UTD 16、300 万次梯度步、约 1.92 亿环境步、回放池约 500 万 transition、折扣 0.98、历史长度 H=4、回合长 500；潜变量维度 256（32/64/128 明显变差，≥256 相近）。
- **学习率与正则：** F、actor、Q_D、Q_R 为 3e-4，B 与判别器为 1e-5；判别器系数 0.05、奖励正则系数 0.02、梯度惩罚 10、正交性损失系数 100。
- **网络：** actor 与 F/Q_D 用带 LayerNorm、Mish 的残差块，Q_R 用普通 MLP，critic 用 2 网络集成；B 与判别器为 ReLU MLP；训练配方借鉴 FastTD3 的大规模并行 off-policy。附录报告 MLP 放大后部分种子发散。
- **sim2real 要点：** 非对称训练（actor 看本体观测历史，critic 看特权状态）、域随机化（连杆质量、摩擦、关节偏置、躯干质心、扰动与传感器噪声）、辅助惩罚奖励（关节限位、动作变化率、足部朝向等）。
- **部署推理：** 真机跟踪的前瞻帧数为 3；奖励推理用约 40 万样本；少样本适配用 CEM 在潜空间搜索（如躯干加 4 kg 的单姿态适配）。
- **踩坑：** 去掉辅助奖励后仿真指标几乎不变甚至略升，真机却严重不稳（控制量过大、落脚不准），因此不能只看仿真指标。
- **局限（作者自述）：** 能力受训练动作集限制，尚无 scaling law；历史+DR 仍需更强在线适应才能可靠表达复杂动作。

## 参考来源

- [humanoid_rl_stack_19_bfm_zero_a_promptable_behavioral_foundation_mode.md](../../sources/papers/humanoid_rl_stack_19_bfm_zero_a_promptable_behavioral_foundation_mode.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 42 篇总表
- [bfm_awesome_bfm_zero_arxiv_2511_04131.md](../../sources/papers/bfm_awesome_bfm_zero_arxiv_2511_04131.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — RL 运动控制微信公众号编译导读
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — BFM 41 篇微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)
- 论文：<https://arxiv.org/abs/2511.04131>
- [zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md](../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md) — 任务空间表征对照（知乎专栏）

## 推荐继续阅读

- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
- [19 篇 AMP 运动先验姊妹篇](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)
