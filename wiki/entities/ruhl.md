---
type: entity
project_id: ruhl
title: "RUHL (Robot-Use Heuristic Learning)"
project: https://xwzhang221.github.io/RUHL/
code: https://github.com/xwzhang221/RUHL
repository_owner: xwzhang221
tags: [heuristic-learning, code-as-policy, coding-agent, manipulation, bimanual, robodojo, open-source, hunan]
authors: ["Xingwu Zhang"]
status: complete
updated: 2027-01-02
original:
  - ../../sources/sites/ruhl-project.md
  - ../../sources/repos/ruhl.md
sources:
  - ../../sources/sites/ruhl-project.md
  - ../../sources/repos/ruhl.md
  - ../../sources/blogs/wechat_sourcemind_ruhl_2026-12-31.md
related:
  - ./beating-neural-nets-with-code.md
  - ./robodojo.md
  - ./paper-pyrua-dex.md
  - ../methods/aspire.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ../tasks/bimanual-manipulation.md
summary: "RUHL（湖南大学 Xingwu Zhang，2026-12-30）受 Heuristic Learning 启发，用离线两层编程智能体闭环迭代纯 Python 双臂操作策略；推理期零神经网络、仅读三路 RGB 与本体感知（CPU < 1 ms/步），MIT 开源；在 RoboDojo Agent 赛道 Seed-0 的 46 配置自报四维均值 90.66% / SR 85.19%，但需区分其 rollout 迭代与指令路由机制同官方 2026-12-29 合规规则的边界。"
---

# RUHL
**机器人操作启发式学习（Robot-Use Heuristic Learning）**

> 署名复核（2027-01-02）：[项目原始发布页](https://xwzhang221.github.io/RUHL/)及[既有原文归档](../../sources/sites/ruhl-project.md)署名 Xingwu Zhang；独立项目不因多个原文归档缺少论文编号而遗漏公开具名作者。

## 一句话定义

**RUHL** 是由湖南大学本科生 Xingwu Zhang 发布的开源双臂操作实验项目：用离线两层编程智能体闭环迭代 **33 个纯 Python 运行时模块**（仅依赖 `NumPy` / `OpenCV` / `SciPy`），部署推理时不使用任何神经网络、预训练权重、深度通道、仿真真值或在线大模型 token。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUHL | Robot-Use Heuristic Learning | 将代码库视为参数空间、以离线编程智能体进化纯 Python 操作策略的方法 |
| HL | Heuristic Learning | Jiayi Weng 提出的以可执行程序与统计参数为搜索空间的非神经网络范式 |
| FK / IK | Forward / Inverse Kinematics | ARX X5 六自由度机械臂正/逆运动学求解（`arm.py`） |
| SVD | Singular Value Decomposition | 对球形槌头切锥射线做奇异值分解估计三维球心方向（`_mallet_rays()`） |
| OCR | Optical Character Recognition | 单应变换校正后的拓扑数字识别（`digits.py`），无预训练权重 |
| SR | Success Rate | 二元整回合完成率；区别于过程分 `Mean Score` |
| SHA-256 | Secure Hash Algorithm 256-bit | 用于锁定 `deploy.py` 观测白名单未被篡改的校验摘要 |

## 为什么重要

主流双臂操作方案多依赖大型预训练 VLA、人类遥操作数据或运行时调用 VLM 在线规划。RUHL 延续 [Beating Neural Nets with Code](./beating-neural-nets-with-code.md) 的思路，把试错与推理完全前置到离线代码演化阶段，给机器人操作研究提供了一条极端参照线：**在结构化、相机标定已知的仿真操作任务上，纯显式几何 + 数值 IK + 离线失败驱动迭代能走多远？** 同时，它也把「部署零 token」与「开发算力成本、任务特化、规则合规性、真机泛化」之间的张力暴露得很清楚。

| 项目 | 核对信息 |
|---|---|
| 机构 | 湖南大学（Hunan University）— Xingwu Zhang（测控技术与仪器本科生） |
| 发布日期 | 项目页 2026-12-30；仓库创建 2026-12-30（commit `ec38d04`）；SourceMind 公众号解读 2026-12-31 |
| 平台与本体 | RoboDojo Agent 赛道双臂仿真（ARX X5，6-DoF × 2，25 Hz 控制） |
| 开源状态 | **已开源（MIT License）** — [`xwzhang221/RUHL`](https://github.com/xwzhang221/RUHL)，无独立 arXiv 论文 |
| 推理预算 | 仅 CPU（`NumPy` / `OpenCV` / `SciPy`），作者报告稳态每步 < 1 ms；零神经网络 / 零在线 LLM |

## 流程总览

下图概括 RUHL 离线两层演化闭环（`harness/`）与在线四层纯代码推理栈（`XPolicyLab/policy/RUHL/`）的边界，依据项目页与仓库 `docs/workflow.md`、`docs/architecture.md` 整理：

```mermaid
flowchart TD
  subgraph Offline["离线两层编程智能体演化闭环（harness/）"]
    S0["Stage 0: 契约锁定<br/>audit_policy.py + deploy.py SHA-256"]
    S1["Stage 1: 全量评测与低分分诊<br/>summarize_eval.py 汇总 _result.json"]
    S2["Stage 2: 并行模块隔离<br/>spawn_worktree.sh（单模块 + 单 GPU）"]
    S3["Stage 3: 公开 RGB 探针与几何修正<br/>live_probe.py 拼图/时间序列 → 改纯 Python + 写单测"]
    S4{"Stage 4: 单调回归门禁<br/>gate_check.sh + 同模块任务零退步"}
    M["合并至 main 并进入下一波"]
    R["回滚并尝试下一假设"]
    S0 --> S1 --> S2 --> S3 --> S4
    S4 -->|通过| M --> S1
    S4 -->|失败或退步| R --> S3
  end

  subgraph Online["冻结纯 Python 推理栈（XPolicyLab/policy/RUHL/）"]
    L3["L3 事件驱动协程策略<br/>deploy.py → model.py → policy.py / router.py"]
    L2["L2 腕部立体视觉与专项感知<br/>plug_key.py / precision_skills.py / digits.py"]
    L1["L1 纯 RGB 三维几何<br/>eyes.py / vision.py / regions.py"]
    L0["L0 ARX X5 运动学与控制<br/>arm.py / motion.py（FK + 14 步 IK）"]
    L3 --> L2 --> L1 --> L0
  end

  M -.冻结部署.-> L3
```

## 源码运行时序图

以下时序图严格对齐仓库 commit `ec38d04` 中 `XPolicyLab/policy/RUHL/deploy.py`、`model.py`、`policy.py`、`router.py`、`eyes.py`、`motion.py` 与 `arm.py` 的实际调用路径（WebSocket 服务由 RoboDojo 的 `XPolicyLab/serve.py` 加载 `deploy.yml` 指定的 `Model` 类）：

```mermaid
sequenceDiagram
  autonumber
  participant Sim as RoboDojo TASK_ENV
  participant Deploy as deploy.py
  participant Model as model.py (Model)
  participant Agent as policy.py (Agent)
  participant Router as router.py (_skill)
  participant Geom as eyes.py / 技能模块
  participant Ctrl as motion.py / arm.py

  Sim->>Deploy: eval_one_episode_batch(TASK_ENV, model_client)
  Deploy->>Model: reset()
  loop 直到 e.is_episode_end()
    Sim-->>Deploy: get_obs_batch(ids)
    Deploy->>Deploy: clean(o) 白名单过滤（3路RGB+内外参+本体+instruction）
    Deploy->>Model: update_obs_batch(clean_obs)
    Deploy->>Model: get_action_batch(ids)
    Model->>Agent: act(o)（首次创建 Agent 并启动 run() 生成器）
    Agent->>Router: dispatch(agent, text, camera)（关键词子串路由）
    alt 到达显式观测屏障（yield None）
      Agent->>Geom: Camera(obs) 与纯 RGB 几何/立体三角/OCR 感知
      Geom-->>Agent: 目标位姿与任务队列（self.jobs）
    end
    Agent->>Ctrl: solve_ik() / interpolate() 生成关节目标
    Ctrl-->>Agent: 8 步动作块（float32 关节/夹爪指令）
    Agent-->>Model: chunk（校验 len==8 且全有限值）
    Model-->>Deploy: chunks
    loop j = 0..7
      Deploy->>Sim: take_action_batch(actions, live)
    end
  end
```

关键复现路径：无 GPU 时可先运行 `bash harness/gate_check.sh`（执行 `audit_policy.py`、离线 `pytest` 与 `ruff`）；接入官方 RoboDojo 与 Isaac Sim 后，按 `deploy.yml`（`protocol: ws`、`eval_batch: true`、`action_type: joint`）挂载至 `XPolicyLab/policy/RUHL`，并用 `harness/live_probe.py` 开展隔离诊断。

## 核心原理

1. **观测白名单与静态审计：** `deploy.py:clean(o)` 仅放行 `cam_head`、`cam_left_wrist`、`cam_right_wrist` 的 `640×480` RGB、3×3 内参、4×4 外参、双臂 `arm_joint_state` / `ee_pose` / `ee_joint_state` 及自然语言 `instruction`；`harness/audit_policy.py` 锁定 `deploy.py` 的 SHA-256（`a2021a3b5859674c...`）并正则拦截预训练权重加载器、深度通道与仿真内部模块导入。
2. **L0 显式运动学与控制（`arm.py`、`motion.py`）：** 基于 `X5A.urdf` 硬编码 6 关节偏移与轴向构建 `chain()`，文档报告 FK 验证精度达 0.03 mm；`solve_ik()` 先用 `_seed()` 构造解析初值，再迭代阻尼最小二乘（默认 `iterations=14`）求解工具末端位姿；另含 `transfer(..., relay=True)` 双臂交接。
3. **L1 纯 RGB 三维几何（`eyes.py`、`vision.py`、`regions.py`）：** 通过腕部外参偏移消除 Isaac 多环境全局坐标平移，结合二次光照与 Lab 色彩空间自适应背景建模，提取轮廓并拟合圆/立方体三维投影。
4. **L2 腕部立体视觉与专项感知：**
   - **`plug_key.py:blade_direction()`**：沿钥匙主轴比较两端轮廓点横向分布标准差，区分圆柄（bow）与窄长插入端（blade），结合双视角腕部三角测量对准锁孔。
   - **`precision_skills.py:_mallet_rays()`**：HSV 分割红色球形槌头，将边缘像素反投影为切锥射线并做 SVD，取最小奇异向量估计指向球心的三维方向。
   - **`digits.py` / `dynamic_mem.py`**：单应校正后做无权重拓扑 OCR，以及传送带运动跟踪和夹爪开合度漏抓恢复。
5. **L3 事件驱动协程策略（`policy.py`、`router.py`）：** 用 Python 生成器（`yield` / `yield from`）执行成段关节插值，只在显式 `yield None` 屏障处调用相机感知，降低 CPU 开销（作者报告稳态每步 < 1 ms）。`router._skill()` 与 `policy.Agent.run()` 依据 `instruction` 字符串关键词分派到 22 类任务族技能函数。

## 工程实践

- **开源与复现核查（步骤 2.5）：** 仓库 [`xwzhang221/RUHL`](https://github.com/xwzhang221/RUHL) 为 **已开源（MIT License）**；不含预训练权重，不含独立数据集，仿真复现依赖外部官方 [RoboDojo](./robodojo.md) + Isaac Sim + GPU。
- **本地实测验证（commit `ec38d04`）：**
  - `sha256sum deploy.py` 与 `audit_policy.py` 锁定值 `a2021a3b5859674c9dcafcdb116c8e7984eb327909f4b8e6e9be35c4be258f10` 完全一致。
  - `python3 harness/audit_policy.py --policy-dir XPolicyLab/policy/RUHL` 输出 `AUDIT PASS: 32 runtime modules verified`（加 `deploy.py` 合计 33 个非测试运行时 `.py` 文件）。
  - **测试数量差异：** 文档（README/项目页/workflow/微信稿）多处写「353 offline unit tests」；实查 `ec38d04` 下有 **39 个** `test_*.py` 文件，含 **523 个**顶层 `def test_*` 与 **166 个**类内 `def test_*`（合计 **689 个**测试函数定义）。当前容器因系统 `numpy 2.2.6` 与 NumPy 1.x 编译的 `cv2` 及 `anyio` pytest 插件冲突，未完成 pytest 实跑。
- **代码摘录差异：** 项目页与微信稿展示的 `solve_ik()` 为简化教学片段；仓库实际 `arm.py:solve_ik()` 使用 `_seed()` 与 `scipy.spatial.transform.Rotation` 做完整工具末端位姿阻尼最小二乘。
- **算力与额度口径：** 作者自报仅用单次编程智能体 **20x 档一周额度**即迭代至 90.66%；该数字依赖具体智能体工具定价与并行 GPU 数量，仓库未公开完整 token 账单与 GPU 小时数。

## 实验与评测

全部数字为作者在 **RoboDojo Agent 赛道 Seed 0**（46 个配置，共 1,700 回合）上的自报仿真结果；下表列出自报均值与基于项目页 46 行明细表的本地算术重算结果：

| 维度 | 配置数 | 回合数 | 自报 Mean Score | 本地重算均值 | 代表任务（Mean Score） |
|---|---:|---:|---:|---:|---|
| Memory | 6 | 300 | **97.33%** | 97.3333% | `cover_blocks` 100.0%、`match_and_pick_from_conveyor` 98.0%、`press_by_number` 96.0% |
| Precision | 8 | 400 | **94.91%** | 94.9125% | `plug_in_charger` 98.0%、`insert_tubes` 96.4%、`insert_key` 96.3%、`play_Xylophone` 96.0% |
| Long-Horizon | 8 | 400 | **85.90%** | 85.9000% | `play_tic_tac_toe` 100.0%、`make_kong` 96.0%；弱项 `fill_egg_holder` 54.5%、`fill_pen_holder` 71.1% |
| Generalization | 24（12 base + 12 rand） | 600 | **84.49%** | 84.4917%（base 89.0333% / rand 79.9500%） | `arrange_largest_number` 95.2%/100.0%、`push_T` 96.0%/92.0%；弱项 `sweep_blocks` 76.0%/44.0%、`hang_mugs` 74.4%/38.0% |
| **四维等权平均** | **46** | **1,700** | **90.66%** | **90.6594%** | ≥90%：**29/46**；≥80%：**38/46** |

- **过程分 vs 成功率口径：** 微信文章标题称「平均成功率到 90%」，但一手项目页明确 **90.66%** 是四维等权 **Mean Score（过程分）**，**整回合成功率（SR）为 85.19%**。由于公开明细表未列分任务 SR，**85.19%** 无法从明细表独立重算。
- **反常样本：** `stack_bowls` 随机化场景（88.6%）高于基础场景（62.6%），提示单 seed × 25 回合下仍存在明显方差或视觉/阈值偶然性。

## 与其他工作对比

| 维度 | **RUHL** | **[Beating Neural Nets with Code](./beating-neural-nets-with-code.md)** | **[PyRUA-Dex](./paper-pyrua-dex.md)** | **[ASPIRE](../methods/aspire.md)** |
|---|---|---|---|---|
| 目标任务 | RoboDojo ARX X5 双臂桌面操作（46 配置） | Atari / MuJoCo / ImageNet / Go / Dex5-S 自由转笔 | Bench2Dex / DexJoCo 双手灵巧操作 | LIBERO-Pro / Robosuite / BEHAVIOR-1K |
| 推理期模型 | 纯 Python，零神经网络 / 零在线 LLM | 冻结规则程序 / 统计参数，零在线 LLM | 冻结分阶段 Python 程序，零在线 LLM | 依赖预训练感知（如 SAM3）与代码技能库 |
| 开发期反馈 | RoboDojo `live_probe` 公开 RGB + `_result.json` | 仿真/数据集反馈 + 统计拟合/搜索 | 并行仿真探索 + 检查点回退 + 阶段精炼 | 闭环原语多模态 trace + 进化搜索 |
| 开源状态 | 已开源（MIT，含 harness 与完整模块） | 公开代码与记录（根仓未见 LICENSE） | `dex` 分支仅说明与示意图 | 已开源（Apache-2.0，依赖 gated SAM3） |
| 真机验证 | 无 | 无（仅仿真） | 有真机演示（无系统重复统计） | 有真机验证报告 |

**与 RoboDojo 官方 Agent Track 规则对照：** 依据知识库归档的 [RoboDojo Agent Track 2026-12-29 规则](../../sources/sites/robodojo-agent-track-rule-2026-12-29.md)，第 3 节禁止使用 RoboDojo 布局 rollout 的奖励、失败或轨迹迭代修改策略或 harness，第 4 节禁止按任务选择预写动作程序或工作流。RUHL 的开发闭环显式依赖 RoboDojo `live_probe.py` 失败帧与 `_result.json` 分数，且 `router.py` / `policy.py` 通过指令关键词路由至任务族专用模块。因此 **RUHL 属于「离线针对 RoboDojo 迭代的启发式编程策略」研究基准点，不等同于 RoboDojo 官网 Agent Separate 合规认证榜上的冻结通用智能体成绩。**

## 结论

**一句话总判：RUHL 用可审计的纯 Python 代码把「结构化双臂仿真操作中显式几何 + 离线智能体闭环」的上限推到四维过程分 90.66% / SR 85.19%，但它同时暴露了离线 rollout 耦合、任务路由特化与随机化掉分的硬边界。**

1. **区分「推理零模型」与「开发零成本」** — CPU < 1 ms/步极适合低成本部署参照，但 20x 档一周编程智能体额度与并行 GPU 仿真试错才是主要成本。
2. **不要把过程分 90.66% 混作成功率** — 一手页自报 SR 为 85.19%，且明细表缺分任务 SR，引用时务必区分口径。
3. **跨评测比较先看规则边界** — 与 [RoboDojo](./robodojo.md) 现行 Agent Track 规则（§3/§4）不同，RUHL 不应直接与禁止布局迭代的冻结 Agent 条目做同榜排名。
4. **关注泛化掉分而非最高单任务分** — `hang_mugs`（-36.4 pp）、`sweep_blocks`（-32.0 pp）、`make_toast`（-23.0 pp）显示纯颜色/几何启发式在场景与外观随机化下脆弱。
5. **工程可借鉴处在于审计与回归门禁** — `deploy.py` SHA-256 白名单、`audit_policy.py` 静态拦截与单模块 `git worktree` 回归流程，可直接迁移到 [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)。

## 局限与风险

- **未独立复跑仿真：** 本次核验仅完成源码静态审计、算术复核与公开文档通读，未运行 Isaac Sim / RoboDojo，且当前容器未完成 pytest 实跑。
- **随机化与开放域泛化受限：** `sweep_blocks`、`hang_mugs`、`make_toast` 随机变体大幅掉分；仅在 Seed 0 单种子评测，无法评估跨种子稳定性。
- **无真机实验：** 仿真低成本重置与精确相机标定、无滑移/柔性误差显著降低调参难度；真机受试验次数、安全与标定漂移约束，同样迭代机制难以直接照搬。
- **任务特化与规则差异：** 依赖 22 类任务族模块与自然语言关键词路由，走出已知任务族的迁移能力未获验证；且与 RoboDojo 2026-12-29 Agent Track §3/§4 合规要求存在差异。
- **仓库元信息差异：** 文档标注「353 项离线单测」与仓库当前 `ec38d04` 下的 `test_*.py` 计数（39 文件 / 689 定义）不一致；仓库仅含 `Initial commit`，未公开逐波演化 Git 历史与失败日志。

## 关联页面

- [Beating Neural Nets with Code](./beating-neural-nets-with-code.md) — 上游 Heuristic Learning 思想来源
- [RoboDojo](./robodojo.md) — 评测基准本体与 Agent Track 合规规则
- [PyRUA-Dex](./paper-pyrua-dex.md) — 同向「离线编程智能体迭代 + 部署冻结 Python 程序」的灵巧手工作
- [ASPIRE](../methods/aspire.md) — 依赖预训练感知与技能库蒸馏的 code-as-policy 对照
- [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md) — 可编程操作代理接口综述
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) — 回归门禁与隔离演化工作流
- [双臂操作（Bimanual Manipulation）](../tasks/bimanual-manipulation.md) — ARX X5 双臂协同与交接任务域
- [智能体机器人纵深路线 Stage 2C](../../roadmap/depth-agentic-robotics.md) — 离线编译计算图 / 冻结代码策略分支

## 参考来源

- [RUHL 官方项目页归档（2026-12-30）](../../sources/sites/ruhl-project.md)
- [RUHL 官方代码仓库归档（`ec38d04`）](../../sources/repos/ruhl.md)
- [SourceMind 微信公众号报道归档（2026-12-31，二手线索）](../../sources/blogs/wechat_sourcemind_ruhl_2026-12-31.md)
- [RoboDojo Agent Track 规则与榜单快照（2026-12-29）](../../sources/sites/robodojo-agent-track-rule-2026-12-29.md)

## 推荐继续阅读

- [RUHL 官方项目博客](https://xwzhang221.github.io/RUHL/) 与 [GitHub 仓库](https://github.com/xwzhang221/RUHL)
- [Jiayi Weng — Beating Neural Nets with Code (Heuristic Learning)](https://trinkle23897.github.io/beating-neural-nets/)
- [RoboDojo Agent Track Rule](https://robodojo-benchmark.com/leaderboard/agent-rule)
