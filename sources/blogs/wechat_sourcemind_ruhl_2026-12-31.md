# 机器人操作启发式学习：零模型只用Python，RoboDojo平均成功率到90%

> 微信公众号报道归档（blog / 二手转述层）；保留元数据、核心论点与核对结论，不整篇转存全文。一手项目页与源码归档见 [`sources/sites/ruhl-project.md`](../sites/ruhl-project.md) 与 [`sources/repos/ruhl.md`](../repos/ruhl.md)。

- **标题：** 机器人操作启发式学习：零模型只用Python，RoboDojo平均成功率到90%
- **公众号：** SourceMind（`gh_dfbfc2dace34`）
- **作者署名：** Xingwu Zhang
- **发布时间：** 2026-12-31 17:21（CST / UTC+8）
- **原始链接：** <https://mp.weixin.qq.com/s/-x2Y97qZji_BmIHMtv2Lng>
- **资料类型：** 微信公众号技术解读（**二手资料，基于项目主页与公开仓库整理**）
- **入库日期：** 2026-12-31
- **抓取方式：** 使用 `MicroMessenger` UA 拉取页面 HTML（`len=3,178,324`，无验证页），解析 `#js_content` 提取正文（10,887 字符）与文内参考链接。
- **核对范围：** 通读正文第 01–05 节（导读、两层闭环工作流、四层纯 Python 栈与三段源码摘录、RoboDojo 46 配置结果表、复现说明）及文末 16 条注释链接；并与官方项目页和开源仓库逐项核对。
- **通读：** 已完成

## 正文要点提炼

1. **核心问题与定位：** 受 Jiayi Weng 提出的启发式学习（Heuristic Learning，HL）启发，湖南大学本科生 Xingwu Zhang 发布 **RUHL（Robot-Use Heuristic Learning）**，探索在推理时彻底移除神经网络、预训练模型、物体 3D 网格、仿真真值与在线 LLM token 的条件下，离线编程智能体能否用纯 Python（`NumPy` / `OpenCV` / `SciPy`）在双臂操纵基准 RoboDojo Agent 赛道完成任务。
2. **两层闭环离线迭代：** 外层协调智能体按官方 `_result.json` 汇总失败并按模块分组；内层工作智能体在独立 `git worktree` + 单 GPU 下只修改一个模块，通过 `harness/live_probe.py` 查看公开 RGB 拼图/时间序列与关键帧，补充离线单元测试并经 `harness/gate_check.sh` 回归与无退步门禁后合并。
3. **四层纯代码推理栈：** L0 运动学与控制（ARX X5 显式 FK + 14 步阻尼最小二乘数值 IK）、L1 纯 RGB 3D 几何（标定对齐、二次光照 + Lab 背景建模、圆/立方体投影拟合）、L2 腕部立体视觉与专项感知（双视角射线三角测量、球形槌头切锥 SVD、单应校正 OCR）、L3 事件驱动协程策略（Python 生成器状态机，仅在观测点触发视觉计算，稳态 CPU 每步 < 1 ms）。
4. **文中自报成绩：** 使用编程智能体 20x 档一周额度，在 RoboDojo Agent 赛道 Seed 0 全部 46 个仿真配置（1,700 回合）报告四维平均分 **90.66%**（整回合成功率 **85.19%**）：记忆 **97.33%**、精细操作 **94.91%**、长程任务 **85.90%**、泛化 **84.49%**。
5. **文中自报局限：** 泛化随机化场景明显掉分（如 `sweep_blocks` 76.0%→44.0%、`hang_mugs` 74.4%→38.0%），走出结构化任务类别后的泛化仍是开放问题；真机受试验次数与安全约束限制，难以低成本快速试错收敛。

## 与一手来源核对及勘误

| 公众号表述 | 一手来源核对结果 |
|---|---|
| 湖南大学本科生 Xingwu Zhang | 与个人主页 <https://xwzhang221.github.io/> 一致（湖南大学测控技术与仪器本科生，预计 2027-06 毕业）。 |
| 四维平均 90.66%（记忆 97.33%、精细 94.91%、长程 85.90%、泛化 84.49%） | 与官方项目页 46 行 Mean Score 表完全一致；本地算术复核得四维等权 **90.6594%**、29/46 ≥90%、38/46 ≥80%、总回合 **1,700**。 |
| 整回合成功率 85.19% | 与官方项目页、README 口径一致，但项目页 46 行明细表仅给 `Mean Score` 未给分任务 SR，无法从明细表独立重算 **85.19%**。 |
| 33 个纯 Python 模块、353 项离线 CPU 单元测试 | 仓库 commit `ec38d04` 下非 `test_*` 运行时 `.py` 文件确为 **33 个**；但 `test_*.py` 共 **39 个**，含 **523 个**顶层 `def test_*` 与 **166 个**类内 `def test_*`（合计 **689** 个测试定义），文档所述「353」可能滞后于当前主分支（本环境因 NumPy/pytest 版本冲突未实跑 pytest）。 |
| 三段代码摘录（`blade_direction`、`_mallet_rays`、`solve_ik`） | 在 `plug_key.py`、`precision_skills.py`、`arm.py` 中均有同名实现，微信/项目页展示为精简示意版（例如真实 `solve_ik()` 使用 `scipy.spatial.transform.Rotation` 与 `_seed()` 解析初值，而非文中简化版 Jacobian 伪代码）。 |
| 标题称「RoboDojo平均成功率到90%」 | **口径提示：** **90.66%** 是四维平均**过程分（Mean Score）**，作者同时报告的**整回合成功率（SR）为 85.19%**；且该结果未出现在仓库当前收录的 RoboDojo 官方榜单快照（2026-12-28 UTC），其离线 rollout 迭代与指令关键词路由与 RoboDojo 2026-12-29 Agent Track 第 3、4 节规则存在明显差异。 |

## 一手来源与交叉映射

- [RUHL 官方项目页归档](../sites/ruhl-project.md)（<https://xwzhang221.github.io/RUHL/>）
- [RUHL 官方源码仓库归档](../repos/ruhl.md)（<https://github.com/xwzhang221/RUHL>）
- [RUHL Wiki 实体页](../../wiki/entities/ruhl.md)
- [Beating Neural Nets with Code（Jiayi Weng 启发式学习）](../../wiki/entities/beating-neural-nets-with-code.md)
- [RoboDojo Agent 赛道规则与榜单（2026-12-29 核查）](../sites/robodojo-agent-track-rule-2026-12-29.md)
