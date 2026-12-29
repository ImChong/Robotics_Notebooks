# RoboDojo Agent 赛道规则与榜单（2026-12-29 核查）

- **类型：** 官方评测规则、动态榜单
- **规则：** <https://robodojo-benchmark.com/leaderboard/agent-rule>
- **榜单：** <https://robodojo-benchmark.com/leaderboard>（仿真 Agent 筛选；Separate / Mixed）
- **协议：** <https://robodojo-benchmark.com/leaderboard/protocol?lang=en>
- **任务说明：** <https://robodojo-benchmark.com/leaderboard/detail-description>
- **官方示范：** <https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data>
- **论文：** <https://arxiv.org/abs/2607.04434>
- **代码：** <https://github.com/RoboDojo-Benchmark/RoboDojo>
- **核对日期：** 2026-12-29；榜单数据时间戳 2026-12-28 UTC（前端显示 2026.12.28）
- **核对范围：** 用户给出的单独规则、榜单与 Protocol 地址都返回网站 React SPA HTML；继续读取其官方公开 JS 入口 `/assets/index-DuaZS3kW.js`（SHA256 `0037bc23554655029e26fa73bb3da94d8be661171fd4433474f35816f6b6760d`），读取英文 Agent Track Rule 全部九节、评测公正性协议英文/中文相应条款、榜单数据与筛选/聚合函数及更新公告。未逐条审计榜单各提交源码/评测轨迹、未运行评测。
- **通读：** 已完成

## 九节规则要点（以官方英文版为准）

| 章节 | 核心约束 |
|---|---|
| 1 任务定义 | 外部提供的任务专属自然语言仅限官方 Detail Description（含随机变体）；它明示的评分与终止条件可用，未公开的 checker 实现、几何容差、奖励细节不可用于 prompt。 |
| 2 允许输入 | 整个系统（包括工具、子代理、记忆、检索、外部服务）受同一限制；允许官方观测、通用工具、官方示范。评测前可用官方示范训练/微调通用 VLA，需披露数据版本、训练方法及冻结 checkpoint。仅在当回合正式开始之后可自主从允许的输入及官方示范生成当回合摘要、计划、工具编排；禁止直接检索/重放示范动作，禁止预先制作任务特定摘要/流程/技能，即便自动生成也不行。 |
| 3 不得基于布局 rollout 迭代 | 所有赛道不得用 RoboDojo 布局本地/官方 rollout 的奖励、失败、轨迹等做 RL、调参、模型选择或修改 harness；聚合多个任务反馈也不豁免；固定系统可复现，允许单回合正常闭环调整，但每个 episode 必须从同一冻结系统与全新局部记忆开始，并发回合也不可相互影响。 |
| 4 通用组件 | 冻结通用技能库、VLA/VLM、harness 可跨任务复用；任务 ID 可以选择官方任务描述及允许的示范，不能选择预写动作程序、策略/checkpoint、工作流或缓存解；换一种文本/向量/代码表示也不豁免。 |
| 5 开发及评测日志 | 最终提交关联的版本、演化历史、数据、实验与执行结果需公开；不能含隐藏真值或供其他回合指导决策。 |
| 6 观测与执行边界 | 标准观测可含图像、本体状态、相机内外参及动作反馈；禁止使用隐藏物体/评估器状态、特权 API、自行重置、扩充 action budget、伪造成功或人为任务指导；官方动作正常消耗步数。 |
| 7 提交披露 | 默认并发 3×8×1，Agent 只需 1 个评测 seed；提交可调用 API、固定模型/工具/代码/配置、操作流程、日志和复现依赖；第三方闭源基础模型 API 允许但须披露服务商、模型 ID、固定版本及推理参数，无固定版本时须记录与说明一致性；自己的训练/微调产物、harness、提示词、日志不豁免。 |
| 8 上榜与认证 | 委员会可以标星、说明具体偏离、另行展示或拒绝认定合规。 |
| 9 版本更新 | 规则持续更新，委员会可更新已发布条目的合规状态及标记。 |

官方协议补充：所有赛道累积实际运行时间超过 3 天可拒绝继续评测；上榜后有 3 天补齐公开材料的期限，审核完成前为 Pending Verification（并非必须先公开才显示、也不是 3 天内必然审核完成）。原论文 7 月规则为一般仿真三 seed、真机三本体；当前 Agent 规则单 seed 是时间及经济成本例外。2026-11-14 前已排队但不合规的 Agent 仍可被评测并标星；入队不自动锁定旧规则。

## 榜单快照

官网前端把模型分为 Agent、Agent + VLA、Agent + WAM、VLA/WAM/IL 等；看实际动作来源，VLM 仅预测阶段、最终动作由端到端模型真正生成的属于 VLM + 端到端，而非 Agent。Agent 四维平均：Generalization（标准及随机子集的均值，或官方直接给出的维度值）、Precision、Long-Horizon、Memory 等权，不含 Open。Score 为过程分，SR 为二元完成率，二者分别聚合。

- Separate 模式为 RoboDojo-Agent，被标星的结果不计入合规组；Mixed 模式 RoboDojo-Agent* 则混排标星项，星号及偏离说明保留。
- 2026-12-27 公告新增 Galbot-RUA（不标星，四维 Score 96.73 / SR 95.65%）及 SimplEvo*（68.12 / 61.71%）；前端 `bn` 对四维实际重算，`pa` 默认按 Score 降序，`Ee` 按官方审计对象判星。以当前列表为准，不将不标星等价于自己独立确认认证、完整产物或真机表现。
- SOLVE*（79.50 / 74.96%）仍标星，SOLVE-Base（74.78 / 69.52%）独立列示。它们是官网四维仿真条目，不可直接与论文全五维表或真机表比较。

CPU 独立复核：使用公开 JS 内四维数值与同一二位小数舍入规则，Galbot-RUA、SimplEvo、SOLVE、SOLVE-Base 共 4 条 Score/SR 对照断言通过；官方 Hugging Face data API 返回 HTTP 200（5 个顶层目录，含原版、三种 LeRobot 导出及真机数据），未下载数据或权重。

对应节点：[RoboDojo](../../wiki/entities/robodojo.md)。
