# LLM-STL Quadruped（arXiv:2609.07111）

> 来源归档（ingest）

- **标题：** 从大模型生成的形式化规约到四足运动策略学习
- **英文标题：** From LLM-Generated Specifications to Learned Quadruped Locomotion
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.07111>
- **PDF：** <https://arxiv.org/pdf/2609.07111>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) LLM 生成参数化 STL

- 自然语言任务转为时序逻辑规约。
- **对 wiki 的映射：** [../../wiki/entities/paper-llm-stl-quadruped-locomotion.md](../../wiki/entities/paper-llm-stl-quadruped-locomotion.md)

### 2) 专家轨迹定参

- 初始化 STL 参数可行域。
- **对 wiki 的映射：** [../../wiki/entities/paper-llm-stl-quadruped-locomotion.md](../../wiki/entities/paper-llm-stl-quadruped-locomotion.md)

### 3) STL 鲁棒度作 PPO 奖励

- 可微/平滑奖励塑形。
- **对 wiki 的映射：** [../../wiki/entities/paper-llm-stl-quadruped-locomotion.md](../../wiki/entities/paper-llm-stl-quadruped-locomotion.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 固定原文核对

- **原文版本：** <https://arxiv.org/pdf/2609.07111v1>（7 页）
- **核对范围：** 全文 §I–V、三组评估表、奖励结构与时域消融。
- **通读：** 已完成

表 I 的速度级别每档 20 个 rollout；无步态指定的人工启发式在 2.0 m/s 存活 100% 但跟踪成功仅 5%，故「机器人没倒」不等于成功达到命令速度。

边界：哪个 LLM 生成的规格更强取决于 GA 或 MG 任务设定；不得把受控速度扫点的仿真证据当任意真实地形表现。
