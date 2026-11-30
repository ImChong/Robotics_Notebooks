# Outracing champion Gran Turismo drivers with deep reinforcement learning（Nature 2022 / GT Sophy）

> 论文来源归档（ingest）

- **标题：** Outracing champion Gran Turismo drivers with deep reinforcement learning
- **缩写：** GT Sophy
- **类型：** paper / autonomous-car-racing / reinforcement-learning / qr-sac / multi-agent / sony
- **作者：** Peter R. Wurman、Samuel Barrett、Kenta Kawamoto、James MacGlashan、Kaushik Subramanian、Thomas J. Walsh、Roberto Capobianco 等
- **机构：** Sony AI、Polyphony Digital、Sony Interactive Entertainment
- **期刊：** *Nature*，Vol. 602, pp. 223–228，2022-02-09
- **DOI：** <https://doi.org/10.1038/s41586-021-04357-7>
- **项目演示页：** <https://sonyai.github.io/gt_sophy_public>
- **原文 PDF：** <https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf>
- **代码：** **未开源可执行源码与商用仿真接口**；GT Sport / GT7 未开放 Agent API，仅在论文 Supplementary Information 公开算法伪代码与超参数清单。
- **核对范围：** 全文通读（主正文、Methods、Extended Data 与 Supplementary Information 完整超参数列表，含 21 台 PlayStation 分布式采样架构与 QR-SAC 细节）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** Sony AI 与 Polyphony Digital 提出基于 **Quantile Regression SAC（QR-SAC）** 的超越人类世界冠军驾驶智能体 GT Sophy，在 21 台真机 PlayStation 并发采样与多场景赛道推进+竞技礼仪奖励塑形下，在 4v4 完整多车对抗正赛与排位赛双双击败顶尖《Gran Turismo Sport》人类选手。

---

## 开源与复现核查（步骤 2.5）

- **代码可用性：** 训练集群源码及 PlayStation GT 接口为 Sony / Polyphony Digital 专有系统，**未开源**。项目公开站（<https://sonyai.github.io/gt_sophy_public>）提供比赛回放视频；算法详情完整见论文 Methods 与 Supplementary。

## 核心摘录（来自论文全文与 Supplementary）

### 1. 分布式真实游戏主机训练与 QR-SAC 算法规格

- **物理引擎真实并发：** 未自建简化模拟器，而是通过专用网络总线并行连接 **21 台 PlayStation 4/Pro（及后续 PS5）**，每台可同时运行多达 20 辆自主可控车辆的真实 60 fps 物理引擎。
- **策略执行频率：** 每 **6 帧**（\(0.1\,\text{s}\)）决策一次，对应 **`10 Hz`** 控制指令输出（转向角与组合油门/刹车）。
- **Quantile Regression SAC（QR-SAC）：**
  - 分布式批评家学习未来回报分布而非单一期望，输出 **32 个分位数**（Huber quantile regression loss）；
  - **n-step return：** `n = 7`；折扣因子 **`gamma = 0.9896`**；熵正则系数固定 **`alpha = 0.01`**；
  - 网络结构：4 层全连接隐藏层，每层 **2048 个 ReLU 单元**，施加 **0.1 dropout**，在海量多车场景中兼具高容量与强泛化。

### 2. 多场景经验分布与“速度—策略—体育道德”三维均衡

- **状态表征（特权几何+速度特征）：** 车辆本体系速度/加速度/角速度/侧滑状态 + 赛道边界/中心线多前瞻采样点（3D course points）+ 目标后视镜/周边竞争车辆相对位置、速度及可超车空间。
- **体育精神（Sportsmanship）奖励设计：** 若只给“赛道进度最快 + 超越对手”奖励，RL 会学会暴力顶撞对手或恶意阻挡（blocking）。团队精心构造基于物理冲量方向、追尾责任与留车宽（racing room）的多项碰撞惩罚，同时训练“纯净单圈时间测试场景 + 起步混战场景 + 贴身尾流跟车超车场景”，实现“极限贴墙切弯但不犯规挤人”。

### 3. 三大赛道（Maggiore / Sarthe / Tokyo）官方人类对决结果

- **2021 年 10 月正式对战四位 GT 世界冠军级别人类选手（含 Takahashi、Gallo 等）：** 在三条复杂度截然不同的赛道（高速技术弯 **Autodrome Lago Maggiore**、超长直道与减振 chicane **Circuit de la Sarthe**、狭窄城市街道零容错护墙 **Tokyo Expressway**）与三类完全不同车型下，GT Sophy 在单圈计时赛全数刷出更快单圈，并在 4v4 满网格正赛积分赛（104:52 等大幅领先）压倒性获胜，甚至迫使顶尖车手开始模仿 GT Sophy 更早、更深的入弯重心转移与晚刹车切线路线。

## 对 wiki 的映射

- 实体页：[GT Sophy（Nature 2022）](../../wiki/entities/paper-gt-sophy.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 5
