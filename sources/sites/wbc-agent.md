# WBC-Agent：官方项目页

- **项目主页：** https://wbc-agent.github.io/
- **论文：** https://arxiv.org/abs/2612.32725
- **代码：** https://github.com/sihengz02/WBC-Agent （公开展示仓，无策略实现）
- **核对日期：** 2026-12-24
- **核对范围：** 公开主页从方法、瓶拾取分阶段、能力展示、100 任务类别和样例、评测表、蒸馏、真机视频标签至 BibTeX 全文，资源入口已点查；打开网页图表脚本 bench/scaling.js、method/growth.js 并核对内嵌数据，查看其他网页脚本入口及 method/trajectory.js 标注；没有独立观看所有视频帧或运行真实闭环。
- **通读：** 已完成

官网用地面拾瓶剖面展示探索、程序修正、独立验证、感知接地和执行：先定位是否完整入镜，不全时在后方安全条件满足后退 8 cm；估计双目深度，从地面以上点拟合圆形截面，再按失败条件调用 Grounding DINO 和 SAM ViT-B。手挡住视野时使用关节运动和 effort 估接触，末尾视觉检查拾取。该项目页单独对照在三个物体类型各方法合计 64 个留出试验，已知状态 63/64、感知 57/64；不是论文 Table II 中放瓶任务的 63/64、53/64，不应混表。

技能库在 1,372 agent-hours 累计 188 项（移动 37、全身 59、桌面 33、关节物体 39、长程 20）。WBC-Bench 全量任务数 100，实际 Table I 评测 60×4=240 回合，论文 Table II 单技能每条件 64 回合。真机页面只展示四个单技能及两条长程视频，不提供标准化真机试验列表。官网图表脚本 bench/scaling.js 的五个 checkpoint 分别为 36/72/95/116/161 个成功（各 240），末段标为 13.2 s 而论文 Table I 为 13.0 s/回合，应区分两处口径。method/growth.js 内嵌最终 1372.26 小时的计数数据，method/trajectory.js 注释为固定 seed 92800000 地面拾瓶场景的骨盆与瓶中心高度采样（50 Hz），是公开的可视化数据，不是用于证明真机执行频率或完整轨迹库的代码。网页播放器及 gallery 是展示入口。

- [论文归档](../papers/wbc-agent-arxiv-2612-32725.md)
- [仓库归档](../repos/wbc-agent.md)
- [详情节点](../../wiki/entities/paper-wbc-agent.md)
