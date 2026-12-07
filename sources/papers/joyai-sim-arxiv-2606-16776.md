# JoyAI-Sim: A Simulation-Enabled Interconversion Toolchain for the Embodied Data Pyramid

- **论文：** [arXiv:2606.16776v3](https://arxiv.org/abs/2606.16776v3) · [HTML](https://arxiv.org/html/2606.16776v3) · [PDF](https://arxiv.org/pdf/2606.16776v3)
- **版本：** 2026-06-15 初稿题名 [DataLadder](https://arxiv.org/abs/2606.16776v1)，2026-07-15 修订至 v3，沿用同一 arXiv ID；项目页旧 BibTeX 不另计一篇。
- **团队：** Peidong Liu、Yongce Liu、Songyan Guo 等，京东 Joy Future Academy、JD Technology；通讯 Jiawei Li、Liang Lin。
- **项目资料：** [JoyAI-Sim 项目页核查](../sites/joyai-sim.md)
- **核对范围：** v3 正文 §1–7、附录 A/B、图 1–15 图注及正文说明、表 1–5；重点区分复播一致率、检查点排序、系统吞吐及策略训练消融。
- **通读：** 已完成

## 证据摘记

- §3：书房与客厅整理；双 7 自由度臂与平行夹爪，头部 RGB-D、双腕相机。用统一 DDS 和 30 Hz 轨迹日志对齐动作与复播；目标容器坐标系内核验放置。
- §3–4：双向数据并非 1:1 映射。仿真机器人轨迹可投射到人手空间做自然性筛查；人类视频中的手腕和抓放线索则是机器人仿真运动的先验，不能直接拿来控制机器人。
- §5：场景、具身、任务按 Isaac Lab Arena 组织；京东云侧提供运行、渲染、调度、存储及数据版本管理，报告中的 1→N 扩展设计不等于所有变种均已部署验证。
- §6：约 90% 的结果是 100 条匹配轨迹的放置结果复播一致率。Fig. 10 的 Pearson 0.89 / Spearman 0.78 对应检查点的仿真、真机成功率，不是某条轨迹成功率。Fig. 12 的 95% 是加人审数据后的报告真机成功率，不能归因于单独的人类视频分支。
