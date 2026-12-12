# HiLo-WAM（arXiv:2611.05023）

> 来源归档（paper）

- **标题：** HiLo-WAM: Decoupling Long-Horizon Task Evolution and Local Dynamics in World Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.05023>
- **PDF：** <https://arxiv.org/pdf/2611.05023>
- **代码：** <https://github.com/xywang227/HiLo-WAM>
- **入库日期：** 2026-11-05
- **线索来源：** [人能稳稳提起的罐子，换一双机器手怎么提？](../blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)（具身智能小站，2026-11-05）
- **一句话说明：** HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-05）：仓库可达（git ls-remote）。

## 核心摘录（公众号转述，未核验原文表格）

- 用疏密两种画面预测长程双臂操作。作者在仿真里分别改变时间跨度和采样密度，也在真机上验证。
- HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。
- 指标：公众号转述：作者在仿真里分别改变时间跨度和采样密度，也在真机上验证。

## 对 wiki 的映射

- [paper-hilo-wam](../../wiki/entities/paper-hilo-wam.md)
- [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2611.05023v1>
- **核对范围：** 方法、表 1–3、图 8 与 §4.6 真机规则，附录 C 和局限。
- **通读：** 已完成

表 3 的逐步优化为：基线 1114.46 ms、部分去噪 723.65 ms、再联合去噪 619.85 ms、再动态跳步 380.02 ms。§4.6 的 Fourier GR-3 真机另测三项任务，每项 10 次，区分固定时限成功和 0–10 阶段进度。

**边界：** 未来画面仍受底座视频模型的语义能力约束，研究未给出复杂任务显式分解的通用保障。真机 OOD 主要是灯光、桌面背景和杂物变化，不能直接推断跨机器人迁移。
