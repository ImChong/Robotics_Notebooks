# MorphMPC: Morphology-Aware Dexterity Transfer Across Embodiments via Differentiable Contact Model Predictive Control

- **类型：** paper（arXiv 预印本）
- **链接：** <https://arxiv.org/abs/2612.07741v1>
- **PDF：** <https://arxiv.org/pdf/2612.07741v1>
- **作者：** Chenchang Li、Wanxin Jin、Haoyong Yu
- **机构：** 新加坡国立大学、亚利桑那州立大学
- **日期：** 2026-12-04（首次提交）
- **核对范围：** v1 第 I–X 节；重点核对接触模型、双层求解、仿真表 I–III、实体评估表 IV 与限制。
- **通读：** 已完成
- **开放边界：** 未发现可核实的作者项目页、公开实现或任务产物，评测中的 SPIDER 与 OmniRetarget 是对照而非 MorphMPC 实现。
- **Wiki：** [MorphMPC](../../wiki/entities/paper-morphmpc.md)

方法把人体演示拆成物体运动参考和物体坐标系的指尖接触目标，以短闭环评估比较接触映射，再用同一接触隐式 MPC 重规划。真机表 IV：33/40（82.5%）对 19/40（47.5%），每种方法 4 个物体、2 个有效指配置、每组合 5 次；0.39–0.66 秒是单次求解均值范围，不含通信与机械执行，不能当控制周期。
