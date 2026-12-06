# NavGPT-3: Harnessing Context in a Hierarchical Navigation Runtime

- **类型：** 论文
- **作者：** Gengze Zhou 等
- **机构：** 阿德莱德大学澳大利亚机器学习研究所；Metacognition；澳大利亚国立大学；Roblox；北京大学；上海交通大学；北卡罗来纳大学教堂山分校；新南威尔士大学
- **论文：** <https://arxiv.org/abs/2610.10787v2>（v1：2026-10-07；v2：2026-10-12）
- **项目页：** <https://metacognitionai.github.io/NavGPT3/>
- **代码：** <https://github.com/metacognitionai/NavGPT-3>
- **入库日期：** 2026-10-29

- **全文：** [HTML](https://arxiv.org/html/2610.10787v2) · [PDF](https://arxiv.org/pdf/2610.10787v2)
- **核对范围：** arXiv v2 HTML 全文（§1–5、表 3/5/6/9/10、图 2/9 与附录 A–E）；核对项目页与官方代码发布范围。
- **通读：** 已完成

## 摘要要点

- 用具备线程、上下文、工具和权限的运行时协调语言模型推理、动作执行与监控；中断和控制权切换用于响应事件。
- NavGPT VLA 使用 19.28M 样本训练，并按场景变化分配视觉 token。8B 单模型在 R2R-CE / RxR-CE Val-Unseen 的 SR 为 76.94% / 82.39%。
- 完整系统分别达到 81.51% / 90.43% SR；后者的人类参照采用离散导航，设置与 RxR-CE 不同。
- 论文报告动作策略单步 0.5–1 秒，相对语言模型决策 3–19 秒；这不是底层电机控制周期。

- §4.4 中每 16 步复核使该子集 SR 由 77% 升至 83%，同时每回合 token 从 179.2k 升至 2319.5k；不能当作完整 Val-Unseen 的结果。
- §4.8 在 Go2 上对照串行/重叠与排队/优先保护。组合配置的路线修正 SR 为 83.3%，停止 p95 为 180 ms，仍有 1/30 次试验收到过期指令。

**对 wiki 的映射：** [NavGPT-3 实体页](../../wiki/entities/paper-navgpt-3.md)。

## 开放状态

截至 2026-12-06，项目页与 [官方仓库](../repos/navgpt-3.md) 提供 VLA 推理、harness、仿真评测和 4B / 8B 权重；Unitree 的 ZEOS 部署代码仍列为待发布。详见 [项目页归档](../sites/navgpt-3.md)。
