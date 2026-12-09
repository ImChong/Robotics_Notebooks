# RoboSimReady: Can Coding Agents Construct Simulation from Real Observation for Robot Interaction?

- **类型：** paper
- **作者：** Bingxuan Li、Siqi Song、Rui Yang、Jiarui Yao、Yizhuo Wu、Hanyang Chen、Chenyu Wan、Ziwen Chen、Mingru Zhu、Chinar Deshpande、Nan Huang、Yifan Shen、Huan Zhang、Tong Zhang。
- **机构：** 伊利诺伊大学厄巴纳-香槟分校（UIUC）。
- **版本：** arXiv:2612.00957v1，2026-12-01。
- **原文：** [摘要](https://arxiv.org/abs/2612.00957v1) · [HTML 全文](https://arxiv.org/html/2612.00957v1) · [PDF](https://arxiv.org/pdf/2612.00957v1)
- **项目：** [官方项目页](https://robosimready.github.io/)
- **代码：** [公开仓库固定提交](https://github.com/RoboSimReady/code/tree/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f)
- **数据：** 仓库公布 [benchmark](https://huggingface.co/datasets/RoboSimReady/benchmark) 与 [agent-runs](https://huggingface.co/datasets/RoboSimReady/agent-runs) 两个入口。
- **核对范围：** 正文 §1–7、表 2–4、补充材料 A–I（分项结果、数据、交互测试、协议对照、输出约定及跨预算统计）；对照公开代码 CLI、场景评测和数据清单。未下载数据包或启动仿真。
- **通读：** 已完成

## 核对记录

| 原文定位 | 内容 | 对 wiki 的映射 |
|---|---|---|
| §3–4、附录 D–F | 资产交付包含几何、物理、关节与对象清单；评测明确拆分静置与跌落、抓取/关节交互、示范重放和视觉几何。协议使用已知正常资产及定向损坏对照。 | 核心机制和复验 |
| §5 表 2、表 4、附录 I | 45 分钟设置中，最佳的 43/100 来自 MuJoCo；Isaac Sim 对应 42/100。单列私有项上的 GPT-6 Astra 不能替代主表全项比较。 | 实验边界 |
| §6–7、附录 H | 脚本规划与辅助初始位姿控制了部分操作变量，示范是开环重放；论文并未用这套分数验证训练后策略在真机上的收益。 | 局限与风险 |
| 官方源码 | CLI 从清单解析轨道、从运行元数据或入口资产识别模拟器；场景评测验证冻结协议、选择引擎适配器并对失败和可测分支分别出具报告。 | 公开代码运行时序 |
