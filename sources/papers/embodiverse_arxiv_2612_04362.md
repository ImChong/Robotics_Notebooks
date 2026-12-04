# EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.04362v1) · [HTML](https://arxiv.org/html/2612.04362v1) · [PDF](https://arxiv.org/pdf/2612.04362v1)（44 页，2026-12-02 提交，12-03 arXiv Robotics 公告）。
- **作者与机构：** Chengyang Li、Bai Xu、Chi Su、Anqi Li 等，MirroS、NVIDIA、Allen Institute for AI、UC Berkeley 等联合。
- **项目：** [官方主页](https://embodiverse.github.io/) · [评测客户端固定版本 0eff261](https://github.com/MirroS-Lab/EmbodiVerse/tree/0eff261ccf58940190c3095da67f7d80d0ef7323) · [任务数据固定版本 26f5ecc](https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/tree/26f5ecc5ec499dcbe188c11df22d9025b9121d10)。
- **核对日期与范围：** 2026-12-04；论文正文 §1–8、附录 A–C。图 6 对应名义 100 项，图 7 对应 12 项受扰子集；附录 B 对照终止条件、工具接口和资源口径。
- **通读：** 已完成
- **代码验证：** 固定版本的 SDK 抽象了远程评测与本地会话。读 `embodiverse_client/runner.py`、`client.py`、`session.py`。在 CPU 上执行上游客户端单元测试，13 项全通过；使用模拟响应或本地 HTTP 测试端，没有提交官方评测，没有载入 Isaac Sim 或运行真实机器人。
- **许可与数据边界：** SDK 的根目录许可证仅覆盖 MirroS EmbodiVerse 的研究、基准及评估场景；任务包资产遵循各自 manifest 与分发条款，不按通用开源或商用许可理解。HF 元数据不要求申请。
- **公开分片口径：** [v1.0.0 发布说明](https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/tree/v1.0.0)称 100 个 L1 任务；[固定版本变更记录](https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/blob/26f5ecc5ec499dcbe188c11df22d9025b9121d10/CHANGELOG.md)说明 12/04 暂撤 E003-T302 与 E092-T302。固定版本数据 API 列表实数为 98 个 `tasks/*.tar.gz`，未逐个下载验证。
