# HERON-WorldRUA：官方榜单及配套适配器

- **核对日期：** 2026-12-17。
- **仓库入口：** [Noetix-Robotics/HERON-WorldRUA](https://github.com/Noetix-Robotics/HERON-WorldRUA)；GitHub 页面显示空仓，仓库元数据 size 为 0，未取得可查提交或许可证。
- **一手评测：** [RoboDojo 官方榜单](https://robodojo-benchmark.com/leaderboard?bench=sim) 2026-12-15 的 Agent Track 更新署名 SCALABOT；官网原始前端数据将榜单名映射到 InnerLoop，均值 85.87 score／82.81% success rate，排除 Open。不是说用户给的仓库已经包含源码。
- **可查适配器：** [XPolicyLab PR #273](https://github.com/XPolicyLab/XPolicyLab/pull/273) 仍待合并；[InnerLoop v1.5 公开提交](https://github.com/Akina2001/XPolicyLab/tree/fbaf8671551506010f1ded4585237f88f589273a/policy/InnerLoop)。不推定此提交等于官方评测的二进制与配置快照。
- **核对范围：** 官方榜单及发布数据，公开适配器的 README、Agent Track 披露、`model.py`、`deploy.py` 与 `deploy.yml`。无模型权重，未申请 API 密钥或运行评测。
- **通读：** 已完成
- **节点：** [HERON-WorldRUA](../../wiki/entities/heron-worldrua.md)。
