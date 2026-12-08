# LIBERO-PRO

> 来源归档

- **类型：** repo / VLA 泛化评测基准
- **项目页：** <https://zxy-mllab.github.io/LIBERO-PRO-Webpage/>
- **GitHub：** <https://github.com/Zxy-MLlab/LIBERO-PRO>
- **论文：** <https://arxiv.org/abs/2510.03827>
- **入库日期：** 2026-10-03
- **一句话说明：** LIBERO 扩展基准，在对象、初始状态、任务指令和环境变化下检验 VLA 是否依赖记忆训练轨迹与场景。
- **开源状态：** 官方评测代码已公开，许可和运行条件以仓库为准。
- **项目页归档：** [LIBERO-PRO 项目页](../sites/libero-pro-project.md)
- **关联基准：** [LIBERO](./libero-benchmark.md)、[LIBERO-Plus](./libero-plus.md)
- **Wiki：** [LIBERO 基准实体](../../wiki/entities/libero-benchmark.md)

## 资料要点

项目页展示扰动案例与逐任务结果。比较时应对齐 LIBERO 套件、策略 checkpoint 和扰动划分，避免把单项结果当作统一排行榜。

## LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization 的运行入口核对

- **核查日期：** 2026-12-08
- **提交与文件：** [`Zxy-MLlab/LIBERO-PRO@eafdb809`](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) 的 [`perturbation.py`](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/perturbation.py)
- **范围：** 图覆盖仓内可独立核对的扰动模块。完整模型评估需要外部策略运行环境。
- **对应条目：** [LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization](../../wiki/entities/paper-agentic-2510-03827.md)
- 论文：[agentic-2510-03827_arxiv_2510_03827](../papers/agentic-2510-03827_arxiv_2510_03827.md)。
