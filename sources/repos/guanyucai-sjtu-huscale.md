# GuanyuCai-SJTU/Huscale

- **仓库：** [官方 GitHub](https://github.com/GuanyuCai-SJTU/Huscale) · [发布指南](https://github.com/GuanyuCai-SJTU/Huscale/blob/main/docs/release-guide.md)。
- **项目：** [作者项目页](https://guanyucai-sjtu.github.io/huscale-project-page/)。
- **论文：** [arXiv:2611.36260v1](https://arxiv.org/abs/2611.36260v1) · [原文归档](../papers/huscale_arxiv_2611_36260.md)。
- **核查日期：** 2026-12-10。仓库根目录提供 CC BY-NC 4.0 许可文本及第三方通知，第三方组件适用各自条款。

## 已公开与未公开

- 已公开 Viser 校准、六种任务配方、SONIC/IK 组合程序、`model_14490.onnx` 全身跟踪权重、MuJoCo 数据采集、CUDA 批量 IK、渲染和导出。
- README 路线图未勾选跟踪器训练、GPT6 Astra 校准流水线、Isaac Sim 视觉增强、生成数据集、KeypointVLA 架构与训练、真机部署。
- 源码核查覆盖 [collect.py](https://github.com/GuanyuCai-SJTU/Huscale/blob/main/collect.py)、[v2 采集批处理](https://github.com/GuanyuCai-SJTU/Huscale/blob/main/scripts/collect_g1_interactive_task_rollouts_v2.py)和 [v2 单次 rollout](https://github.com/GuanyuCai-SJTU/Huscale/blob/main/run_g1_interactive_task_rollout_v2.sh)。本次不运行 MuJoCo/GPU、权重推理或真机。

## 对 wiki 的映射

- [HuScale 核心方法和采集调用时序](../../wiki/entities/paper-huscale.md)。
