# galilai-group/counterfactual-WM

- **类型：** 官方代码仓库
- **代码：** [GitHub 固定提交](https://github.com/galilai-group/counterfactual-WM/tree/5c84bba92b2ff19d41175070a61238fa1396d10d)
- **论文：** [arXiv:2611.24778v1 原文归档](../papers/counterfactual_wm_arxiv_2611_24778.md)
- **演示：** [Hugging Face Space](https://huggingface.co/spaces/galilai-group/cwm_demo)
- **许可：** 仓库主体 MIT；以 THIRD_PARTY_NOTICES 为准分别核对资产和依赖，MAE-B 权重为 CC BY-NC 4.0，DINOv3 权重下载有准入要求。
- **核对日期：** 2026-12-01

## 官方入口

- `WorldModel` 初始化加载冻结视觉编码器、单帧 `HistoryPredictor` 与物理读出头；`encode` 生成当前和后继帧特征，`counterfactual` 对已执行动作和候选批次分别预测并解码，再在读出坐标中搬运残差。
- `cwm/counterfactual.py` 提供数组化的 `residual_transport` 与 `readout_transport`，候选索引 0 为已执行动作。
- `experiments/reproduce.py` 输出各实验组的命令；数据生成、特征编码、事实训练、计分和出图各有独立脚本。官方主环境为 Python 3.11 / CUDA 13 / EGL；PassWater 另用 SoftGym/PyFleX 环境。
- 仓库提供预训练编码器和行为策略的下载入口，论文用的仿真数据与预测器由脚本重新生成。此处核对的是公开文件与调用路径，不代表完成 GPU 复现。
