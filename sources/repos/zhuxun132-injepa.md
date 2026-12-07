# zhuxun132/InJepa 官方源码与评测资产

- **固定版本：** [50e0040](https://github.com/zhuxun132/InJepa/tree/50e00404272b6044a50aa0c3e68cb71123ae9838)，MIT 代码；第三方组件和资产按各自条款。
- **已公开：** V-JEPA 训练与 Habitat Clean150 评测代码、任务姿态清单、E12 适配于该评测的模型检查点。仓库中的 `weights/injepa/epoch_0012.pt` 是 Git LFS 指针（声明约 1.63 GB），不内含 MP3D 场景或预训练视觉编码器。
- **权重条款：** [权重说明](https://github.com/zhuxun132/InJepa/blob/50e00404272b6044a50aa0c3e68cb71123ae9838/weights/injepa/README.md)注明受 StreamVLN 和 Matterport3D 访问协议约束，限非商业学术研究；不是 MIT。
- **入口：** `scripts/prepare_evaluation.py` 绑定资产并生成配置；`scripts/evaluate.py --method injepa` 启动 `injepa/scripts/evaluate_vjepa_full.py`，进入闭环 runner 并输出逐任务结果。公开主入口不等同于论文所有编码器变体或 Lite3 部署工程。
- **核对日期：** 2026-12-07。静态核对代码、Clean150 清单和权重指针，未下载大权重或运行 Habitat／真机。
