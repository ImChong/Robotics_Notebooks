# Leveraging Synthetic Data for Enhancing Egocentric Hand-Object Interaction Detection

- **类型：** IJCV 正式论文与作者发布材料
- **论文：** [IJCV 134, 279（2026-05-20，开放获取）](https://link.springer.com/article/10.1007/s11263-026-02838-8) · [arXiv:2603.29733v1 全文](https://arxiv.org/html/2603.29733v1)
- **作者：** Rosario Leonardi、Antonino Furnari、Francesco Ragusa、Giovanni Maria Farinella（University of Catania / Next Vision）
- **项目：** [HOI-Synth](https://github.com/fpv-iplab/HOI-Synth/blob/d5c46a94f121b8a6c2f08f6de63159bef74adb16/README.md) · [作者项目页](https://fpv-iplab.github.io/HOI-Synth/)
- **代码快照：** [baseline-code d5c46a9](https://github.com/fpv-iplab/HOI-Synth/blob/d5c46a94f121b8a6c2f08f6de63159bef74adb16/train_net.py)；[data_generation_pipeline b2195a4](https://github.com/fpv-iplab/HOI-Synth/blob/b2195a4fa695a8cf7f127cf791cabcdd085c8481/Assets/Scenes/main.unity)
- **核对范围：** IJCV 正式版与 arXiv v1 §1–6、主要表图及局限；官方生成器与基线 README、Unity 场景到帧捕获调度、Detectron2 训练与评测入口静态核对。未下载外部资产或运行。
- **通读：** 已完成

## 一手材料核对

- §3.1 生成独立单帧而不保证视频时序。Unity 场景注册环境与人物随机化；[`SceneManager`](https://github.com/fpv-iplab/HOI-Synth/blob/b2195a4fa695a8cf7f127cf791cabcdd085c8481/Assets/Scripts/Controllers/SceneManager.cs#L77) 等待就绪并报告手–物实例关系，[`CustomScenario`](https://github.com/fpv-iplab/HOI-Synth/blob/b2195a4fa695a8cf7f127cf791cabcdd085c8481/Assets/Scripts/Scenario/CustomScenario.cs#L105) 调度摄像机捕获。
- 基线 `train_net.py` 注册数据集并调用 `DAHOSTrainer`；训练有真实弱增强伪标签与 Student 更新。论文 §4.1.2 的推理效率针对 Student 描述，但 [`eval_net.py`](https://github.com/fpv-iplab/HOI-Synth/blob/d5c46a94f121b8a6c2f08f6de63159bef74adb16/eval_net.py#L48) 本提交实际调用 `DAHOSTrainer.test` 的模型是 Teacher。此差异需要在复现报告中显式记录。
- 表 2 的分项须取同一方法行。例如 VISOR 10% SSDA 的 Overall 44.22，而 H+Contact 是 46.83，不是 52.25（后者属 Synthetic+Real）。表 6 的 ENIGMA-51 10% SSDA 最佳 57.08 是域外合成，域内为 56.69；两者都比相同标注比例 Real-Only 45.39 高。
- 论文许可证 CC BY 4.0 不等于生成器与基线的项目许可。生成器和主仓 README 给出 CC BY-NC 4.0；HM3D、DexGraspNet、Unity 与外部依赖需按各自条款。

## 对 wiki 的映射

- [HOI-Synth 论文节点](../../wiki/entities/paper-sa-ego-025-leveraging-synthetic-data-for-enhancing-egocentr.md)
