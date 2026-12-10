# Sid2697/EgoProceL-egocentric-procedure-learning

> 来源归档（repo）

- **代码：** <https://github.com/Sid2697/EgoProceL-egocentric-procedure-learning>
- **项目页：** <https://sid2697.github.io/egoprocel/>
- **开放状态：** 已开源 EgoProceL 数据加载器、按步骤 F1/IoU 评测脚本以及 `RepLearn/TCC` 自监督表征与关键步骤定位代码。
- **核对范围：** `datasets/construct_loader.py`、`evaluate/metrics.py`、`RepLearn/TCC/{main.py,procedure_learning.py,losses.py}`。
- **通读：** 已完成

## 核心入口与模块

- 数据与评测：`datasets/construct_loader.py:get_loader()` 加载 CMU-MMAC / EGTEA / MECCANO / EPIC-Tents / PC Assembly / PC Disassembly 标注；`evaluate/metrics.py:procl_eval()` 与 `compute_align_MoF_UoI()` 计算按步骤独立 F1/IoU 评测指标。
- 表征与步骤分割：`RepLearn/TCC/main.py:main()` 结合 `models.py`（ResNet-50 + 3D Conv 嵌入器）与 `losses.py` 训练循环一致性特征，随后由 `procedure_learning.py` 执行聚类/ProCut 步骤切分与排序。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-ego-129-my-view-is-the-best-view-procedure-learning-from.md`](../../wiki/entities/paper-sa-ego-129-my-view-is-the-best-view-procedure-learning-from.md)
