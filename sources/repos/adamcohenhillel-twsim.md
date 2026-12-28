# twsim 超声脑感知可重放仿真

- **代码：** [adamcohenhillel/ultrasound-brain-sensing-simulator](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator)，[固定提交 4498679bc63220e4e4fc4b6b59bc8586e99b3bec](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/tree/4498679bc63220e4e4fc4b6b59bc8586e99b3bec)，pyproject.toml v0.1.0。
- **论文：** [arXiv 2612.37103](https://arxiv.org/abs/2612.37103)，[归档](../papers/twsim-ultrasound-brain-sensing-arxiv-2612-37103.md)。
- **核对范围：** README、DATA.md、LICENSE、CITATION.cff、pyproject.toml、docs/{propagation,results,shear}.md、examples/temple_replay.py、src/twsim/{receiver,detection,isolation,detection_stats}.py，原始 unittest 与结果 CSV/H1 数值文件。
- **许可证：** 原创软件 MIT；H1 派生自 [Zenodo CT](https://doi.org/10.5281/zenodo.3374839)（CC BY 4.0），H2–20 [SynthRAD2023](https://doi.org/10.5281/zenodo.7260705) CC BY-NC 4.0。软件许可证不涵盖第三方数据权利；原始影像不随仓库发布。

## 源码入口

- [temple_replay.py](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/examples/temple_replay.py)：simulate() 加载 NPZ、iso.calibration() 采集独立记录、iso.design()/pack() 固定接收权重；每速度/种子调 receiver.dynamics() 与 iso.replay()，内部 detection.sweep() 波束形成前量化；compare() 调 detection_stats.samples()/curves()/detect()；verify() 对照 CSV 140 项。
- [传播文档](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/docs/propagation.md)：新几何、脉冲需重新求解；需外部 k-Wave C++ 和 CT，仓库不附，成本高于 CPU 回放。
- [结果表](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/docs/results.md) 与 [平板模型](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/docs/shear.md) 区分内部控制、完整接收器和固定模拟几何统计。

## 本次运行核验

Python NumPy 2.3.5、SciPy 1.17.0，PYTHONPATH=src python -m unittest discover -s tests：15/15 通过。完整 H1 回放覆盖 140 项，最大绝对率差 0.01171875（48/4096）超源码容差 1/4096，verify() 退出非零；运动上涨基线/校准分别 69.702%/2.441%，方向复现但数值未通过严格回归。随后按作者固定 NumPy 2.2.6、SciPy 1.15.3、threadpoolctl 3.6.0 在本地 x86_64 Python 3.12 再跑，140 项最大误差仍为 0.01171875，严格校验未通过；不能归因于依赖小版本，差异来源未定。以官方固定依赖重新计算已保存的平板分数（shear_check.py 与 plate_controls.py 均退出 0），重现选定重复几何校准后的 0.03%/1.13% 假警及反向的 14.92%/5.73%。独立用 Python CSV 对 20 个模型等权复算上升运动假警与稳态翻倍检测的全部 8 个均值，吻合论文图 5。以上是统计表再计算，不是重新求解平板。未执行新 CT 全波求解或人体实验。

对 wiki 的映射：[twsim](../../wiki/entities/paper-twsim-ultrasound-brain-sensing.md)。
