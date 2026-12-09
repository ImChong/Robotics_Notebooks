# WorldBench 评测代码包

- **类型：** 作者随数据卡发布的评测源码压缩包
- **源码：** [worldbench_eval_code.zip](https://drive.google.com/file/d/1TNHfV-mKiidl1_eFWJyctBOodWJnCajA/view)
- **SHA-256：** `cb48d4458f9c2cb80bde70ca8b8396613dfb85709f855d0413f8583c22cd50a3`
- **核验日期：** 2026-12-09
- **核对范围：** 通读两个 README，静态检查直觉物理入口、分割计分、PerfectPhysics 黏度入口、深度反投影和终端速度拟合。

## 运行入口

`perfectphysics/run_viscosity_pipeline.py` 读取视频文件夹和提示点，按给定内参、标定板和视频几何进入 `viscosity_pipeline.run_pipeline()`。调用 SAM2 跟踪球体，把分割质心反投影为三维轨迹，对轨迹尾段做稳健线性拟合。利用终端速度、球半径及介质密度求黏度，逐条追加到 `parameter_estimations/` 的 CSV。

## 复现边界

`intuitive_physics/run_benchmark.py` 和 `intuitive_physics/get_metrics.py` 含本地路径与提示词配置占位。发布包中的 `get_miou()` 调用 `metrics/dice_loss.py` 的 `vec_back_dice_loss()`，按 Dice 公式计算，输出字段却仍命名 `mIoU`。还原论文前景指标前需核对脚本版本与公式。核查以静态阅读为范围。

- [项目页归档](../sites/worldbench-world-bench-github-io.md)
- [WorldBench 词条](../../wiki/entities/paper-sa-2601-21282-worldbench-disambiguating-physics-for-diagnostic.md)
