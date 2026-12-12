# ETH SIPLAB / VAIC 官方实现

- **类型：** repo
- **仓库：** <https://github.com/eth-siplab/VAIC>
- **固定提交：** [7a4521fd7e3d08a12821269b09162367d50d3007](https://github.com/eth-siplab/VAIC/tree/7a4521fd7e3d08a12821269b09162367d50d3007)
- **许可：** 代码 GPL-3.0；DS_VAIC 和 TotalCapture 视频的作者预估轨迹为 CC BY-NC-ND 4.0；SMPL、SMPL-X、TotalCapture、DIP-IMU 各有许可和注册条件。
- **核对范围：** 静态阅读 README、入口、预处理、人体顶点惯性合成、匹配求解与评估。未安装、未执行、未下载数据集。

## 运行入口与复现边界

- [预处理](https://github.com/eth-siplab/VAIC/blob/7a4521fd7e3d08a12821269b09162367d50d3007/preprocess.py)：TotalCapture 整理 Xsens、真值与作者预估的 SMPL-X，生成 HDF5；`--ds VAIC` 整理 DS_VAIC。公开脚本读取预先生成的视频人体拟合；TotalCapture 预处理还为评估把视觉轨迹与真值对齐。
- [标定入口](https://github.com/eth-siplab/VAIC/blob/7a4521fd7e3d08a12821269b09162367d50d3007/calibrate.py)：`python calibrate.py --ds TC --seq_len 600`，默认 600 帧对应 60 fps 下的 10 秒窗口。跳过排除/无效窗口后，切片构建模型输入，计算并输出 `calibration_results.hdf5`。另有 `--fixed` 和 `--gt_smpl` 实验设置。
- [估计器](https://github.com/eth-siplab/VAIC/blob/7a4521fd7e3d08a12821269b09162367d50d3007/vaic/calibrate.py)：逐点配对的批量 LM 优化、匈牙利分配（或已知位置分支），最后对旋转做 Karcher 均值。
- [评估入口](https://github.com/eth-siplab/VAIC/blob/7a4521fd7e3d08a12821269b09162367d50d3007/evaluate.py)：读结果与数据集真值、汇总五项指标为 `metrics.json`；不同试次聚合口径不要混用。
- **公开范围：** 发布的是论文标定基准的预处理、标定与评估管线；未见一个接收任意 MP4 与传感器日志、自动同步并生成视频人体网格的一键入口。官方 README 的一张 RTX 4090 跑完整 TotalCapture 约 2 小时是整套数据的吞吐口径。
