# OpenDriveLab/FreeTacMan

- **类型：** 官方实现
- **URL：** <https://github.com/OpenDriveLab/FreeTacMan>

## FreeTacMan 的运行入口核对

- **核查日期：** 2026-12-08
- **提交与文件：** [`OpenDriveLab/FreeTacMan@9285740a`](https://github.com/OpenDriveLab/FreeTacMan/tree/9285740a5d33385d3a9cf5ccdb185e3387b547bd) 的 [`data_collection/start_collect.py`](https://github.com/OpenDriveLab/FreeTacMan/blob/9285740a5d33385d3a9cf5ccdb185e3387b547bd/data_collection/start_collect.py)、[`data_collection/marker_to_eep.py`](https://github.com/OpenDriveLab/FreeTacMan/blob/9285740a5d33385d3a9cf5ccdb185e3387b547bd/data_collection/marker_to_eep.py)、[`data_collection/pose_to_joint.py`](https://github.com/OpenDriveLab/FreeTacMan/blob/9285740a5d33385d3a9cf5ccdb185e3387b547bd/data_collection/pose_to_joint.py)、[`policy/act/train.py`](https://github.com/OpenDriveLab/FreeTacMan/blob/9285740a5d33385d3a9cf5ccdb185e3387b547bd/policy/act/train.py)
- **范围：** 官方仓把录制、位姿转换和 ACT 训练拆为独立命令，各步骤通过数据目录衔接。
- **对应条目：** [FreeTacMan](../../wiki/entities/paper-sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect.md)
- 论文：[sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect_arxiv_2506_01941](../papers/sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect_arxiv_2506_01941.md)。
