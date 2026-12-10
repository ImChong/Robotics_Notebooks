# ausbxuse/Humanoid-Everyday

- **URL：** <https://github.com/ausbxuse/Humanoid-Everyday>
- **遥操采集仓：** <https://github.com/USC-GVL/Humanoid-Teleop>
- **数据集：** <https://huggingface.co/datasets/USC-GVL/humanoid-everyday>
- **通读：** 已完成
- **核对范围：** 通读 `ausbxuse/Humanoid-Everyday@7c427fdb` 的 `README.md`、`humanoid_everyday/core.py`（`Dataloader` / `Episode` 懒加载、`lzma` 深度解压、`.pcd` 点云读取）、`humanoid_everyday/test.py` 与 `scripts/he2lerobot.py`（`HE2LeRobotConverter` 转换管线）；另核对 `USC-GVL/Humanoid-Teleop@28d38d6c` 遥操入口存在。

## 一句话说明

Humanoid Everyday 官方 Python Dataloader 与 LeRobot v2.1 格式转换脚本。

## Humanoid Everyday 的运行入口核对

- **提交及入口：** [`ausbxuse/Humanoid-Everyday@7c427fdb`](https://github.com/ausbxuse/Humanoid-Everyday/tree/7c427fdb01a919dfd1b0697353e41b689a0f7e26) · [`README.md`](https://github.com/ausbxuse/Humanoid-Everyday/blob/7c427fdb01a919dfd1b0697353e41b689a0f7e26/README.md)、[`humanoid_everyday/core.py`](https://github.com/ausbxuse/Humanoid-Everyday/blob/7c427fdb01a919dfd1b0697353e41b689a0f7e26/humanoid_everyday/core.py)、[`scripts/he2lerobot.py`](https://github.com/ausbxuse/Humanoid-Everyday/blob/7c427fdb01a919dfd1b0697353e41b689a0f7e26/scripts/he2lerobot.py)
- **核对结果：** `Dataloader(task_zip_path)` 解压任务压缩包并索引各 episode 的 `data.json`，按需解码 480×640 RGB、LZMA 深度与 PCD 点云；`scripts/he2lerobot.py` 提供 `HE2LeRobotConverter` 将解压目录转为 LeRobot 数据集。
- **对应条目：** [Humanoid Everyday](../../wiki/entities/humanoid-everyday-dataset.md)
