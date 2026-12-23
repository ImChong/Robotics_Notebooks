# ZDTaichu5.1-RUA-RL 官方数据卡

- **类型：** dataset
- **发布方：** TaichuAI
- **链接：** <https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL>
- **镜像：** <https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL>
- **固定 HF 版本：** f76ce00bcd8a1ae36d8cd215abc1252cdb58188c
- **核对范围：** 全文数据卡、公开文件树、metadata/stats.json、下载四个 Parquet 文件，实际文件大小与 SHA-256 均匹配发布 manifest；首次核对未独立解码行数，另核对 ModelScope 发布页身份；核对在线训练入口中的 DATA_ROOT 用法，不宣称独立 rollout。
- **通读：** 已完成
- **入库日期：** 2026-12-22

LIBERO 6711 train/80 validation；RoboTwin 5000 train/100 validation；共 11,891 个 reset 起点。字段标识任务、seed、初始 prompt、规则奖励配置；没有预录制动作轨迹，需仿真器生成经验。CC BY-NC 4.0，仍受上游基准许可约束。

2026-12-23 复核 HF API，数据公开且无需申请。固定版本的 [LICENSE](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL/blob/f76ce00bcd8a1ae36d8cd215abc1252cdb58188c/LICENSE) 声明 CC BY-NC 4.0，并列出LIBERO（MIT）与 RoboTwin 2.0（MIT / Apache-2.0）。 复核使用 PyArrow 读取四份 Parquet 元数据，行数分别为 6,711、80、5,000、100。
