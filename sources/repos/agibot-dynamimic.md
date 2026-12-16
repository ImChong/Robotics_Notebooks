# AgiBot DynaMimic 官方实现与数据

- **官方仓库：** [AgibotTech/Dynamimic](https://github.com/AgibotTech/Dynamimic)，代码 Apache-2.0。
- **核对版本：** [635a38501fbf0ee56e60ded9a1ee4f780cbbfa11](https://github.com/AgibotTech/Dynamimic/tree/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11)，2026-12-15 提交；数据单独发布于 [v1.0.0](https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0)。
- **资产：** [发布文件清单](https://github.com/AgibotTech/Dynamimic/releases/expanded_assets/v1.0.0)列出三个归档和 SHA-256 清单。29 自由度 A3、50 Hz，LAFAN 60 条、Parkour 22 条、GRAIL 9,736 条。其中 Parkour 配套地形图集，GRAIL 配套地形库。仅核实文件存在，未下载全量数据。
- **训练与评估入口：** [README](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/README.md)记录 `supermimic/train.sh`；[scripts/eval.py](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/scripts/eval.py)读取同训练快照的本地 actor 与世界模型；[evaluation.py](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/supermimic/src/supermimic/evaluation.py)执行跟踪与七步 MSE，输出汇总及逐轨迹结果。只提供 actor 也可做跟踪评估。
- **独立预测评估：** [scripts/eval_sonic_wm_error.py](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/scripts/eval_sonic_wm_error.py)复用 SONIC 动作窗口；自行采集需另外提供 A3 SONIC 代码包和检查点。[Subject 5 说明](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/docs/lafan_subject5.md)另列五种子、留出人物七步预测，不等同论文表 S4。
- **复现边界：** 官方 README 明确未提供预训练权重。此次是静态核对，没有安装依赖、训练、推理或操作机器人。
