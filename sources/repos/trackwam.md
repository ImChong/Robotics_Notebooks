# TrackWAM 官方代码：Starter v1 inference & ForkTrack-Bench

- **类型：** repo
- **代码：** <https://github.com/Zeying-Gong/TrackWAM>
- **固定版本：** [20ab9b18a65ee570d57d62dff277451b0b074ac1](https://github.com/Zeying-Gong/TrackWAM/tree/20ab9b18a65ee570d57d62dff277451b0b074ac1)
- **许可证：** Apache-2.0（LICENSE）
- **项目页：** <https://zeying-gong.github.io/TrackWAM-Web/>
- **论文：** <https://arxiv.org/abs/2611.39292>
- **核对范围：** 固定版本的98个文字/代码文件已获取并核对 Git blob SHA，Python 文件 AST 解析通过；通读双语 README、LICENSE、核心 model/session/weights、demo、HTTP server、评估主入口与共享前缀/解码关键路径；辅助仿真人物、导航网格及审计模块未逐行分析。未下载二进制权重、未运行依赖 PyTorch 的端到端策略。以 AST 提取原始两个纯 NumPy 解码函数做合成航点 CPU 冒烟：0.2m/0.2s 得1m/s，Habitat归一化0.128，目标距离1m时正向降至0.286m/s；仅验证解码数学，不证明模型精度。
- **通读：** 已完成

## 运行路径与边界

- `TrackWAMv1Model.predict_from_features`：4×256×384，目标裁剪256×384；GoalMetaQueryAdapter 3层、16条件slot、16层 rectified flow，7×4，极坐标3维头；论文版不同。
- `TrackWAMv1Session.step`：严格单调时间戳，40特征缓存、四历史时间位点；首帧模板缓存。`decode_velocity_command` 用第2航点 /0.2s；另 `decode_habitat_action` 对仿真单步积分补偿。
- `demo_infer.py`：sample clip八帧、可自定义视频，使用`--mode rgb/uwb`和首帧框。`serve_policy.py`：`/health`,`/reset`,`/act`，动态microbatch支持多session，图像/时间戳/首框/可选UWB；不是Go2 SDK部署包。
- `benchmark/eval_evt_bench.py`：Habitat 外部场景资产及人形；按实际world time采样，0.048/0.025步长补偿。`benchmark/eval_forktrack_bench.py`：Isaac Sim 4.5，20Hz仿真协议，入口拉起外部策略服务，`policy_client.py` 恢复首帧精确像素模板框，BFT `verify_shared_prefix.py`审计同组前缀。第三方场景另备。
- README v1 STT全量1405 RGB77.86%/UWB91.46%，shard0 47 RGB89.36%/UWB100%；完整模型和训练代码待发布。

## 对 wiki 的映射

- [TrackWAM](../../wiki/entities/paper-trackwam.md)
- [论文](../papers/trackwam_arxiv_2611_39292.md) · [项目](../sites/trackwam.md) · [模型](../models/trackwam-v1-baseline.md) · [数据](../datasets/forktrack-bench.md)
