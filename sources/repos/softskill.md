# OpenDriveLab/SoftSkill 官方代码

- **代码：** https://github.com/OpenDriveLab/SoftSkill
- **固定提交：** 9d296ef93d17dd4457c32dc000cf97ac9a406339（2026-12-31 核对）
- **论文：** https://arxiv.org/abs/2612.47051v1
- **项目：** https://opendrivelab.com/SoftSkill
- **数据：** https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset
- **许可：** 原始代码 Apache-2.0，第三方各自许可；VR APK、ManusBridge 为经授权二进制，Manus SDK 不含。OpenPI JAX 子集、Piper ROS 有各自许可证。
- **核对范围：** README/THIRD_PARTY、实际采集及处理入口、inference/client.py、server.py、control.py、rl/server.py、session.py、policy.py、learner.py、robot.py、tasks.py、模型模块与训练入口。13 个相关 Python 源码 AST、7 项 Progress 逻辑断言通过，未跑模型或真机。 
- **通读：** 已完成

## 运行入口与边界

- 采集 `data_collection/collect_vr.py`、`collect_manus.py`：VR/Manus 区分，双视频、CSV、时间戳后处理及 IK；失败帧复用最后解或首个解前为零，需检查 `ik_failures`。`training/train.sh` 训练 π0.5 ；`rl/train_rl_token.sh`、`rl/train_stage_predictor.sh` 顺序训练读出与阶段预测。
- `rl/server.py` 创建 `Frozen` 与 `Run`，单 WebSocket session 锁；GPU backend 约束。Frozen.load_metadata 对任务、prompt、token manifest 和归一化统计一致性做检查，token/VLA/phase 冻结。 `rl/session.py Episode.query` 按 Progress 连续一致预测向前更新，改变 instruction 时重新 encode 而非执行前一提示 chunk；仅关键阶段且 actor ready 使用 residual，EMA 在相位变化时清空。
- `rl/robot.py _control` 检测三路新鲜度和响应过期，contact 10 Hz、其余 30 Hz 是目标动作消耗率；200 Hz 关节发布和限速加速度是不同层级，不是实测控制延迟。输出必须 16×7 有限值；人工 nudge 只用于关键阶段。结束后 `row` 接收实际执行动作/干预，`label` 严格验证长度和 bool；stage 标签提交至 `Online`。未执行 `--execute`（会 home/重置）。
- `rl/tasks.py` 默认 max_action_delta=.04 与论文摘要中的归一化偏差 bound .5 不是同一配置；手势表 README 特别注明替换手后重标定，勿假设与 Table S2 一致。
- HF [数据卡](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset)（revision 4519487d8cb9fe3692de094ebb855103701bfb6a）CC BY 4.0；API 文件名复核 749 CSV：抓取100、翻页93、淘洗150、生日193、握手213，与作者数据卡一致。卡片报告 1498 RGB 视频、338248 行、约7.14 GiB；没有下载全量或训练权重。训练、推理、部署代码已发布；未确认预训练后的官方 SoftSkill 完整策略 checkpoint。
- [论文归档](../papers/softskill_arxiv_2612_47051.md) · [项目页核查](../sites/softskill.md)
