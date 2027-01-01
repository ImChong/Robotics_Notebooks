# QMimic 官方代码
- **类型：** repo
- **GitHub：** https://github.com/thomasbi1/qmimic
- **版本：** ad691ff2f83618e127ffd8a29642bf62548f1d66（2027-01-01核对）
- **许可：** Apache-2.0（第三方组件及 BONES-SEED、LAFAN1 各有独立许可；不能随意再分发）
- **论文：** https://arxiv.org/abs/2612.49114
- **核对范围：** README 全文、实际入口 train.py、evaluate.py、self_test.py、agent/hefastsac.py 与 envs/sampler.py 全文；config、tracking、simulator、motions 对照关键接口和配置；32个Python文件 AST 语法解析，未跑 GPU/训练/硬件；其他辅助实现未逐行审阅。
- **通读：** 未完成

入口 `bash tools/setup.sh` 获取机器人模型与评测依赖；登录HF并接受BONES-SEED许可后 `python tools/prepare_data.py bones_seed`；`python -m qmimic.train --log_dir runs/qmimic`，50,000迭代默认，作者推荐仅需全覆盖的初试7500迭代；`python -m qmimic.evaluate runs/qmimic --iterations 7500` 调用 NablaPO MuJoCo Warp 全轨迹协议。开源源代码与本地生成 checkpoint（npz，约25MB），未找到独立公开预训练权重。硬件要求32GB NVIDIA显存、64GB RAM、60GB磁盘、Python3.12、CUDA12及nvcc（Blackwell≥12.8）；回放观测主机内存约21GB。用户 RTX3070 8GB 不满足官方配置，调低环境与缓冲并非复现10分钟基准。

Train.py: Trainer.collect 读取actor输入→explore→TrackingEnv.step→Replay.add/draw；HostRows.write/read复制紧凑观察，Trainer.update→HEFastSAC.update，target critic产生分类值分布、actor用下一状态动作在target critic上的软值优化，按随机组重标记。每2500次 SelfTest 使用 EMA actor 在训练仿真无噪声/随机化筛查，分片失败按 motion ID 去重，sampler.after_self_test 更新风险；每500步可选测量只记录曲线，不反馈，暂停计时。注意 checkpoint 时间戳在本次自测之前获得，训练内自测耗时计入后续训练时间；直接报告论文时间口径，不把单条CSV时间当任意统计。独立 evaluate.py 复用 NablaPO 原始完整轨迹协议，替换成自己的 observation 和 policy；检查关节尺度及默认位置一致。

- [论文](../papers/qmimic-arxiv-2612-49114.md)
- [项目](../sites/qmimic-project.md)
