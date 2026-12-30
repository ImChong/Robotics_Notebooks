# TouchOrPose：公开审计工具、固定帧对与数据边界

- **原文：** <https://github.com/ReaganWu/TouchOrPose/tree/cb75cda82e943f8ec3465190e496a79283d7c2a0>
- **项目页：** <https://reaganwu.github.io/TouchOrPose/>
- **论文：** <https://arxiv.org/abs/2612.44071v1>
- **核对范围：** README、LICENSE、NOTICE、pyproject、核心包三个 Python 文件、两测试文件、quickstart、主结果JSON、固定数据文件下载/执行，以及源码项目页配置和HTML；未安装或执行 HOPE、TouchAnything 等视觉模型。固定代码/数据 git blob 核对和6项测试函数实际执行。
- **通读：** 已完成
- **入库日期：** 2026-12-31

Python≥3.10、numpy≥1.24；`touchorpose/core.py` 的 Track/palm_joints/match_pairs/accuracy/bootstrap/paired_difference/audit 支持自有数据；默认 `EPS=.15, DELTA=3, MIN_PAIRS=30`。 `egotouch.py` 读取 gzip CSV，键(episode,hand)，帧号以30fps视频起算；`score(pred,no_images=None)` 校验每个匹配轨存在、预测长度和匹配帧有限值，每10帧一个值（单次 T 或 seeds×T），缺手可填0；输出 episode 等权CI及相对pose的配对增益。 `direction_accuracy` 为通用中心位移点积 helper，调用侧需传入有效加载帧对并按论文处理低预测总压（论文以模型中位预测总压1%为阈值的平局规则不由该函数独立实现）。

## CPU 核验

直接下载固定提交、在内存载入公开 Python 源码、NPZ/gzip，真实调用原始6项测试函数，无 pytest 安装（仅兼容 `raises` 上下文），包括研究代码参考输出一致、掌坐标旋转/平移/尺度不变、平局及短回合过滤、查表/压力方向、固定基线分数、缺失及过短输入拒绝。6/6通过。未改源实现。固定数据 `egotouch_pairs.csv.gz` 591989字节（blob 08a4b0825ae8b0dfe6bffe7231d81cdf291e3897），`egotouch_pose_only.npz` 620299字节（415deb27ec9df2cc59bf93a6fa7e02668a66a9fe），`tests/reference.npz` 355042字节（a61e4df5a2de199b6a5e3a2024034da659fce248）；与固定tree一致。固定基线重算准确率0.552043294321535、95%CI [0.5392562705799658,0.5646311260485526]，99,374对、128 episodes、对自身增益0；quickstart 合成118,533对/40 episodes，模拟视觉0.879、pose0.545、增益0.334，与论文附录Z一致。没有 GPU 或视觉模型重训。

## 开放状态

MIT仅覆盖作者审计代码。公开主结果JSON、固定匹配对列表及3种子纯姿态预测，**不包含**完整其他模型测试预测、训练/遮挡全套代码、完整实验协议、第三方权重与数据集。EgoTouch 视频/匹配对来自第三方数据（作者于2026-12-27检查数据集页未写明许可证）、HOPE/EgoTactile CC BY-NC 4.0，MoGe-2 权重 CC BY-NC-SA 4.0，MANO/DINOv3 另核。仓库根 MIT 不代表所有数据可商用。README 与 NOTICE 详述发布限制。

- [论文归档](../papers/touchorpose-arxiv-2612-44071.md)
- [项目页归档](../sites/touchorpose-project.md)
