# HoloAgent-1 Technical Report

- **类型：** paper / 技术报告
- **作者：** Xiaolin Zhou、Tingyang Xiao、Pengna Li、Jialiang Han、Boyang Yu、Zhijie Ni、Liu Liu、Yucheng Wang、Zhizhong Su（通讯），Horizon Robotics HoloAgent Team。
- **原文：** [作者仓库 PDF](https://github.com/HorizonRobotics/HoloAgent/blob/531e4c12fbb6a0ae08633e923937c02c3e835428/docs/holoagent-1/HoloAgent-1-Technical-Report.pdf)；[实际 PDF 文件](https://media.githubusercontent.com/media/HorizonRobotics/HoloAgent/main/docs/holoagent-1/HoloAgent-1-Technical-Report.pdf)。
- **核对范围：** 26 页完整 PDF，核对正文 §§1–7、图 1–3/9/11–13 及对应图注、表 1–4、导航失败和洗衣依赖附录。PDF SHA-256 为 `cb00237704e498c1a19ad0c2159827201deec6ec5a54bef59be425442591b80b`，与仓库的 LFS 对象一致。
- **通读：** 已完成

1. §3 区分主智能体与机器人子智能体，利用共享工具与环境适配器分开处理技能调用和本体执行。
2. §5 Hybrid Execution 可在同一程序内组合 HWM-0、直接臂爪控制与几何计算；工具结果进入执行检查，而不是直接触发下一动作。
3. §6.2 Rand100 上离线回测从第 5 轮的 80 个成功到第 9 轮的 93 个，后期换过规划模型和推理力度。§6.3 的五维等权表不能直接从 53.33% 反推成功回合整数。
4. §6.4 与附录的洗衣 DAG 区分实际跨机交接、并行和条件分支；模拟延迟洗衣周期验证的是具体调度分支，不是真机吞吐量统计。

## 对 wiki 的映射

- [HoloAgent-1 详情](../../wiki/entities/paper-holoagent-1.md)
- [作者项目页与开源边界](../sites/holoagent-1.md)
