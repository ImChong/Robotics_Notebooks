# ASID: Active Exploration for System Identification in Robotic Manipulation

- **原文：** https://arxiv.org/abs/2404.12308v2 · [HTML](https://arxiv.org/html/2404.12308v2)
- **机构：** 华盛顿大学（University of Washington）
- **作者：** Marius Memmel、Andrew Wagenmaker、Chuning Zhu、Patrick Yin、Dieter Fox、Abhishek Gupta
- **项目主页：** https://weirdlabuw.github.io/asid/
- **代码：** https://github.com/WEIRDLabUW/asid
- **核对范围：** 正文 §1–6、附录 A.1–A.4、表1–3及图1–13图注和文本；未逐篇核验引用文献或逐帧观看演示。2026-12-29。
- **通读：** 已完成

## 原文核对

- 论文假定真实系统属于已知参数族，目标为最小化逆 Fisher 信息矩阵的迹（A-optimal design）；在未知参数的先验分布训练探索策略，以有限差分估计动力学对参数敏感性。收集单次真实探索轨迹，用相同动作序列与模拟预测误差做优化辨识，并据校正后的仿真用 PPO 或 CEM 获得任务策略。探索策略无需精确完成任务，但须使相关参数被激发；若参数不可辨识或模型族错设则无保证。代码奖励实现为梯度 Gram 矩阵迹并裁剪，不等同于精确求逆 Fisher 目标；公开训练入口用 SAC，而非论文正文举例 PPO。
- 仿真表1：杆左/中/右质心下 tilt 为 0.00° / 0.72° / 0.00°；球击目标成功率 28.00±9.7%，DR 为 8.75±1.5%。真机 Franka Panda＋双 D455 色阈值点云，杆平衡 6/9（2/3、1/3、3/3），DR 0/9；shuffleboard 7/10（近4/5、远3/5），DR 3/10。质心接近中心有歧义。一次探索轨迹数据不等于无需真实数据或整个流程只需一回合。
- 公开仓库只是 Fisher objective 和杆摩擦/惯量探索训练；未见完整真机辨识和下游执行入口或权重。无顶层 LICENSE（仅 Franka 资产许可证），商用前核对。相机标定与物体状态估计、参数范围和安全探索均为前提。

- **对 wiki 的映射：** [实体](../../wiki/entities/paper-asid.md)
