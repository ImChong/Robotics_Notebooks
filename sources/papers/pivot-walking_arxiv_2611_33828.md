# Learning a Whole-Body Pivot-Walking Gait for Heavy-Box Transport with a Humanoid

- **作者：** Rikuto Hidaka、Tsung-Yuan Chen、Kento Kawaharazuka
- **机构：** 东京大学（The University of Tokyo）
- **版本：** arXiv:2611.33828v1，2026-11-25；作者项目页列为 Humanoids 2026。
- **原文：** [摘要](https://arxiv.org/abs/2611.33828) · [HTML](https://arxiv.org/html/2611.33828v1) · [PDF](https://arxiv.org/pdf/2611.33828v1)
- **项目：** [作者项目与演示归档](../sites/pivot-walking-project.md)
- **核对范围：** v1 全文 §I–VI、图 1–7、表 I–III、式 1–5 及参考文献；区分各 checkpoint、正向累计位移和卷尺终点位移。未重跑仿真或真机。
- **通读：** 已完成

## 关键原文证据

- §III：29 自由度 Unitree G1 EDU，单个 14.9 kg 箱体（0.475 × 0.35 × 0.82 m）。50 Hz 策略提供相对名义姿态的关节位置偏移，底层 PD 跟踪。手掌在箱体两侧施力，地面承担主要重量。
- §IV：mjlab / MuJoCo Warp 并行 PPO。4 kg 扶箱平衡预训练，继而按 4 秒时钟探索步态，再改由箱体实际进度驱动偏航目标，质量从 4→8→14.9 kg。部署移除 actor 的箱状态输入，以 1.4 秒时钟和机身相对航向替代，继续强化学习；仿真 critic 仍可见箱体。
- §V-A–E：14.9 kg 的 πpath 在 128 个初始姿态上 20 秒正向累计 4.12 m，全部跑满；πpost 接触力回放在 20 秒记录 34 次支撑角交替。三训练种子重复产生步态，但最低角滑移代理不一致。时间与进度路线不同初始化的对照不能单独识别参考方式的因果效应。
- §V-F–G、表 III：πclock 的接触力回放不是部署续训版 πhw 的真机接触测量。真机五次均前进超过 1 m，起点到最终静止位置卷尺测量为 1.93 ± 0.41 m。五次都超出基座倾角阈值、切被动后跌倒，两次箱体在终止过程中倾覆；未证明持续搬运和受控停车。

- **Wiki：** [人形机器人重箱支点交替搬运](../../wiki/entities/paper-pivot-walking-heavy-box-transport.md)
