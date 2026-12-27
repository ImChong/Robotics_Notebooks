# Keeping Jerk in Check: Jointly Trained Perception-Gated Experts for Smooth Terrain Transitions

- **核对范围：** [arXiv v2 PDF](https://arxiv.org/pdf/2606.19633v2)，18 页，正文 §1–6、参考文献、附录 A–F，含图 1–11、表 1–8；对照官方项目页的结果、开放状态及 workshop 声明。未逐篇通读其引用的 25 篇其他论文。
- **通读：** 已完成
- **作者：** Francisco Affonso、Matheus P. Angarola、Ana Luiza Mineiro、Aditya Potnis、Marcelo Becker、Girish Chowdhary
- **机构：** 伊利诺伊大学厄巴纳-香槟分校（UIUC）；圣保罗大学（University of São Paulo）
- **版本：** v1 2026-06-17；v2 2026-11-05
- **发表信息：** 官方项目页明示 CoRL 2026 的 Open Problems in Contact-Rich Loco-Manipulation、Compositional Generalization for Real-World Robot Learning 两个 workshop 接收；不据此声称主会正式发表。
- **论文：** [摘要](https://arxiv.org/abs/2606.19633v2) · [PDF](https://arxiv.org/pdf/2606.19633v2) · [HTML](https://arxiv.org/html/2606.19633v2) · [arXiv DOI](https://doi.org/10.48550/arXiv.2606.19633)
- **项目页：** [CTS-MoE](https://cts-moe.github.io/)；[项目页归档](../sites/cts-moe.md)
- **入库核查：** 2026-12-27；项目页 Code (soon)，未见可公开下载的该论文训练、部署代码或权重。

## 核心摘录（归纳）

### 1. 多任务价值学习与动作组合（§3–4、附录 A）

六种训练地形共用 actor。平地/上下楼梯使用速度跟踪；跨缝/上下障碍使用前向 waypoint 目标，允许短时变速。各任务拥有 critic、独立 PopArt 统计与 advantage 标准化，避免高方差回报主导更新。六个专家的动作均值按 softmax 路由加权，得到单个高斯策略的均值，而非混合高斯密度。85% 教师、15% 学生并行环境共同贡献 PPO；学生编码器仅由教师 latent 的 stop-gradient MSE 训练。

**对 wiki 的映射：** [CTS-MoE](../../wiki/entities/paper-cts-moe-keeping-jerk-in-check.md)

### 2. 训练与部署接口（附录 B–D）

45 维单帧本体向量由命令 3、IMU 角速度 3、投影重力 3、关节位置 12、速度 12、上一步动作 12 组成。学生另接 48×64 深度和本体历史（文中未明确历史长度）；CNN 128 维与当前本体进入 256 维 GRU，历史 MLP 32 维，合并投影为 32 维。Actor 接 32+45 维，输出 12 维关节目标。教师另用 187 点高程及环境参数、任务 ID。Isaac Lab + 修改版 RSL-RL，4 张 A40/15,000 iterations/约 72 h；真机 Go1/Xavier NX；深度 10 Hz，策略 50 Hz，二阶低通 12 Hz 截止，PD 250 Hz（Kp=28、Kd=0.65）。

**对 wiki 的映射：** [CTS-MoE](../../wiki/entities/paper-cts-moe-keeping-jerk-in-check.md)

### 3. 评测与限制（§5、附录 E–F）

0.5 m/s 纯追踪连通路线含训练地形和未见粗糙/坡道段，14/15 成功；真值地形选择器 11/15，DAgger 蒸馏 8/15。路线平均动作 jerk 分别为 0.78、1.15、1.18（单位 10³ rad/s³）；边界峰值 0.89、2.14、1.49。动作 jerk 是目标关节角三阶后向差分，不是基座、实测关节 jerk 或力矩。真机每类 10 次，上障碍 7/10、下障碍 10/10、坡道 10/10、下楼梯 8/10，另长路线 10/10；无法真值定位边界，所以按各策略最大五个 jerk 峰对齐。均为作者报告，未独立复现。训练三种随机种子，评估使用最终课程等级最佳种子；无公开源码、权重、完整日志。

**对 wiki 的映射：** [CTS-MoE](../../wiki/entities/paper-cts-moe-keeping-jerk-in-check.md)
