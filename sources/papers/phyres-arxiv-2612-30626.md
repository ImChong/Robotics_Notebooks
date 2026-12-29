# PhyRes: Retargeting Humanoid Motion for the Controller, Not the Pose

- **作者：** Keyu Ji
- **机构：** BXI Robotics
- **原文：** <https://arxiv.org/abs/2612.30626v1>
- **PDF：** <https://arxiv.org/pdf/2612.30626v1>
- **项目：** <https://jkyovo.github.io/PhyRes/>
- **版本：** arXiv v1，2026-12-18；2026-12-29 核验未发现更新版本。
- **核对范围：** PDF 8 页，I–VI 全文，Fig. 1–4、Table I–V、Eq. (1)–(7) 与参考文献 45 条；该版本没有附录，官网文字、图注、硬件表及补充视频入口另核对。未播放完整视频，未执行策略、训练或真机复现。
- **通读：** 已完成

## 对方法和实验的定位

- I–III：闭环中柔顺跟踪的静态下垂改变支撑裕度。几何平衡的参考指令不等价于执行平衡，蒸馏执行状态也无法抵消累积下垂。Eq. (1) 为准静态局部解释，不是全动态闭环稳定证明。
- IV / Fig. 2：冻结 3.93M 因果基础重定向器，14 关键点在 50 Hz 输入，35 维输出；用 FK、20 维几何特征、31 维裕度梯度及 8 帧历史学习 104,348 参数平衡头。独立 GN 碰撞分支在 332 对胶囊体对上使用 58 个增益；两阶段训练共 104,406 新参数。训练阶段 960 BPTT 更新，2,400 条训练片段、333 个演员；MuJoCo 刷新冻结世界模型的锚点偏差，固定预算比较 K=1/2/3/6。第二阶段 220 步冻结平衡头调碰撞，避免损害平衡。Stage 1 / 2 作者报 33 / 1.7 分钟，RTX4090。
- V / Table I：Hard-33 标称 strict/budget 16/10、+20 ms Dual 14/8，GMR 1/1、1/1。脚滑 24.99→10.11 cm/s 是 Ordinary-40；GMR Hard-33 469→9 个严重自碰撞帧。Table II：Eager PyTorch 八线程 CPU P50 9.3 ms（基础5.0、残差4.3），单线程16.5 ms；参考输出仍为 50 Hz。评估 85k+ 帧没触发回退，但未证明真机全部时延。
- Table III：External-182（91 原始+镜像、80 未见演员），PhyRes 182/182 完成、GMR 181/182；严重自碰撞 1011→18。连续指标 actor cluster bootstrap 10,000 次与配对 Wilcoxon；Hard-33 的配对二值通过不显著（McNemar p=0.388/0.453，分别对应 strict/budget 对照），不能仅据 16 vs 13 断言显著。
- Table IV：3 未见控制器及 2 公共数据集，分别 1,095/2,960 共 4,055 次 MuJoCo rollout。同模型同关节 PD 增益，零样本不等于跨机器人形态。AMASS-100 训练控制器完成数反而低于 GMR（90 vs 95）。
- Table V：真机 29-DoF，50 Hz 编码器、IMU、motor effort 重建，RGMT 脱绳踢腿 3 对均完成，越界 8.51→4.68 cm，停留1.32→2.10 s；SONIC Balance 1：GMR 系绳0/1、PhyRes 松绳3/3、脱绳4/4；Balance 2 借系绳2/2，脱绳失败于238/307帧，不能算自主平衡。表列17次+1次 PhyRes 脱绳失败为18次；另有无遥测 GMR 视频失败。单一机器人且不具备充分失效基线样本。
- VI：跨形态、live teleoperation、高动量反应式迈步和腾空旋转未解决，临界 CoM 位移与长期动作跨种子波动仍有局限。

原文数值为作者报告。官方项目页没有训练/推理源码、checkpoint 或数据入口，未确认发布和许可。此处归档不含原文重制或视频文件。

映射：[PhyRes](../../wiki/entities/paper-phyres.md)。
