# PhySpark: Physics-Aligned Post-Training for Video World Models

- **类型：** paper / video world model / physics supervision
- **原文：** [arXiv:2612.08573v2](https://arxiv.org/abs/2612.08573v2) · [PDF](https://arxiv.org/pdf/2612.08573v2)
- **作者：** Deming Li、Shuang Wu、Yuke Zhu、Yilun Du、Hongyuan Yuan（通讯）
- **机构：** 约翰霍普金斯大学（Johns Hopkins University）、英伟达（NVIDIA）、德州大学奥斯汀分校（UT Austin）、哈佛大学（Harvard University）；Li 在 NVIDIA 实习期间完成。
- **日期：** v1 2026-12-05，v2 2026-12-16
- **项目页：** <https://physpark-nv.github.io/>
- **代码：** 官方项目页标注 Code (soon)，未见训练/推理/策略权重或完整数据集发布。
- **核对范围：** 下载并通读 v1 26 页 §1–5、Fig.1–6、Table 1–2、式(1)–(8)、37 项参考文献、附录 A–G（包括 A1、B1、C1–C2、D1、F1、G1–G4 表与附图）；与 v2 26 页全文逐段对照，版本差异主要为项目页链接、措辞、数学排版/分页/引用页码，核心实验表格一致。v1 SHA-256 `6deda1c0fdd5bd8d57ebd92a71a150798e5e100ff57bc0918755ca50423ee7ce`，v2 `d2a140a9717ebf537a9ca2fbd618a37df2201cf2340e7d2c040c9e7fa649e1ee`。项目页全文与静态展示实现核对。
- **通读：** 已完成

## 核心摘录（归纳）

### 1. §3.1、§4.1、Appendix A.1/B：模拟思想实验与物理单位

Isaac Sim/PhysX 共 6201 个 episode，训练 5469（11.29 小时唯一物理事件）、验证69、留出663；每事件3相机，18,603段视频不是独立事件数；仿真120/240/480 Hz，录制30 fps。28场景、12物理族；留出参数至少一个超训练支持域，数据按事件划分。每帧8192点（动态与静态各半），对应固定、每点16D=世界位置3+质心平移速度3+转动切向速度3+物理参数7。对象内 Hilbert 映射到64×128网格、维度转换使用统一 S/τ/M 保持速度与位置关系；τ=4/30 s。Cosmos 3 Nano 的4D VAE输入93帧网格，压成24×4×8×48；其他两个骨干24×8×16×16。冻结后参与 co-training。

- **对 wiki 的映射：** [PhySpark](../../wiki/entities/paper-physpark.md) 数据与几何表示。

### 2. §3.2–3.3、Appendix A.2–A.4：非对称注意力与物理损失

两模态独立 patch/output heads，共享 DiT block 权重（rank32 LoRA）。RGB token query 只读自身，3D query 读 RGB/3D，梯度经共享参数与 video K/V 影响视频表示；推理基础版移除3D支路。另有参数条件变体：训练开 video→3D、AdaLN 对 video/3D 调制，推理给定/估计参数调制视频，不等于免费额外物理输入。Flow matching 两路，冻结4D VAE 解码干净估计进行逐点状态/刚性/能量/线动量监督。能量和动量匹配模拟随时间变化的真值（含碰撞、摩擦、重力/弹簧），不是无条件常量守恒；避免二阶加速度数值不稳。中噪声应用 trajectory/energy/momentum、低噪声才应用 rigidity；训练 ramp 300/500 更新。Nano 4000 次 video FT + 1500/1500 co-training（shift 5→2），非11小时训练耗时。

- **对 wiki 的映射：** [PhySpark](../../wiki/entities/paper-physpark.md)、[生成式世界模型](../../wiki/methods/generative-world-models.md)。

### 3. §4.2–4.3、Appendix C–F：仿真观测与真实录像基准

Table 1 六观测误差的几何均值比，video 相对 pretrained：1.000→video-only0.648→PhySpark0.523→参数版0.337；3D 相对3D baseline：1.000→0.605→0.550。Table C2 只统一纳入可读取观测的场景，video collision/fall/friction 分别仅26/31/6，评估 lift 用已知标定与模拟轨迹确定的平面，不等同野外无标定3D测量。Appendix D 同样本2D/3D时间相关中位0.88、方向0.80，独立模拟基准0.98/0.95，预测两路可共同偏离真值。附录 E 参数扫描说明弹簧频率随刚度变化但斜率弱于理论，反弹随恢复系数变化。

Physics-IQ 66真实情景中38个 Solid Mechanics，5帧16fps历史+caption，评分后80帧。Solid：Predict2.5 41.39/50.16/55.60，LVP 50.25/56.67/58.69，Nano 49.31/52.77/58.24（pre/视频FT/PhySpark），Super64B 57.74（预训练参考）。相对视频FT最佳+10.8%，Nano参数默认62.75，GPT-6 Astra 估参再5个尺度WMReward选优67.09（对52.77相对+27.1%，非单次同算力）。完整评测中 Nano overall 48.60 低于Super 50.04，LVP整体47.03→46.83；不能说所有物理门类领先。

- **对 wiki 的映射：** [PhySpark](../../wiki/entities/paper-physpark.md) 评估；[Cosmos 3](../../wiki/entities/cosmos-3.md)。

### 4. §4.4、Appendix G：机器人迁移的两类协议

独立堆叠预测（训练堆叠全稳定）：100两块场景50→97%，70三块38.6→91.4%；56稳定全部保留，114倒塌中105正确，初始未明显倒塌46例由16/46→38/46。非机器人成功率。Aloha-AgileX RoboTwin 2.0 clean 7任务各50演示、每任务100固定场景、相同训练种子及7500更新×64；联合预测视频/动作，输入三相机384×320 mosaic 15 fps、14关节位置、指令与1/5帧历史；预测32帧与32×14绝对角指令、执行24再规划（30 UniPC steps无 CFG）；未报告真机部署或端到端控制Hz。平均81.6→89.9%（+8.3pp），四堆叠81.0→91.3%；非单一跨任务通用策略。

单独冻结 backbone 的 G.3：7任务联合一个0.958B动作模块，4 transformer blocks读取9/18/27/36层最终去噪特征，固定视频权重与LoRA（stop-gradient），30步视频后20 Euler动作；特征离线缓存，无真实未来图像或动作标签进入视频。20000更新/64/seed42，42.4→51.0%，6/7任务改善，三碗堆叠61→60；与G.2架构/训练设置不同，不比较绝对成功率。

- **对 wiki 的映射：** [PhySpark](../../wiki/entities/paper-physpark.md)、[VLA](../../wiki/methods/vla.md)、[RoboTwin](../../wiki/entities/robotwin.md)。

## 开放状态与局限

- [官方项目页核对](../sites/physpark.md)。公开的是文章、已经录制的演示与静态网页代码，训练代码、4D VAE、LoRA/动作策略检查点、11.29小时数据未见官方链接。未独立复现，刚体数据不覆盖软体/流体，真实视频预测不是实机控制，外部估参/尺度误差会影响条件版。
