# One-shot contact-rich manipulation via keypoint-anchored retargeting

- **类型：** paper
- **作者：** Xinjian Deng、Jianhua Liu、Haozhe Wang（通讯作者）、Huishi Huang、Hao Gong、Marcelo H. Ang Jr.
- **机构：** 北京理工大学（BIT）；新加坡国立大学（NUS）
- **arXiv：** <https://arxiv.org/abs/2612.41192v1>（2026-12-24 提交，cs.RO/cs.CV）
- **PDF：** <https://arxiv.org/pdf/2612.41192v1>
- **代码：** <https://github.com/ThoughtToTorque/alk-retarget-anon>（论文 Data availability 原文指定）；[代码归档](../repos/alk-retarget-anon.md)
- **入库日期：** 2026-12-28
- **核对范围：** v1 PDF 实际 30 页，阅读摘要、§1–8、公式 (1)–(10)、表1–13、图1–12、Data availability 与参考文献；没有另列附录。实际核对公开仓库固定提交、README、核心几何实现及仿真运行入口；未独立复跑全 benchmark。
- **通读：** 已完成
- **开放状态：** 仿真实验实现公开 MIT；示范/目标场景按种子生成，完整约 26,000 rollout 记录与模型查询记录待论文接受时发布，真机数据需向通讯作者申请；真机控制参数公开但 UR3 驱动未发布。未查到独立作者项目主页，使用原论文与指定仓库。

## 关键原始证据

### 方法（§3–4）

- 每个技能只需一条 RGB-D 示范、三个 TCP 位姿关键帧（approach、pre-grasp、post-action）。目标是求单一刚体变换 T_map ∈ SE(3)，左乘映射所有示范位姿；不是训练 VLA，也不是直接利用相似变换解决任意尺度变化。
- GroundingDINO 文本定位 + SAM 掩码，嵌入结构中的螺栓可用 SAM proposals + VLM 选掩码。有效深度像素做 2D k-means k=8，再分别对每簇反投影 3D 取均值。
- ALK（Axis-Lateral Keypoint）：离散端点 φ1、φ2 定义任务轴，像素平面中由这两个聚类中心形成直线分割掩码，左右半平面点云的 3D 均值构成 c3、c4。φ3 是侧向交换位（实测单视图提示固定为0），φ4、φ5 分别选择 k_g=5 的粗、细抓取区域。
- 有序 ALK 对以 Kabsch/SVD 解最小二乘刚体位姿，正旋转 det=+1；仿真4点、硬件对齐3点（c1,c3,c4），c2 仍用于划分。密集点云对称 Chamfer 使用两有向平均最近邻欧氏距离的平均，不平方。
- 固定配准 box 每轴角度±15°（5°步进）、平移±20 mm（10 mm步进），在源点云已映射的质心附近旋转并左乘；最多采样各2000点。两轮逐坐标 first-improvement，而非枚举42,875姿态。该局部优化不保证全局最优，也不是15°总旋转或20 mm总平移界。实验 median 63 Chamfer evaluations。
- 条件自适应：示范 ALK 中心化奇异值比 (σ2+σ3)/σ1<0.40 时仅扩张任务轴搜索，±90°、15°步进，随后常规局部精修；median 76 次 Chamfer evaluations。阈值由原5种示范物体同任务校准；论文推荐不启用 lateral depth prior。该扩张仅在仿真验证。
- 真机还使用粗细抓取区域平移修正；仿真修正取选中区域距离映射抓点最近的点，硬件使用最邻近区域自身质心的十点均值。真机速度目标由参考跟踪与 M·v̇+D·v=F_ext 导纳响应相加（无独立刚度项），125 Hz，每 waypoint 重新锚定。
- 轴向间距与离轴间距为可辨识的必要检查；噪声下病态程度与对称稳定子另分。三个有序非共线点即确定刚体变换；第四点改善条件性。真正几何对称只能估计到群 G 的等价类，不保证绕圆柱轴方位；1.5cm 离轴门槛在相同6种对象上选择，不能当成通用拒动阈值。

### 仿真（§5）

robosuite 1.4.1/MuJoCo；oracle=读取仿真真值确定离散选择，而非实际 VLM；仿真真值 instance mask 替代检测分割，OSC 替代真机导纳。主要实验每任务60配对 seed、5任务、11方法，3,300 rollout；全部实验约26,000。Wilson 95% CI、exact McNemar（配对）和 Holm 多比较校正。

| 五任务、300 trials/方法 | 成功 | 条件 |
|---|---:|---|
| ours_full | 243/300（81.0%，Wilson 0.76–0.85） | oracle、固定配准、抓点修正 |
| ICP / centroid ICP | 160/300、159/300 | 同场景 |
| gt_corr_procrustes / FPS-4 | 263/300、255/300 | oracle 对应上界；前者领先的 Holm p=0.0809 |
| ours_noreg / ours_nocorr | 231/300、241/300 | clean 统计差异未分离（Holm p=0.2505、0.8238） |
| Qwen3-VL-32B ours / MOKA-style / ReKep-style | 205/300、136/300、69/300 | 同模型、配对场景、单次重定向协议 |
| Gemma-3-27B-IT 同三方法 | 120/300、115/300、75/300 | 提示和条件不改；ours vs MOKA p=0.66 |

- oracle 的 pour 自适应 33/60→57/60（救回24、退化0），其余4任务240 seed 未触发；推荐不加深度先验。真实 Qwen 端点回答情况下 selective registration 205→206/300、p=1，不解决多数180°翻转。固定阈值不能外推。掩码侵蚀 × 深度噪声11扰动格中 registration 0.830 vs 0.761，配对+6.9pp；主要差异由 mask erosion 驱动，非深度噪声（该协议）。
- 4任务120场景的 Qwen 对照：坐标回归5/120、离散端点95/120、匹配 oracle108/120；oracle 等价修正后的选择正确为66/120，给定正确回答成功60/66，错答35/54。后者受到旋转对称圆柱宽松条件影响。模型离线 unordered endpoint pair accuracy（与上一项口径不同，5任务×60）Qwen 108/300=36%、Gemma 35/300=12%、最优恒定答案9%。约60离线查询/任务可估计模型相对恒定答案是否携带信息。
- MOKA 真正 mark-based 对照有 grasp→function 方向，与 translation-only moka_oracle 不同；door 对照给 oracle handle submask。ReKep 对照仅一次规划，不复现其 control-rate tracker 重新优化及路径/碰撞约束，因此不是完整 ReKep 原系统泛化结论。
- pour 仿真是细长方块的方向倾斜，不涉及液体；cap 的 yaw 判据不区分正反方向；nut 是拔除而非真实螺纹旋出。对称对象按 mod-G 报告可辨识旋转误差，dense ICP 在3个对称对象的可辨识分量更准确。近立方体超出假设：ALK 33/60 vs ICP 60/60。
- 跨类两种螺母相同把手控制试验：47/60 vs 类内57/60，增加失败均执行阶段；不等价于跨任意几何或跨机器人能力。

### 真机（§6）

UR3 + OnRobot RG2 + Intel RealSense L515 + 6轴腕部 F/T；手眼标定统一基坐标，GPT-5.2 API 回答离散问题。五个任务各10次，固定配准、三点对齐、导纳执行。rim grasp 8/10、pour 7/10、瓶盖扭转6/10、纸盒开启7/10、螺栓松动6/10，合计34/50=68%；无配准23/50、无柔顺31/50、Mask+ICP 20/50。ICP 为纯位置追踪，完整法使用导纳，不能把28pp全归因于表示。硬件样本少，不支持显著性结论；没有硬件 MOKA/ReKep 比较。接触 engagement 在两扭转任务17/20；全系统16次失败为 VLM 5、几何8、接触执行3。跨类瓶→螺栓探针3/10，不是广泛跨类保证。

## 映射

- [ALK Retarget 实体](../../wiki/entities/paper-alk-keypoint-retargeting.md)
- [接触丰富操作](../../wiki/concepts/contact-rich-manipulation.md)
- [导纳控制](../../wiki/methods/admittance-control.md)
