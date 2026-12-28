# Fiber Optic Sensing Glove for High Performance Dexterous Manipulation Capture — 论文原文核对

- **类型：** arXiv 预印本
- **标题：** Fiber Optic Sensing Glove for High Performance Dexterous Manipulation Capture
- **作者：** J.D. Peiffer, Taylor Niehues, Li Guan, Ziyi Kou, Ergys Ristani
- **机构：** Meta（Redmond, WA）· Northwestern University / Shirley Ryan AbilityLab（Evanston, IL）
- **提交日期：** 2026-08-25（arXiv:2608.24572v1）
- **摘要页：** <https://arxiv.org/abs/2608.24572>
- **PDF：** <https://arxiv.org/pdf/2608.24572>
- **HTML：** <https://arxiv.org/html/2608.24572>
- **代码/项目页状态：** 截至 2026-12-28 核查 arXiv 摘要与 HTML 全文，未列官方代码仓库或独立项目页（手部运动学求解器复用开源库 `facebookresearch/momentum`，光纤解调仪使用商用 FBGS ShapeScan 905）。
- **核对范围：** 通读 `arXiv:2608.24572v1` HTML 全文（I–IV 正文、算法 1、表 I–II、图 1–7，含硬件参数、通道配准、IK 损失权重、2 小时基准与局限讨论）。
- **通读：** 已完成

## 核心机制与关键数字

1. **硬件设计（§II-A）：**
   - 定制编织手套，每根手指背面缝制织物导向环并穿入 1 根外径 0.4 mm 镍钛管保护的**多芯形状传感光纤**（125 µm 直径、3 芯，每芯 26 个 **FBG** 传感器、间距 1 cm、波长 1511–1587 nm、3 nm 间隔）。光纤仅固定于指甲旁 3D 打印夹具，其余部分可在导向环与手背路由枢纽（routing hub）内自由轴向滑动。
   - **与传统单芯 FBG 的差异：** 单芯 FBG 只测曲率大小不测弯曲方向，无法解耦 MCP 屈曲与外展/内收；**多芯差分应变**同时测曲率大小与方向，可重建完整 3D 光纤形状 $\mathbf{x}\in\mathbb{R}^{251\times 3}$，且温度变化等共模干扰基本抵消，无惯性漂移、不受铁磁干扰与视觉遮挡。
   - 解调仪：商用 **FBGS ShapeScan 905**（WDM 多芯解调，5 根光纤通过 5 m 尾纤连到腕部接口），60 Hz 采样，空间分辨率 1 mm。
2. **手背路由枢纽配准与 IK 求解（§II-B–D）：**
   - **算法 1（光纤→枢纽配准）：** 在测得光纤曲线 $\mathbf{F}$ 上以 1D 滑动窗口比较离散曲率 $\kappa=1/R$ 与预测枢纽隧道中心线 $\mathbf{T}$ 的 RMSE；对局部极小值候选偏移做闭式 SVD Procrustes 刚体对齐，选残差最小者（3× 三次 B 样条重采样防止索引跳变抖动；间隔 >0.5 s 重置时序窗口）。
   - **手部模型与 IK：** 使用 **Momentum** 库 22 自由度手部运动学树（每指 MCP 2 + PIP 1 + DIP 1，腕 2；21 个解剖关键点），联合优化远端指尖位置/方向项（$\lambda_{\text{distal}}=1$）、中间/近节指骨点到样条距离项（$\lambda_{\text{spline}}=0.5$）、手背枢纽约束（$\lambda_{\text{dorsum}}^{\text{ori}}=10, \lambda_{\text{dorsum}}^{\text{pos}}=1$ 乘 0.01 缩放 + 平面约束）、帧间 $\ell_2$ 平滑（$\lambda_{\text{prev}}=4$）与关节限位罚项（$\lambda_{\text{lim}}=100$），Gauss–Newton 求解。
   - **枢纽自标定：** 先关闭手背约束跑逐帧 IK 初始化，再打开约束以序列 Gauss–Newton 联解枢纽相对手背位姿。
3. **2 小时动捕对照基准（§III，5 名被试 × 2 次穿脱，20 台 OptiTrack 相机 + 26 个反光标记）：**
   - 总时长：活动度阶段（ROM）38 分钟 + 操作阶段（buzz wire、box & blocks、叠杯、手内旋转、9 孔插板、捏挤物体）79 分钟 ≈ **2 小时**。
   - **遮挡实测（§III-E）：** ROM 阶段 **25%** 帧至少一个动捕标记被遮挡；操纵阶段高达 **34%** 帧被遮挡（单纯抓握咖啡杯把手即足以导致标记式动捕失效）。
   - **定量误差（表 I，对齐前 Base → 一次性隧道刚体校准 Tunnel Aligned）：**
     - Fiber-to-Marker 残差（mm）：ROM `3.3 → 1.7`；操纵 `3.4 → 2.1`。
     - MKPE（21 关键点，mm）：ROM `5.3 → 4.4`；操纵 `5.9 → 4.4`。
     - **F.MKPE（指尖，mm）：** ROM `6.5 → 4.5`；操纵 **`7.2 → 4.9`**。
   - **逐指指尖误差（表 II，操纵阶段对齐前→后，mm）：** 拇指 `9.3 → 7.2`、食指 `5.0 → 4.0`、中指 `7.1 → 4.0`、无名指 `5.8 → 3.8`、小指 `9.4 → 6.2`（小指隧道最短导致配准误差偏高）。
   - **跨用户迁移：** 4 名被试初步分析显示，用**其他被试与会话**估计的隧道对齐变换仅比本被试匹配校准平均差 **0.1 mm**，因此可视作**一次性出厂校准**。
   - **实时耗时（60 Hz 预算 16.7 ms）：** ShapeScan 905 采集+重建累计延迟 **32.5 ms**；Python 配准 5.3 ms（3× 上采样）/ 3.2 ms（无上采样）；C++ Momentum IK 仅 **0.12 ms/样本**（AMD Threadripper PRO 5975WX）。
   - **应用演示：** 枢纽加装 6-DoF 追踪器后完成实时双手 VR 开罐操作。
4. **作者自述局限：**
   - 仅在 Large/XL 手型手套上验证（小手涉及更紧弯曲半径与 FBG 光谱峰合并风险）。
   - **便携性受解调仪拖曳限制：** 5 m 尾纤连接桌面/推车上的 ShapeScan 905，尚未小型化到完全野外采集；手背路由枢纽外观略显笨重。
   - 评测聚焦腕部锁定的骨架姿态重建（未独立评测世界系外置追踪器误差），且最优精度仍依赖一次性动捕辅助隧道校准（无动捕自标定留作未来工作）。
   - 未在同一基准协议下与 MANUS / IMU / 视觉方案做受控头对头定量对比。

## 对 wiki 的映射

- [paper-fiber-optic-sensing-glove](../../wiki/entities/paper-fiber-optic-sensing-glove.md) — 本论文唯一详情节点
