# Reinforcement Learning of Giant Swing Motions for a Life-Sized Dual-Arm Robot

- **类型：** paper / dynamic control / robot reinforcement learning
- **来源：** [Advanced Robotics Research, e202600008](https://doi.org/10.1002/adrr.202600008) · [出版社正式 HTML](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adrr.202600008)
- **作者：** Ayumu Iwata、Kento Kawaharazuka、Keita Yoneda、Kei Okada
- **机构：** 东京大学（The University of Tokyo），JSK Robotics Laboratory
- **日期：** 2026-11-16 首次正式在线发表（Early View，Version of Record），并非 12 月 23 日才发表；[Crossref](https://api.crossref.org/works/10.1002/adrr.202600008) 核对 DOI、日期、作者与 CC BY 4.0 许可。
- **项目页：** <https://ayumuiwa.github.io/giant-swing/>
- **演示：** <https://youtu.be/XTHxq5QIg0E>
- **代码：** 未找到本论文的训练、部署代码或 AS/CR 权重；相关 [基础双足 MEVITA](https://github.com/haraduka/mevita) 不是本论文复现包。
- **核对范围：** 2026-12-25 通读出版社 Open Access 正式 HTML 摘要、§1–7 全部子节、Fig.1–13 图注、Table 1–3（含脚注）、致谢/资金/冲突/数据声明，30 项参考文献记录经 Crossref 核对；项目页原文与目标、建模、学习流程、能量轨迹、控制图及 AS/CR 曲线核对。出版社 PDF 和 XML 的匿名请求仅返回安全验证页；浏览器正文可访问，但 MathML 部分未完整显示符号，附件区展开未见可下载条目，无法确认补件；不宣称核验 PDF 或未展示附件。
- **通读：** 已完成

## 核心论文摘录（归纳）

### 1. §3–4.2 / Fig.2–4 / Table 1：双臂悬挂动力学

1093 mm、19.6 kg、每臂 5 DoF（肩 roll/pitch/yaw、肘 pitch、腕 pitch）；将 MEVITA 双足倒置改作上身，环手用螺栓闭合扣住单杠，实验不是主动抓放。Isaac Gym 凸包会把单个环状碰撞体当作实心近似，导致杠与环同时接触异常；用五块独立长方体组成五边形保留内孔。机体 IMU 与关节编码器，策略输出目标关节角，PD 求力矩。§4.2 明示状态为躯干角速度、投影重力、10 关节位置/速度，若单帧拼接为 26D（推算），Fig.7 示意还写 q_base、v_base 等，实际输入宽度/索引/预处理须以未公开代码确认。

- **对 wiki 的映射：** [Giant Swing](../../wiki/entities/paper-giant-swing-dual-arm-robot.md) 硬件、观测与控制接口。

### 2. §4.3 / Fig.5–6 / Table 2：阶段分解与机械能塑形

AS 起摆为非周期增幅过程，CR 连续整周为周期过程，各训练一套 PPO。第一阶段速度/手腕高度获取粗行为，AS-1 600 / CR-1 2,400 iterations；第二阶段机械能轨迹塑形，AS-2 6,200 / CR-2 27,600（官方学习流程图），由躯干几何中心点质量近似构造而非全身能量计算。AS 能量参考线性增至最大后保持，CR 恒定，允许顶部减速、下落加速；共同惩罚侧摆、姿态、关节力矩/速度/加速度、动作差分、碰撞/关节限位及失败，第二阶段另加躯干离杠过近惩罚。速度参考 6.5 m/s 为预实验调参，不是实机测得峰值。训练超参数公共，迭代数由收敛决定。

- **对 wiki 的映射：** [Giant Swing](../../wiki/entities/paper-giant-swing-dual-arm-robot.md) 两阶段训练；[强化学习](../../wiki/methods/reinforcement-learning.md)、[分层强化学习](../../wiki/methods/hierarchical-reinforcement-learning.md)。

### 3. §4.4–5 / Fig.7：迁移及实际切换

训练随机化手杠摩擦 0.3–1.0、连杆质量、初始姿态、测量噪声和动作延迟。MuJoCo 验证采用同五边形环碰撞体，滑动/扭转/滚动摩擦设为 1.0/0.001/0.0001。策略 50 Hz、低层 PD 200 Hz（周期比 4）；仿真开始 10 s 后自动切 CR，实机操作员肉眼确认通常至少 5 个摆动周期后触发，不是学习到的上层自动调度。

- **对 wiki 的映射：** [Giant Swing](../../wiki/entities/paper-giant-swing-dual-arm-robot.md)、[Sim2Real](../../wiki/methods/sim2real-transfer-workflow.md)。

### 4. §6–7 / Fig.8–13 / Table 3：对照实验和失败边界

从静止悬挂开始连续 5 圈作为成功：MuJoCo 9/10（成功者均超过 10 圈，唯一失败为切换命令未送达）；真机 2/2 分别 8 与 12 圈，均人工停机。单策略 MuJoCo 0/10、真机 0/2；额外人工推起约 1 rad 后单策略仅转 2 圈，因异常机械声停机，不计成功。不做第二阶段 MuJoCo 0/10，因碰撞风险不做真机；仅机械能第二阶段亦无法发现摆动。AS 真实并联肘出现奇异位形与抖动；CR 曲线展示实际周期约 1.2 s、仿真约 1.7 s，瞬时动能下降与电机响应延迟、力矩极限、杠架振动相关，杠架共振是定性推测。需未来自动切换、机构限位、执行器辨识及接触感知。

- **对 wiki 的映射：** [Giant Swing](../../wiki/entities/paper-giant-swing-dual-arm-robot.md) 实验及局限。

## 开放证据

[官方项目页归档](../sites/giant-swing-dual-arm-robot.md)。数据声明为联系通讯作者合理请求可用，不等于公开数据集。没有本论文的独立代码、环手模型或权重文件入口；本地只读核对，不运行机器人。
