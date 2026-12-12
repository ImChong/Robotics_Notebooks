# From Language to Navigation Goals: A Vision-Language Approach for Semantic Navigation of Mobile Robots Using RGB-D Perception（arXiv:2607.13624）

> 来源归档（ingest）

- **标题：** From Language to Navigation Goals: A Vision-Language Approach for Semantic Navigation of Mobile Robots Using RGB-D Perception
- **短名：** Language-to-Navigation-Goals（RGB-D VLN 框架）
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2607.13624>
- **PDF：** <https://arxiv.org/pdf/2607.13624>
- **机构：** 巴勃罗·德·奥拉维德大学（Universidad Pablo de Olavide, UPO）
- **作者：** Jose Martinez Fajardo, Pablo Pueyo, Fernando Caballero, Luis Merino
- **资助：** MCIN/AEI AI-FUSE-ROBOT（SAIA202500X163851SV0）；CIN/AEI COBUILD（PID2024-161069OB-I00）
- **入库日期：** 2026-08-23
- **一句话说明：** ROS 2 模块化框架：远程 VLM 做语义 grounding + RGB-D 投影生成 Nav2 目标，TurtleBot3/Go2 仿真与真机验证。

## 历史开源状态（v1，2026-08-23）

- **宣称将开源 / 待发布**：论文摘要与正文写明 *Code will be released open source upon acceptance*；arXiv v1 无项目页、GitHub 或 Hugging Face 链接。截至入库日 **尚无可运行官方仓库**。

## 核心摘录（面向 wiki 编译）

### 摘录 1：系统架构

- 四模块 ROS 2 管线：User（自然语言）→ Communication（协调）→ Semantic Perception（远程 VLM bbox + RGB-D 几何定位）→ Movement（Nav2 执行）。
- VLM 返回目标 bbox 与自然语言确认（如 “Okay, I will go to the chair”）；深度取 bbox 中心邻域 **最小有效深度**，可加偏移 \(\delta\) 使机器人停在目标前方而非几何中心。

**对 wiki 的映射：** vln、semantic-navigation、ros2、nav2、rgb-d

### 摘录 2：仿真实验

- **实验 1**（仅感知）：Gazebo + TurtleBot3 Waffle，公交站目标，4 种语言表述 × 不同初始位姿；平均定位误差 **0.68 m**（含 \(\delta=0.6\) m 有意偏移）。
- **实验 2**（端到端）：人/邮箱两类目标，6 组指令（含上下文请求如 “I need to send a letter…”）；平均导航误差 **0.70 m**、行程 **6.22 m**、耗时 **26 s**。

**对 wiki 的映射：** turtlebot、semantic-grounding

### 摘录 3：真机验证

- **实验 3**：Unitree Go2 + Intel RealSense RGB-D；微波炉/椅子目标，直接指令与上下文请求；机器人局部坐标系平均定位误差 **0.51 m**（\(\delta=0.5\) m）。

**对 wiki 的映射：** unitree-go2、sim2real

## 对 wiki 的映射

- 升格 [`wiki/entities/paper-language-to-navigation-goals-rgbd.md`](../../wiki/entities/paper-language-to-navigation-goals-rgbd.md)

## 当前提炼状态

- [x] 方法要点与开源核查
- [x] wiki 实体回链

论文 v2 的导论脚注提供了[作者仓库](https://github.com/jmarfaj10/Vision-Language-Approach-for-Semantic-Navigation)，首页另有占位地址，不能把占位地址当成复现入口。本轮未运行源码。

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2607.13624v2>
- **核对范围：** §I–V、图 1–6、表 I–IV 及真实 Go2 的感知验证范围。
- **通读：** 已完成

表 III 的六次端到端结果来自模拟 TurtleBot3（平均误差 0.704 m、26.0 s）；表 IV 是 Go2 真机上四次感知目标投影（平均误差 0.51 m），不是 Go2 到达目标。

工程读法：在相机坐标投影后校对深度有效区、外参和目标偏移；将 VLM 未定位、坐标变换失败、Nav2 路径失败分别统计。

源码复核：[`cc27b1b8`](https://github.com/jmarfaj10/Vision-Language-Approach-for-Semantic-Navigation/tree/cc27b1b83fd88bb451021d59b07ab95605c84a10) 根许可为 Apache-2.0。核对 `robotWebSocket.py`、`robotCommunication.py`、`VLMProcessing.py` 和 `robotMovement.py` 的发布/订阅、目标转换和两层 action；未运行仓库、调用 VLM 或连接设备。
