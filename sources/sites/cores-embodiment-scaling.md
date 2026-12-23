# CORES 官方项目页（albertboai.com/embodiment-scaling）

> 来源归档（project site）

- **标题：** Scaling Embodiments for Robot Manipulation（CORES）
- **类型：** project site
- **URL：** <https://albertboai.com/embodiment-scaling/>（论文抬头写作 `https://www.albertboai.com/embodiment-scaling`，301 重定向至此）
- **论文：** [arXiv:2612.31577](https://arxiv.org/abs/2612.31577)
- **页面更新时间（HTTP Last-Modified）：** `Tue, 22 Dec 2026 20:13:41 GMT`
- **入库日期：** 2026-12-23
- **一句话说明：** CORES 官方展示页，提供方法总览视频、50 款参考机械臂画廊、仿真与真机零样本演示视频、结构化实验数值与附录变量清单（页面 `assets/js/site.js` 的 `FACTS`）。

## 开源核查（2026-12-23）

| 资源 | URL | 状态 |
|------|-----|------|
| 论文（arXiv v1） | [arXiv:2612.31577](https://arxiv.org/abs/2612.31577) | **已发布**（HTML/PDF 可读） |
| 项目主页与演示视频 | [albertboai.com/embodiment-scaling/](https://albertboai.com/embodiment-scaling/) | **在线可访问** |
| 训练/推理代码 | — | **宣称将开源 / 待发布**：页头与页脚按钮均显示 `Code soon`（`aria-disabled="true"`），截至入库日未列 GitHub |
| 模型权重 / 1.4M 仿真数据集 | — | **截至入库日未列** Hugging Face、Zenodo 或 ModelScope 链接 |

## 项目页补充细节（相对于 arXiv v1 正文）

- **仿真场景构成：** 页面说明 MolmoB0T 家庭场景来源于 ProcTHOR 与 Holodeck 房屋及 Objaverse 物体，另含作者实验室的 real-to-sim 重建。
- **采样变量清单（页面标注对应论文附录，但 v1 PDF 暂未附附录）：**
  - **离散变量（8 项）：** 关节构型（来自 50 款参考臂的 53 种布局，按臂等权）、偏置布局（每槽位 0.2 概率重采样）、轴符号与零位角（各 0.3 概率重采样）、执行器技术（按运动学结构经验频率）、重力补偿（开启概率 0.66）、夹爪（13 种，按真机臂-爪搭配加权）、控制频率（5/10/15/20/30/50 Hz，按公开频率加权）、基座（固定或移动）。
  - **连续变量（11 组）：** 可达半径/肩高/连杆半径/结构密度（对数空间 KDE + 高斯 copula）、连杆长度占比（中心对数比 CLR 空间 KDE）、关节范围宽度（相对设计值的 KDE）、力矩裕度（肩/肘 KDE）、腕部与基座偏航力矩比（随可达半径的规律 + KDE 残差）、连续/峰值力矩比（按执行器技术）、执行器力矩密度、减速比与速度限位（按技术与关节组）、转子惯量/摩擦/阻尼占比（含零点点质量）、伺服带宽与阻尼比（按关节组 copula 耦合）、夹爪长度/质量/夹持力（尺度律 + 对数正态残差）。
- **真机视频任务补充：** 除论文图 4 统计的 Pick-place（Kinova Gen3、YAM）与 Whole-arm drawer closing（xArm7）外，项目页还展示 TidyBot++ xArm7 的 *Open the drawer*，以及 Kinova/YAM 上多类物体抓放与折布/抽纸视频（未在 v1 给出逐物体成功率拆分）。
- **参考机械臂画廊（`media/v7/arms360/arms360.json`）：** 含 M-710iC、UR20/UR30/UR10e/UR10/UR16e/UR5e/UR5、CRX-10iA/L、CRX-10iA、Baxter、Sawyer、Dobot CR5 等 6/7-DoF 机械臂。
- **结构化缩放数值（`FACTS.scaling`）：** 确认了论文图 8b 中 Pick-and-place（1/2/4/8 种控制频率）的准确数值：已见 13%/51%/78%/86%，未见 5%/34%/77%/79%。

## 对 wiki 的映射

- [CORES 论文归档](../papers/cores-scaling-embodiments-arxiv-2612-31577.md)
- [CORES：Scaling Embodiments for Robot Manipulation](../../wiki/entities/paper-cores-scaling-embodiments.md)
