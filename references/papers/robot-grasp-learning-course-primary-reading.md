---
type: reference_page
status: complete
summary: "按上传的八章课程目录逐项映射规划、视觉、抓取、模仿学习、强化学习、VLA 与工程后处理的一手参考入口。"
sources:
  - ../../sources/courses/robot-grasp-learning-outline-2026-12-31.md
  - ../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md
  - https://modernrobotics.northwestern.edu/nu-gm-book-resource/
  - https://arxiv.org/abs/2303.04137
  - https://arxiv.org/abs/2410.24164
updated: 2026-12-31
---

# 机器人抓取与操作学习：八章知识点一手资料索引

**首屏导读**：这是一份课程逐知识点原始文献导航（8 章、180 个编号末级条目、136 个去重资料入口），不是课程讲义，也不是对全部论文的逐篇精读。基础概念以作者教材或官方文档入门，具名方法优先原论文与作者代码。

来源：用户提供的课程目录图；[原始资料归档与核对口径](../../sources/courses/robot-grasp-learning-outline-2026-12-31.md)。复核发现该图与敬巍讲授的[深蓝学院《机器人抓取与操作：经典方法与端到端》官方公开课纲](https://www.shenlanxueyuan.com/course/937)八章及主要节名高度吻合；站内[八章课程枢纽](../../wiki/overview/shenlan-robot-grasping-manipulation-curriculum.md)负责学习顺序和方法节点导航，本页补充逐知识点的一手文献矩阵。仍未取得完整视频/讲义或确认截图版本，独立映射的文献不等于讲师指定参考书目。小字辨认疑点与相关案例特意标注。

## 快速入口

| 章 | 目录时长（按图） | 末级条目数 | 知识库入口 |
|---|---:|---:|---|
| 1 机器人抓取与操作介绍 | 1小时23分钟 | 15 | [机器人操作](../../wiki/tasks/manipulation.md) · [ROS 2 基础](../../wiki/concepts/ros2-basics.md) |
| 2 经典规划控制方法 | 1小时59分钟 | 22 | [RRT](../../wiki/methods/rrt.md) · [PID 控制](../../wiki/methods/pid-control.md) |
| 3 机器人视觉方法 | 2小时4分钟 | 22 | [物体 6D 位姿估计](../../wiki/methods/object-6d-pose-estimation.md) |
| 4 基于深度学习的抓取 | 2小时13分钟 | 15 | [抓取位姿估计](../../wiki/methods/grasp-pose-estimation.md) · [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md) |
| 5 模仿学习 | 2小时20分钟 | 17 | [模仿学习](../../wiki/methods/imitation-learning.md) · [模仿学习纵深路线](../../roadmap/depth-imitation-learning.md) |
| 6 强化学习方法 | 4小时3分钟 | 30 | [强化学习](../../wiki/methods/reinforcement-learning.md) |
| 7 具身智能：VLA与VLM模型 | 6小时6分钟 | 55 | [VLA](../../wiki/methods/vla.md) · [Diffusion Policy](../../wiki/methods/diffusion-policy.md) |
| 8 工程经验和总结展望 | 39分钟 | 4 | [轨迹优化](../../wiki/methods/trajectory-optimization.md) · [Action Chunking](../../wiki/methods/action-chunking.md) |

## 按章选读：逐项对应

编号采用“章.节.小节”；只有原图没有细分的小节时采用“章.节”。相同论文或教材可以支持不同知识点，点击每个入口可回到原始资料；作者教材并不被当作该算法的首发论文。

### 第 1 章：机器人抓取与操作介绍

先建立 SE(3) 位姿和运动学、感知输入、机器人软件栈之间的联系。

#### 1. 机器人运动规划

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 1.1.1 | Overview | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Planning Algorithms（教材）](https://lavalle.pl/planning/) | — |
| 1.1.2 | Notation of Rigid Body | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |
| 1.1.3 | Rotation & Transformation | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |
| 1.1.4 | 经典方法回顾 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Planning Algorithms（教材）](https://lavalle.pl/planning/) | — |

#### 2. 机器人传感器和视觉介绍

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 1.2.1 | 传感器类型 | [Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/)；[RealSense SDK 2.0](https://github.com/realsenseai/librealsense)；[GelSight: High-Resolution Robot Tactile Sensors for Estimating Geometry and Force](https://doi.org/10.3390/s17122762) | — |
| 1.2.2 | 视觉感知任务 | [Szeliski（教材）](https://szeliski.org/Book/)；[BOP 官方基准](https://bop.felk.cvut.cz/) | — |

#### 3. 机器人学习方法介绍

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 1.3.1 | 介绍 | [Deep Learning（教材）](https://www.deeplearningbook.org/)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/) | — |
| 1.3.2 | 监督学习方法 | [Deep Learning（教材）](https://www.deeplearningbook.org/)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298) | — |
| 1.3.3 | 强化学习方法 | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 1.3.4 | 大模型 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762)；[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818) | — |

#### 4. 实践工具

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 1.4.1 | 研发流程 | [ROS 2 官方文档仓](https://github.com/ros2/ros2_documentation)；[MoveIt 官方文档](https://moveit.picknik.ai/main/index.html)；[LeRobot official documentation](https://huggingface.co/docs/lerobot/index) | — |
| 1.4.2 | ROS | [ROS 2 官方文档仓](https://github.com/ros2/ros2_documentation) | — |
| 1.4.3 | 仿真 | [MuJoCo 官方文档](https://mujoco.readthedocs.io/en/stable/)；[Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/main/) | — |
| 1.4.4 | 其它工具 | [MoveIt 官方文档](https://moveit.picknik.ai/main/index.html)；[Open Motion Planning Library](https://ompl.kavrakilab.org/)；[LeRobot official documentation](https://huggingface.co/docs/lerobot/index) | — |

#### 5. 总结和回顾

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 1.5 | 总结和回顾 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |

### 第 2 章：经典规划控制方法

先规划可行轨迹，再考虑闭环稳定性、接触力与抓取约束。

#### 1. 规划算法

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 2.1.1 | 任务规划&路径规划 | [Planning Algorithms（教材）](https://lavalle.pl/planning/)；[Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |
| 2.1.2 | 基于采样的规划算法 | [Planning Algorithms（教材）](https://lavalle.pl/planning/)；[Open Motion Planning Library](https://ompl.kavrakilab.org/) | — |
| 2.1.3 | 基于树结构的方法：RRT系列 | [Rapidly-Exploring Random Trees](https://lavalle.pl/rrt/)；[Sampling-based algorithms for optimal motion planning](https://arxiv.org/abs/1105.1186)；[Open Motion Planning Library](https://ompl.kavrakilab.org/) | — |
| 2.1.4 | 基于图结构的方法：搜索算法 A*和Dijkstra | [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136)；[A Note on Two Problems in Connexion with Graphs](https://doi.org/10.1007/BF01386390)；[Planning Algorithms（教材）](https://lavalle.pl/planning/) | — |
| 2.1.5 | 基于图结构的方法：PRM | [Probabilistic roadmaps for path planning in high-dimensional configuration spaces](https://kavrakilab.org/publications/kavraki-svestka1996probabilistic-roadmaps-for.html)；[Open Motion Planning Library](https://ompl.kavrakilab.org/) | — |
| 2.1.6 | 规划算法扩展 | [CHOMP: Gradient Optimization Techniques for Efficient Motion Planning](https://doi.org/10.1109/ROBOT.2009.5152817)；[Sampling-based algorithms for optimal motion planning](https://arxiv.org/abs/1105.1186)；[Planning Algorithms（教材）](https://lavalle.pl/planning/) | — |
| 2.1.7 | 轨迹生成 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[A New Approach to Time-Optimal Path Parameterization Based on Reachability Analysis](https://arxiv.org/abs/1707.07239) | — |

#### 2. 控制算法

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 2.2.1 | 控制系统 | [Feedback Systems（教材）](https://fbsbook.org/)；[Underactuated Robotics（教材）](https://underactuated.mit.edu/) | — |
| 2.2.2 | PD、PI和PID控制器 | [Feedback Systems（教材）](https://fbsbook.org/)；[Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |
| 2.2.3 | 控制系统分析 | [Feedback Systems（教材）](https://fbsbook.org/)；[Underactuated Robotics（教材）](https://underactuated.mit.edu/) | — |
| 2.2.4 | MPC控制器 | [MPC 教材](https://sites.engineering.ucsb.edu/~jbraw/mpc/)；[Underactuated Robotics（教材）](https://underactuated.mit.edu/) | — |
| 2.2.5 | 力控-导纳控制 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[机器人按摩导纳力控原文](https://revistas.udc.gal/index.php/JA_CEA/article/view/12150)；[Impedance Control: An Approach to Manipulation: Part I—Theory](https://summerschool.stiff-project.org/fileadmin/pdf/Hog1985.pdf) | — |
| 2.2.6 | 力控-阻抗控制 | [Impedance Control: An Approach to Manipulation: Part I—Theory](https://summerschool.stiff-project.org/fileadmin/pdf/Hog1985.pdf)；[Hybrid Position/Force Control of Manipulators](https://ntrs.nasa.gov/citations/19810036682)；[Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |

#### 3. 机器人抓取和操作方法

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 2.3.1 | Manipulation and Grasping | [Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/)；[Mason 抓取力学著作](https://publications.ri.cmu.edu/mechanics-of-robotic-manipulation) | — |
| 2.3.2 | Grasping的挑战 | [Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/)；[Mason 抓取力学著作](https://publications.ri.cmu.edu/mechanics-of-robotic-manipulation) | — |
| 2.3.3 | 抓取问题 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Mason 抓取力学著作](https://publications.ri.cmu.edu/mechanics-of-robotic-manipulation) | — |
| 2.3.4 | Force Closure | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Planning Optimal Grasps](https://doi.org/10.1109/ROBOT.1992.219918) | — |
| 2.3.5 | Form Closure | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Mason 抓取力学著作](https://publications.ri.cmu.edu/mechanics-of-robotic-manipulation) | — |
| 2.3.6 | 抓取方法简单计算流程 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Planning Optimal Grasps](https://doi.org/10.1109/ROBOT.1992.219918) | — |

#### 4. 机器人实用案例

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 2.4.1 | Pick-and-place | [MoveIt Task Constructor tutorial](https://moveit.picknik.ai/main/doc/tutorials/pick_and_place_with_moveit_task_constructor/pick_and_place_with_moveit_task_constructor.html)；[Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/) | — |
| 2.4.2 | 理疗按摩（按图辨读） | [机器人按摩导纳力控原文](https://revistas.udc.gal/index.php/JA_CEA/article/view/12150)；[Impedance Control: An Approach to Manipulation: Part I—Theory](https://summerschool.stiff-project.org/fileadmin/pdf/Hog1985.pdf) | 仅相关原始研究，未识别课程具体案例 |
| 2.4.3 | Insertion & thread removal | [Factory: Fast Contact for Robotic Assembly](https://arxiv.org/abs/2205.03532)；[真实拆卸任务：螺钉旋出](https://www.sciencedirect.com/science/article/pii/S0736584525000869)；[Hybrid Position/Force Control of Manipulators](https://ntrs.nasa.gov/citations/19810036682) | 相关接触装配、螺纹操作研究；未确认课程具体案例 |

### 第 3 章：机器人视觉方法

从相机内外参和点云表征走向物体相对于相机的位姿、数据集和评价。

#### 1. 传感器和标定

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 3.1.1 | 摄像头模型 | [Zhang: A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/)；[OpenCV 标定文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)；[Szeliski（教材）](https://szeliski.org/Book/) | — |
| 3.1.2 | RGB摄像头模型 | [Zhang: A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/)；[OpenCV 标定文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) | — |
| 3.1.3 | 深度摄像头 | [RealSense SDK 2.0](https://github.com/realsenseai/librealsense)；[OpenCV 标定文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) | — |
| 3.1.4 | 力传感器&其它传感器 | [GelSight: High-Resolution Robot Tactile Sensors for Estimating Geometry and Force](https://doi.org/10.3390/s17122762)；[Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/) | — |

#### 2. 神经网络，2D和3D图像处理

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 3.2.1 | 神经网络&深度学习 | [Deep Learning（教材）](https://www.deeplearningbook.org/)；[Gradient-Based Learning Applied to Document Recognition](https://bottou.org/papers/lecun-98h) | — |
| 3.2.2 | 2D特征处理（按图辨读） | [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)；[Szeliski（教材）](https://szeliski.org/Book/) | — |
| 3.2.3 | 2D图像 | [Szeliski（教材）](https://szeliski.org/Book/)；[Gradient-Based Learning Applied to Document Recognition](https://bottou.org/papers/lecun-98h) | — |
| 3.2.4 | 3D Point Cloud Feature | [PointNet](https://arxiv.org/abs/1612.00593)；[PointNet++](https://arxiv.org/abs/1706.02413) | — |
| 3.2.5 | PointNet Application | [PointNet](https://arxiv.org/abs/1612.00593)；[PointNet++](https://arxiv.org/abs/1706.02413) | — |

#### 3. 物体6D位姿估计

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 3.3.1 | 3D位姿估计介绍 | [BOP: Benchmark for 6D Object Pose Estimation](https://arxiv.org/abs/1808.08319)；[Szeliski（教材）](https://szeliski.org/Book/) | — |
| 3.3.2 | 位姿估计方法 | [BOP: Benchmark for 6D Object Pose Estimation](https://arxiv.org/abs/1808.08319)；[A Method for Registration of 3-D Shapes](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf) | — |
| 3.3.3 | 位姿估计数据集 | [BOP 官方基准](https://bop.felk.cvut.cz/)；[BOP: Benchmark for 6D Object Pose Estimation](https://arxiv.org/abs/1808.08319) | — |
| 3.3.4 | 位姿估计指标 | [BOP 官方基准](https://bop.felk.cvut.cz/)；[BOP: Benchmark for 6D Object Pose Estimation](https://arxiv.org/abs/1808.08319) | — |
| 3.3.5 | 传统方法 | [A Method for Registration of 3-D Shapes](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf)；[Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) | — |
| 3.3.6 | Instance-level | [PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes](https://arxiv.org/abs/1711.00199)；[DenseFusion](https://arxiv.org/abs/1901.04780)；[Real-Time Seamless Single Shot 6D Object Pose Prediction (YOLO-6D)](https://arxiv.org/abs/1711.08848) | — |
| 3.3.7 | PoseCNN | [PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes](https://arxiv.org/abs/1711.00199) | — |
| 3.3.8 | DenseFusion | [DenseFusion](https://arxiv.org/abs/1901.04780) | — |
| 3.3.9 | YOLO 6D | [Real-Time Seamless Single Shot 6D Object Pose Prediction (YOLO-6D)](https://arxiv.org/abs/1711.08848) | — |
| 3.3.10 | Category-level | [Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation](https://arxiv.org/abs/1901.02970) | — |
| 3.3.11 | Unseen Object Pose Estimation | [MegaPose: 6D Pose Estimation of Novel Objects via Render & Compare](https://arxiv.org/abs/2212.06870)；[FoundationPose](https://arxiv.org/abs/2312.08344) | — |
| 3.3.12 | Foundation Model | [FoundationPose](https://arxiv.org/abs/2312.08344) | — |
| 3.3.13 | Foundation Pose | [FoundationPose](https://arxiv.org/abs/2312.08344) | — |

### 第 4 章：基于深度学习的抓取

区分平面与空间抓取、几何可行性与物理接触质量，以及多指和语言条件。

#### 1. Grasping Problem

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 4.1 | Grasping Problem | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[Robotic Manipulation（教材）](https://manipulation.csail.mit.edu/)；[Planning Optimal Grasps](https://doi.org/10.1109/ROBOT.1992.219918) | — |

#### 2. 2D Planar Grasping

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 4.2.1 | GG-CNN | [GG-CNN 原论文](https://arxiv.org/abs/1804.05172) | — |
| 4.2.2 | GR-ConvNet | [Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network](https://arxiv.org/abs/1909.04810) | — |
| 4.2.3 | NBMOD | [NBMOD: Find It and Grasp It in Noisy Background](https://arxiv.org/abs/2306.10265) | — |
| 4.2.4 | Grasp-Det-Seg | [Grasp-Det-Seg 作者代码](https://github.com/stefan-ainetter/grasp_det_seg_cnn) | — |
| 4.2.5 | 2D Planar Grasping Dataset & Metrics | [Deep Learning for Detecting Robotic Grasps](https://arxiv.org/abs/1301.3592)；[Jacquard: A Large Scale Dataset for Robotic Grasp Detection](https://arxiv.org/abs/1803.11469)；[GG-CNN 原论文](https://arxiv.org/abs/1804.05172) | — |

#### 3. 6DoF Grasping Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 4.3.1 | 6DoF Grasping Pipeline | [Grasp Pose Detection in Point Clouds](https://arxiv.org/abs/1706.09911)；[6-DOF GraspNet](https://arxiv.org/abs/1905.10520)；[GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://graspnet.net/) | — |
| 4.3.2 | 6DoF GraspNet | [6-DOF GraspNet](https://arxiv.org/abs/1905.10520) | — |
| 4.3.3 | 6DoF Grasping Dataset | [GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://graspnet.net/) | — |
| 4.3.4 | 6DoF Grasping Metrics | [GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://graspnet.net/)；[6-DOF GraspNet](https://arxiv.org/abs/1905.10520) | — |

#### 4. Other Applications

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 4.4.1 | Visuomotor Policy for Grasping | [QT-Opt](https://arxiv.org/abs/1806.10293)；[GG-CNN 原论文](https://arxiv.org/abs/1804.05172) | — |
| 4.4.2 | Bin-picking and Cluttered Environment | [QT-Opt](https://arxiv.org/abs/1806.10293)；[Dex-Net 2.0: Deep Learning to Plan Robust Grasps](https://arxiv.org/abs/1703.09312) | — |
| 4.4.3 | Language Guided Grasping | [CLIPort](https://arxiv.org/abs/2109.12098)；[RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817) | — |

#### 5. Dex Grasping

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 4.5.1 | Dexterous & Multi-finger Grasping | [DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects](https://arxiv.org/abs/2210.02697)；[Learning Dexterous In-Hand Manipulation](https://arxiv.org/abs/1808.00177) | — |
| 4.5.2 | Summary of Grasp Learning | [GG-CNN 原论文](https://arxiv.org/abs/1804.05172)；[GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://graspnet.net/)；[DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects](https://arxiv.org/abs/2210.02697) | — |

### 第 5 章：模仿学习

从监督拟合走向在线纠偏、逆强化学习、生成式时序策略。

#### 1. Recap

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.1 | Recap | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298) | — |

#### 2. Intro to Imitation Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.2.1 | Imitation Learning | [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298) | — |
| 5.2.2 | MDP | [Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |

#### 3. Behavior Cloning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.3.1 | Behavior Cloning | [RoboMimic 原论文](https://arxiv.org/abs/2108.03298)；[ALVINN](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) | — |
| 5.3.2 | Dataset and Evaluation | [RoboMimic 原论文](https://arxiv.org/abs/2108.03298)；[BridgeData V2: A Dataset for Robot Learning at Scale](https://arxiv.org/abs/2308.12952) | — |
| 5.3.3 | Behavior Cloning Results | [RoboMimic 原论文](https://arxiv.org/abs/2108.03298)；[ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705) | — |
| 5.3.4 | Covariate Shift | [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)；[SMILe 原论文](https://proceedings.mlr.press/v9/ross10a.html) | — |

#### 4. Interactive Imitation Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.4.1 | Interactive Expert | [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)；[Yell At Your Robot: Improving On-the-Fly from Language Corrections](https://yay-robot.github.io/) | — |
| 5.4.2 | Sequential Learning Reductions | [SMILe 原论文](https://proceedings.mlr.press/v9/ross10a.html)；[DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html) | — |
| 5.4.3 | DAgger | [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html) | — |
| 5.4.4 | SMILe | [SMILe 原论文](https://proceedings.mlr.press/v9/ross10a.html) | — |
| 5.4.5 | IL with privileged teacher | [Learning by Cheating](https://arxiv.org/abs/1912.12294) | — |

#### 5. Inverse Reinforcement Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.5.1 | MDP: Overview | [Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 5.5.2 | Inverse RL | [Algorithms for Inverse Reinforcement Learning](https://ai.stanford.edu/~ang/papers/icml00-irl.pdf) | — |

#### 6. Other Methods and Discussions

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 5.6.1 | IL with sequence information | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298) | — |
| 5.6.2 | IL with generative model | [Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137)；[ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476) | — |
| 5.6.3 | GAIL: Generative Adversarial IL | [Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476) | — |

### 第 6 章：强化学习方法

先学 MDP 与 Bellman 递推，再分值函数、策略梯度、actor-critic、离线和模型式路线。

#### 1. 强化学习简介

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.1.1 | MDP和POMDP | [Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887)；[Planning and Acting in Partially Observable Stochastic Domains](https://doi.org/10.1016/S0004-3702(98)00023-X)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.1.2 | RL Overview | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.1.3 | Value Function | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) | — |
| 6.1.4 | Value Iteration | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) | — |
| 6.1.5 | Policy Iteration | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Puterman（MDP 教材）](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) | — |
| 6.1.6 | RL Algorithms | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |

#### 2. Q Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.2.1 | Value based Method | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Q-learning](https://doi.org/10.1007/BF00992698) | — |
| 6.2.2 | Fitted Q Iteration | [Tree-Based Batch Mode Reinforcement Learning](https://jmlr.org/papers/v6/ernst05a.html) | — |
| 6.2.3 | Q Learning | [Q-learning](https://doi.org/10.1007/BF00992698)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.2.4 | DQN | [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236) | — |
| 6.2.5 | Q Learning for Robotic Applications | [QT-Opt](https://arxiv.org/abs/1806.10293) | — |

#### 3. Policy Learning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.3.1 | Policy Gradient | [Policy Gradient 原论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.3.2 | Policy Evaluation and Gradient | [Policy Gradient 原论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.3.3 | REINFORCE Algorithm | [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696) | — |
| 6.3.4 | Understand Policy Gradient | [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)；[Policy Gradient 原论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.3.5 | Baseline | [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)；[Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.3.6 | On Policy PG | [Policy Gradient 原论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)；[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | — |
| 6.3.7 | Off Policy and Importance Sampling | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html) | — |
| 6.3.8 | DDPG | [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971) | — |
| 6.3.9 | Robotics Applications with PG | [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971)；[Learning Dexterous In-Hand Manipulation](https://arxiv.org/abs/1808.00177) | — |

#### 4. Actor-Critic

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.4.1 | Actor Critic | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Policy Gradient 原论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) | — |
| 6.4.2 | A3C: Asynchronous Advantage Actor Critic | [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783) | — |
| 6.4.3 | GAE: General Advantage Estimation | [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) | — |
| 6.4.4 | Robotics Applications | [Soft Actor-Critic](https://arxiv.org/abs/1801.01290)；[Learning Dexterous In-Hand Manipulation](https://arxiv.org/abs/1808.00177) | — |

#### 5. Offline RL and Inverse RL

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.5.1 | Recap | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Algorithms for Inverse Reinforcement Learning](https://ai.stanford.edu/~ang/papers/icml00-irl.pdf) | — |
| 6.5.2 | Offline RL | [Offline Reinforcement Learning: Tutorial, Review, and Perspectives](https://arxiv.org/abs/2005.01643)；[Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779) | — |
| 6.5.3 | Robotic Applications | [QT-Opt](https://arxiv.org/abs/1806.10293)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298)；[Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779) | — |

#### 6. Other Methods and Discussions

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 6.6.1 | Other Algorithms | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)；[Soft Actor-Critic](https://arxiv.org/abs/1801.01290) | — |
| 6.6.2 | Model-Based RL | [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603)；[Underactuated Robotics（教材）](https://underactuated.mit.edu/) | — |
| 6.6.3 | Discussions | [Sutton & Barto（教材）](http://incompleteideas.net/book/the-book-2nd.html)；[Offline Reinforcement Learning: Tutorial, Review, and Perspectives](https://arxiv.org/abs/2005.01643)；[Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603) | — |

### 第 7 章：具身智能：VLA与VLM模型

分别理解模型结构、动作生成、高层规划、机器人数据、评价指标和部署。

#### 1. 简介

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.1.1 | VLA and VLM&LLM + visuomotor policy | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)；[Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691)；[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | — |
| 7.1.2 | Vision-Language-Action | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)；[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) | — |
| 7.1.3 | VLM/LLM + Visuomotor Policy | [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691)；[PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)；[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753) | — |

#### 2. Transformers and Generative Model

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.2.1 | Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | — |
| 7.2.2 | Transformer Implementation | [PyTorch Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)；[Attention Is All You Need](https://arxiv.org/abs/1706.03762) | — |
| 7.2.3 | Transformer Variant | [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)；[End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) | — |
| 7.2.4 | Generative Model | [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)；[Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)；[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) | — |
| 7.2.5 | VAE | [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)；[Learning Structured Output Representation using Deep Conditional Generative Models](https://proceedings.neurips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) | — |
| 7.2.6 | Diffusion Model | [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) | — |
| 7.2.7 | DDPM implementation | [DDPM official implementation](https://github.com/hojonathanho/diffusion)；[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) | — |
| 7.2.8 | Training a Diffusion Model | [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[DDPM official implementation](https://github.com/hojonathanho/diffusion) | — |

#### 3. ACT & Variants、Diffusion Policy

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.3.1 | Visuomotor Policy: ACT and Diffusion Policy | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | — |
| 7.3.2 | Recap ACT: VAE + Transformer + IL | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)；[Attention Is All You Need](https://arxiv.org/abs/1706.03762) | — |
| 7.3.3 | ACT: VAE + Transformer + IL | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[ACT official implementation](https://github.com/tonyzhaozh/act) | — |
| 7.3.4 | ACT vs Autonomous Driving | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316) | 仅提供对照的原始研究，不代表自动驾驶方法等同于ACT |
| 7.3.5 | Auto Regressive and Non-autoregressive Decoder | [Attention Is All You Need](https://arxiv.org/abs/1706.03762)；[ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705) | — |
| 7.3.6 | ALOHA Unleashed: ACT + Diffusion | [ALOHA Unleashed: A Simple Recipe for Robot Dexterity](https://aloha-unleashed.github.io/)；[ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | 原论文使用扩散Transformer；不等同于ACT本身含扩散 |
| 7.3.7 | Mobile ALOHA | [Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation](https://mobile-aloha.github.io/) | — |
| 7.3.8 | YAY | [Yell At Your Robot: Improving On-the-Fly from Language Corrections](https://yay-robot.github.io/) | — |
| 7.3.9 | Diffusion Policy | [Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | — |
| 7.3.10 | DP Training, DP Unet Model, DP Inference | [Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137)；[Diffusion Policy official implementation](https://github.com/real-stanford/diffusion_policy)；[U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) | — |
| 7.3.11 | More on Diffusion Policy and Policy Learning | [Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137)；[Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)；[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) | — |
| 7.3.12 | ACT and Diffusion Policy | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | — |

#### 4. VLM & LLM for Planning

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.4.1 | Microsoft ChatGPT for Robot Series | [Microsoft ChatGPT for Robotics](https://www.microsoft.com/en-us/research/articles/chatgpt-for-robotics/)；[PromptCraft](https://github.com/microsoft/PromptCraft-Robotics) | — |
| 7.4.2 | Microsoft LLM for Robot Series | [Microsoft ChatGPT for Robotics](https://www.microsoft.com/en-us/research/articles/chatgpt-for-robotics/)；[PromptCraft](https://github.com/microsoft/PromptCraft-Robotics) | 图中未给出具体系列条目；以微软原研究与官方项目为入口 |
| 7.4.3 | SayCan | [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691) | — |
| 7.4.4 | Code as Policy | [Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753) | — |
| 7.4.5 | LLM for Robotics: Code as Policy | [Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753)；[Code as Policies project](https://code-as-policies.github.io/) | — |
| 7.4.6 | Chain of Thoughts | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) | — |
| 7.4.7 | Robotic Planning with CoT | [Robotic Control via Embodied Chain-of-Thought Reasoning](https://proceedings.mlr.press/v270/zawalski25a.html)；[AutoTAMP: Autoregressive Task and Motion Planning with LLMs As Translators and Checkers](https://arxiv.org/abs/2306.06531) | — |
| 7.4.8 | Others: LLM as Translator and Checker, LLM for PDDL, PaLM-E | [AutoTAMP: Autoregressive Task and Motion Planning with LLMs As Translators and Checkers](https://arxiv.org/abs/2306.06531)；[LLM+P: Empowering Large Language Models with Optimal Planning Proficiency](https://arxiv.org/abs/2304.11477)；[PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378) | — |
| 7.4.9 | 总结 | [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691)；[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753)；[AutoTAMP: Autoregressive Task and Motion Planning with LLMs As Translators and Checkers](https://arxiv.org/abs/2306.06531)；[PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378) | — |

#### 5. VLA: RT1, RT2, Octo and OpenVLA

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.5.1 | 简介 | [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)；[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818) | — |
| 7.5.2 | RT-1 & Sample Code | [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)；[RT-1 code](https://github.com/google-research/robotics_transformer) | — |
| 7.5.3 | RT-2 | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818) | — |
| 7.5.4 | Other RT Series: RT-X/RT-H/Auto RT | [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864)；[RT-H: Action Hierarchies using Language](https://arxiv.org/abs/2403.01823)；[AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents](https://arxiv.org/abs/2401.12963) | — |
| 7.5.5 | Octo Repo | [Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213)；[Octo open source policy](https://github.com/octo-models/octo) | — |
| 7.5.6 | OpenVLA Repo/Code/Config | [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)；[OpenVLA source](https://github.com/openvla/openvla) | — |
| 7.5.7 | VLA小结（1） | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)；[Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213)；[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) | — |

#### 6. VLA: RDT, Pi0 and Others

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.6.1 | RDT-Model | [RDT-1B 原论文](https://arxiv.org/abs/2410.07864) | — |
| 7.6.2 | RDT-Unified Action Space, Training and Data, Evaluation | [RDT-1B 原论文](https://arxiv.org/abs/2410.07864) | — |
| 7.6.3 | RDT-Code | [RoboticsDiffusionTransformer](https://github.com/thu-ml/RoboticsDiffusionTransformer) | — |
| 7.6.4 | Pi0-Model | [π0 原论文](https://arxiv.org/abs/2410.24164) | — |
| 7.6.5 | Pi0-Training and Data, Evaluation, Open Source | [π0 原论文](https://arxiv.org/abs/2410.24164)；[openpi 官方代码](https://github.com/Physical-Intelligence/openpi) | — |
| 7.6.6 | Pi0-Model Code | [openpi 官方代码](https://github.com/Physical-Intelligence/openpi) | — |
| 7.6.7 | VLA小结 | [RDT-1B 原论文](https://arxiv.org/abs/2410.07864)；[π0 原论文](https://arxiv.org/abs/2410.24164)；[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) | — |

#### 7. Dataset and Benchmark

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.7.1 | Minari and D4RL | [Minari documentation](https://minari.farama.org/)；[D4RL: Datasets for Deep Data-Driven Reinforcement Learning](https://arxiv.org/abs/2004.07219) | — |
| 7.7.2 | OXE: Open-X Embodiment Dataset | [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864)；[Open X-Embodiment official project](https://robotics-transformer-x.github.io/) | — |
| 7.7.3 | Other Dataset | [BridgeData V2: A Dataset for Robot Learning at Scale](https://arxiv.org/abs/2308.12952)；[DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](https://arxiv.org/abs/2403.12945)；[LeRobot official documentation](https://huggingface.co/docs/lerobot/index) | — |
| 7.7.4 | Sim to Real | [Domain Randomization](https://arxiv.org/abs/1703.06907)；[Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/main/) | — |
| 7.7.5 | Evaluation | [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310)；[RLBench: The Robot Learning Benchmark & Learning Environment](https://arxiv.org/abs/1909.12271)；[RoboMimic 原论文](https://arxiv.org/abs/2108.03298) | — |

#### 8. 总结

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 7.8.1 | 通用机器人学习 | [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864)；[Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213)；[π0 原论文](https://arxiv.org/abs/2410.24164) | — |
| 7.8.2 | Key Components | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)；[π0 原论文](https://arxiv.org/abs/2410.24164) | — |
| 7.8.3 | VLM/LLM Planning + Visuomotor Policy | [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691)；[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753)；[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137) | — |
| 7.8.4 | Vision-Language-Action | [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)；[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)；[π0 原论文](https://arxiv.org/abs/2410.24164) | — |

### 第 8 章：工程经验和总结展望

把策略动作变成满足运动学、轨迹连续性、执行时序约束的实际控制命令。

#### 1. 后处理&传统方法优化

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 8.1.1 | Action Chunk平滑轨迹 | [ACT / ALOHA 原论文](https://arxiv.org/abs/2304.13705)；[RTC 原论文](https://arxiv.org/abs/2506.07339) | — |
| 8.1.2 | 笛卡尔位姿轨迹优化（按图辨读） | [CHOMP: Gradient Optimization Techniques for Efficient Motion Planning](https://doi.org/10.1109/ROBOT.2009.5152817)；[A New Approach to Time-Optimal Path Parameterization Based on Reachability Analysis](https://arxiv.org/abs/1707.07239)；[Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/) | — |
| 8.1.3 | IK解算和轨迹追踪 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[MoveIt 官方文档](https://moveit.picknik.ai/main/index.html)；[Underactuated Robotics（教材）](https://underactuated.mit.edu/) | — |

#### 2. 总结&展望

| 编号 | 知识点 | 原论文 / 作者教材 / 官方入口 | 补充说明 |
|---|---|---|---|
| 8.2 | 总结&展望 | [Modern Robotics（教材）](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)；[RTC 原论文](https://arxiv.org/abs/2506.07339)；[π0 原论文](https://arxiv.org/abs/2410.24164) | — |

## 核对边界与建议

- 每个编号条目至少一个外部一手入口；具名方法优先首发论文，实践与实现条目优先官方文档或作者仓库。图中总结、Overview 等条目使用该节的教材与代表研究，不臆造新论文。
- 资料入口检查基于标题/摘要元数据、作者机构或项目文档、出版者 DOI 注册记录；部分早期论文出版者网页受访问限制，已用作者机构/原论文 PDF 或登记记录替换或核验。没有宣称 136 个资料均已全文通读。
- 三处小字按图辨读；理疗按摩、Insertion & thread removal 等课程具体案例来源与 Microsoft 系列的完整课件身份未核实。相关研究的入口仍可用于该知识点。
- 图中 ALOHA Unleashed 的“ACT + Diffusion”是目录文字，不应误读为 ACT 本身使用扩散模型；论文分别核对。
- 后续若要逐篇升格为论文实体，先查重，再按仓库单篇论文原文通读与源码核验流程独立入库。

## 参考来源

- [深蓝学院官方公开课纲（敬巍）](https://www.shenlanxueyuan.com/course/937) · [原课纲归档](../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md)
- [课程目录资料归档、逐条资料 ID 和书目信息](../../sources/courses/robot-grasp-learning-outline-2026-12-31.md)
- [作者教材 Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/)
- [作者教材 Robotic Manipulation](https://manipulation.csail.mit.edu/)
- [作者教材 Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)

