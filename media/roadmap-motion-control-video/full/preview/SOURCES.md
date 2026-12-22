# 逐章资料与复算入口

章节时间为视频内时间。L 标记知识章节，M 标记动手练习，T 标记实际验证到了哪一步。片中已解释主干概念，以下链接供复算与延伸阅读。

## 00:00:00 · 01  从门口出发，把红方块放进绿框

知识章节 开场　·　动手练习 M00

- [主路线与先修](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-map) · 模块依赖
- [验收等级](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#practice-evidence) · 证据范围
- [全栈项目](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-m12) · 独立核验与三份回放
- [取放程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/manipulation.py) · 物体状态及重试

## 00:01:25 · 02  从抓空看懂反馈

知识章节 全景　·　动手练习 M00 → M08

- [取放程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/manipulation.py) · 物体状态及重试
- [技术栈全景](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md) · 双足控制链
- [反馈模型](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/walk.py) · 时序示例

## 00:02:43 · 03  从门口到桌边，定位、规划和控制

知识章节 L−1　·　动手练习 M00

- [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) · 定位与建图
- [Nav2 Planner](https://github.com/ros-navigation/navigation2/blob/main/nav2_planner/README.md) · 可行路径
- [Nav2 Controller](https://github.com/ros-navigation/navigation2/blob/main/nav2_controller/README.md) · 路径跟踪
- [技术栈全景](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md) · 双足控制链
- [Modern Robotics §3.2.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-2-1-rotation-matrices-part-1-of-2/) · 旋转矩阵各列与逆旋转

## 00:04:26 · 04  从桌角到方块，把位置说清楚

知识章节 L0　·　动手练习 M01

- [Modern Robotics §3.2.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-2-1-rotation-matrices-part-1-of-2/) · 旋转矩阵各列与逆旋转
- [Modern Robotics §3.3.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-1-homogeneous-transformation-matrices/) · 位姿、齐次坐标和变换顺序
- [Modern Robotics §9.1–9.2](https://modernrobotics.northwestern.edu/nu-gm-book-resource/9-1-and-9-2-point-to-point-trajectories-part-1-of-2/) · 沿固定轴旋转并保持刚体形状
- [OSQP 基本问题](https://osqp.org/docs/) · 目标函数和约束
- [NIST 国际单位制词头](https://www.nist.gov/pml/owm/metric-si-prefixes) · 厘米与米的换算

## 00:07:40 · 05  让肩膀和手腕把手送到方块旁

知识章节 L1　·　动手练习 M01 / M02

- [AgileX PiPER 固定版模型](https://github.com/agilexrobotics/Piper_ros/blob/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description/urdf/piper_description.urdf) · 关节轴、限位与夹爪基座
- [Modern Robotics 第六章](https://modernrobotics.northwestern.edu/nu-gm-book-resource/inverse-kinematics-of-open-chains/) · 正逆运动学及平面双杆解数
- [Modern Robotics §5.1.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-1-1-space-jacobian/) · 雅可比矩阵各列及参考系
- [Modern Robotics §4.1.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/4-1-1-product-of-exponentials-formula-in-the-space-frame/) · 转轴、初始位姿与变换连乘
- [Modern Robotics §5.3](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-3-singularities/) · 奇异位形和速度方向

## 00:10:47 · 06  从手里的方块到脚下的支撑

知识章节 L2　·　动手练习 M02 / M03

- [MIT 多体动力学与接触](https://underactuated.mit.edu/multibody.html) · 正逆动力学、广义力、库仑摩擦
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 浮动基建模所用的二十九个关节
- [Modern Robotics §5.2](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-2-statics-of-open-chains/) · 功率与雅可比转置
- [Modern Robotics §3.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-4-wrenches/) · 力与力矩的变换及功率不变性
- [接触辅助估计源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/estimation.py#L49-L123) · 惯性观测、相对脚速与滑移降权

## 00:14:04 · 07  用刚才的偏差修正下一步

知识章节 L3　·　动手练习 M04

- [Modern Robotics §11.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/) · 单关节力矩反馈与执行限制
- [Modern Robotics §11.4 第二部分](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-2-of-3/) · 持续误差与积分反馈
- [MIT 线性二次调节器](https://underactuated.mit.edu/lqr.html) · 线性模型与二次代价反馈
- [MIT 机械臂控制](https://manipulation.mit.edu/force.html) · 重力补偿与接触阻抗
- [M04 反馈控制练习](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m04) · 力矩限幅、采样和导纳

## 00:17:24 · 08  穿过教室，停在合适的地方

知识章节 L4　·　动手练习 M05

- [MIT 双足机器人与空间动量](https://underactuated.mit.edu/humanoids.html) · 支撑、质心运动与全身模型的区别
- [Englsberger 与 Ott，式 1–4](https://elib.dlr.de/79926/1/JohannesEnglsberger_HumanoidsPaper_2012.pdf#page=2) · 恒高倒立摆的两个水平方向
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 关节数和足部几何
- [教学程序 walk.py](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py#L8-L98) · 支点更新周期、右脚摆动与落地
- [TSID 力矩恢复源码](https://github.com/stack-of-tasks/tsid/blob/c1d15c88a6bccbd6790bc1070e0ca28b4ef3f2f3/src/formulations/inverse-dynamics-formulation-acc-force.cpp#L402-L414) · 选出加速度与接触力，再算力矩

## 00:19:43 · 09  同样站在左脚上，快走更难停

知识章节 L4.1　·　动手练习 M05

- [Sardain 与 Bessonnet，2004](https://doi.org/10.1109/TSMCA.2004.832811) · 共面接触与零力矩点
- [Kajita 等，2003](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf) · 固定高度下质心与压力中心的关系
- [Englsberger 与 Ott，2012](https://elib.dlr.de/79926/1/JohannesEnglsberger_HumanoidsPaper_2012.pdf) · 捕获点方程
- [Englsberger 等，2013](https://elib.dlr.de/87255/1/IROS_2013_FinalSubmission_JEnglsberger.pdf) · 位置和速度合成的发散分量
- [Unitree G1 与仓库步行实验](https://github.com/ImChong/Robotics_Notebooks/blob/5ec13d8599eb124b191d7a000bb4215caffb9cef/media/roadmap-motion-control-video/l41/SOURCES.md) · URDF、仿真与验收

## 00:22:38 · 10  摆动手臂，身体也会跟着转

知识章节 L4.2　·　动手练习 M05

- [MIT 空间动量与质心动力学](https://underactuated.mit.edu/humanoids.html) · 整机动量、外力和全身约束
- [Modern Robotics §3.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-4-wrenches/) · 力的作用线和关于参考点的力矩
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 模型关节和连杆
- [MIT 多体动力学](https://underactuated.mit.edu/multibody.html) · 外力与全身动力学

## 00:25:32 · 11  计划看好几步，执行先走一步

知识章节 L4.3　·　动手练习 M05

- [OSQP 模型预测控制示例](https://osqp.org/docs/examples/mpc.html) · 初态等式、滚动执行与约束更新
- [MIT 双足机器人与空间动量](https://underactuated.mit.edu/humanoids.html) · 接触受力与动量变化
- [MIT 轨迹优化](https://underactuated.mit.edu/trajopt.html) · 滚动时域与轨迹优化、约束和多条路线
- [Modern Robotics §9.1–9.2](https://modernrobotics.northwestern.edu/nu-gm-book-resource/9-1-and-9-2-point-to-point-trajectories-part-1-of-2/) · 路径和轨迹的区别
- [ROS 2 控制器管理器](https://control.ros.org/rolling/doc/ros2_control/controller_manager/doc/userdoc.html) · 回退控制器和接口可用条件

## 00:28:53 · 12  先稳住身体，再伸手去拿方块

知识章节 L4.4　·　动手练习 M05

- [MIT 多体动力学与接触](https://underactuated.mit.edu/multibody.html) · 接触加速度、单边约束和滑动条件
- [TSID 力矩恢复源码](https://github.com/stack-of-tasks/tsid/blob/c1d15c88a6bccbd6790bc1070e0ca28b4ef3f2f3/src/formulations/inverse-dynamics-formulation-acc-force.cpp#L402-L414) · 选出加速度与接触力，再算力矩
- [运动控制路线 L4.4](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#l44-tsid--whole-body-control) · 硬约束、任务优先级与加权代价
- [OSQP 基本问题](https://osqp.org/docs/) · 二次目标与线性约束
- [ROS 2 控制器管理器](https://control.ros.org/rolling/doc/ros2_control/controller_manager/doc/userdoc.html) · 回退控制器和接口可用条件

## 00:32:08 · 13  让机器人在电脑里练习走到桌边

知识章节 L5.0–5.1　·　动手练习 M06 / M07

- [OpenAI 强化学习基础](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · 状态、观测、策略、回报与价值
- [Schulman 等，广义优势估计，第 2、3 节](https://arxiv.org/pdf/1506.02438) · 按价值基准估计动作优势
- [OpenAI PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · 正负优势的裁剪方向与早停
- [运动控制路线 M06、M07](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m06) · 策略的观测、估计及训练接口

## 00:35:34 · 14  从一小步到膝盖转动

知识章节 L5.2　·　动手练习 M07

- [legged_gym 关节控制源码](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L326-L346) · 动作缩放、位置反馈及力矩裁限
- [Rudin 等，Learning to Walk in Minutes](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf) · 四足并行规模、训练硬件和地形
- [运动控制路线 M07](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m07) · 速度与动作跟踪的分项验收
- [Unitree G1 模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L159-L165) · 左膝关节轴和角度范围

## 00:38:07 · 15  看人示范，学着抓红方块

知识章节 L5.3　·　动手练习 M06 → M07

- [Ross 等，DAgger 定理 2.1 与算法 3.1](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · 行为克隆与迭代补标
- [Peng 等，DeepMimic](https://arxiv.org/pdf/1804.02717) · 关节与足端的参考动作评分
- [Peng 等，AMP](https://arxiv.org/pdf/2104.02180) · 状态转移判别、任务分与风格分
- [运动控制路线 M06](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m06) · 按原始录像分组与闭环实验

## 00:40:50 · 16  腿长不同，同一步也会走样

知识章节 L5.4　·　动手练习 M07

- [G1 迈步动画原始程序](https://github.com/ImChong/Robotics_Notebooks/blob/5ec13d859/media/roadmap-motion-control-video/l41/g1/render.py#L77-L144) · 摆脚参考与固定支撑脚演示
- [Unitree G1 关节描述](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L159-L165) · 左膝转轴和角度限位
- [Modern Robotics 第六章](https://modernrobotics.northwestern.edu/nu-gm-book-resource/inverse-kinematics-of-open-chains/) · 从足端位姿反求关节角
- [MIT 双足机器人动力学](https://underactuated.mit.edu/humanoids.html) · 质心运动与零力矩点的关系
- [运动控制路线 L5.4](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#l54-动作重定向) · 参考轨迹筛选及动力学跟踪验收

## 00:43:29 · 17  最后只差零点一毫米，途中却走偏了

知识章节 L6　·　动手练习 M08

- [共用步行仿真源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py) · 观测缓存、扰动、限幅与学习策略
- [仿真回归与验收程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/run.py) · 阈值、种子和同条件比较
- [Tan 等，Sim-to-Real](https://arxiv.org/pdf/1804.10332) · 延迟建模及训练参数随机化
- [运动控制路线 M08](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m08) · 观测对齐、留出测试与部署边界

## 00:46:58 · 18  到桌边，认出方块再抓稳放好

知识章节 L7　·　动手练习 M09

- [MIT 机器人操作，第 4 章](https://manipulation.mit.edu/pose.html) · 深度、像素与物体位姿估计
- [OpenCV 相机标定教程](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) · 已知尺寸棋盘格和多视角标定
- [二维取放核验源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/manipulation.py) · 臂展、容差、提起、偏放与重试
- [ROS 2 官方文档 Topics](https://github.com/ros2/ros2_documentation/blob/533f2adfb700d604c88404bedeae56f58b207015/source/ROS-Framework/interfaces/About-Topics.rst) · 图像的发布与订阅
- [ROS 2 官方文档 Actions](https://github.com/ros2/ros2_documentation/blob/533f2adfb700d604c88404bedeae56f58b207015/source/ROS-Framework/interfaces/About-Actions.rst) · 发送目标、反馈进度、返回结果

## 00:50:24 · 19  从一句「拿红的」找到桌上的方块

知识章节 L8　·　动手练习 M10

- [Transformer 原论文 §3](https://arxiv.org/pdf/1706.03762) · 查询、键、值与缩放点积
- [ViT 原论文 §3.1](https://arxiv.org/pdf/2010.11929) · 图像分块、投影与位置编码
- [π₀ 原论文第 5 页](https://arxiv.org/pdf/2410.24164) · 视觉、语言和本体状态输入
- [PyTorch Softmax](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Softmax.html) · 指数归一化与手算示例

## 00:53:44 · 20  绕开水壶，生成一串连贯的动作

知识章节 L9　·　动手练习 M10

- [Diffusion Policy 图 2](https://arxiv.org/pdf/2303.04137) · 去噪和滚动执行
- [Flow Matching §3–4](https://arxiv.org/pdf/2210.02747) · 速度场与条件插值
- [Rectified Flow 图 2](https://arxiv.org/pdf/2209.03003) · 插值路线与生成路线
- [DiT 原论文图 3](https://arxiv.org/pdf/2212.09748) · 扩散变换器与条件输入
- [GR00T N1 图 3](https://arxiv.org/html/2503.14734v1) · 动作生成中的交叉注意力

## 00:56:37 · 21  方块一动，机器人就得边看边抓

知识章节 L10　·　动手练习 M10

- [π₀ 原论文第 5 页](https://arxiv.org/pdf/2410.24164#page=5) · 动作专家和五十步动作块
- [π₀ 附录 D 与表 I](https://arxiv.org/pdf/2410.24164#page=16) · 平台频率与机载推理计时
- [GR00T N1 §2](https://arxiv.org/html/2503.14734v1) · 双系统、动作块与推理硬件
- [π₀.₅ 官方说明](https://www.pi.website/blog/pi05) · 异构数据共训与子任务
- [主路线 M10](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-m10) · 目标切换与过期动作验收

## 00:59:36 · 22  先预测抓取，再检查方块有没有跟着走

知识章节 L11　·　动手练习 M11

- [Deep Visual Foresight](https://arxiv.org/pdf/1610.00696) · 按动作预测未来画面与规划
- [MuJoCo 计算文档](https://mujoco.readthedocs.io/en/stable/computation/index.html) · 接触检测与接触力模型
- [Cosmos Transfer1](https://github.com/nvidia-cosmos/cosmos-transfer1) · 深度和轮廓条件下的视频生成
- [取放脚本 run_task](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/manipulation.py) · 固定基座、偏抓与独立核验
- [主路线 M11](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-m11) · 移动目标的预测与决策对照

## 01:02:37 · 23  查清指令迟到的原因，再接到机器人上

知识章节 L12　·　动手练习 M08

- [实时控制练习源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/realtime.py) · 异步调度、接管与回退复跑
- [ONNX Runtime 官方示例](https://onnxruntime.ai/docs/tutorials/accelerate-pytorch/pytorch.html) · 模型导出与推理
- [TensorRT 精度文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html) · 浮点降精度与整数量化
- [主路线部署与验证](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#physical-ai-l12-deployment) · 频率衔接、抖动与输出核对
- [π₀ 原论文附录 D](https://arxiv.org/pdf/2410.24164#page=16) · 动作与模型更新节拍

## 01:06:06 · 24  从第一步到松手，连起来看一次

知识章节 收尾　·　动手练习 M12

- [全栈项目](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-m12) · 独立核验与三份回放
- [取放程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/manipulation.py) · 物体状态及重试
- [共用步行仿真源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py) · 最后几步的实际位置和观测时刻
- [验收等级](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#practice-evidence) · 证据范围
