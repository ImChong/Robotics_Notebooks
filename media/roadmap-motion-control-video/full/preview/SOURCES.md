# 逐章资料与复算入口

章节时间为视频内时间。取放故障与步行回放来自仓库样例，模型示意和论文实验在各章分别标注。

## 00:00:00 · 01  开场  只差 0.10 毫米，为什么没过？

- [步行教学模型](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/walk.py) · 支撑与反馈
- [验收入口](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/run.py) · 固定种子与判据
- [首次复跑](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/README.md) · 命令与输出
- [全栈主路线](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md) · 任务范围与章节

## 00:02:27 · 02  全景  三条入口，共用一次验证

- [主路线与先修](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-map) · 模块依赖
- [入门与结业](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-entry) · 三种入口
- [验收等级](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#practice-evidence) · 证据范围
- [复跑实验](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/README.md) · 步行与抓放

## 00:05:37 · 03  L−1  定位、规划和控制各回答什么？

- [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) · 定位与建图
- [Nav2 Planner](https://github.com/ros-navigation/navigation2/blob/main/nav2_planner/README.md) · 可行路径
- [Nav2 Controller](https://github.com/ros-navigation/navigation2/blob/main/nav2_controller/README.md) · 路径跟踪
- [技术栈全景](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md) · 双足控制链
- [反馈模型](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/walk.py) · 时序示例

## 00:08:25 · 04  L0  平移时，为什么方向箭头不变？

- [Modern Robotics §3.2.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-2-1-rotation-matrices-part-1-of-2/) · 旋转矩阵各列与逆旋转
- [Modern Robotics §3.3.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-1-homogeneous-transformation-matrices/) · 位姿、齐次坐标和变换顺序
- [AgileX PiPER 模型](https://github.com/agilexrobotics/Piper_ros/blob/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description/urdf/piper_description.urdf) · 夹爪几何与关节层级
- [ROS REP 103](https://raw.githubusercontent.com/ros-infrastructure/rep/master/rep-0103.rst) · 长度与角度的单位约定
- [NIST 国际单位制词头](https://www.nist.gov/pml/owm/metric-si-prefixes) · 毫米和米的换算

## 00:11:13 · 05  L1  同转九十度，为什么一个点没动？

- [AgileX PiPER 固定版模型](https://github.com/agilexrobotics/Piper_ros/blob/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description/urdf/piper_description.urdf) · 关节轴、限位、夹爪基座及差分算例
- [Modern Robotics 第六章](https://modernrobotics.northwestern.edu/nu-gm-book-resource/inverse-kinematics-of-open-chains/) · 正逆运动学及平面双杆解数
- [Modern Robotics §5.1.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-1-1-space-jacobian/) · 雅可比矩阵各列及参考系
- [Modern Robotics §3.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-4-wrenches/) · 力与力矩的变换及功率不变性
- [运动控制路线 M01、M02](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m01) · 以中心差分独立核对速度

## 00:14:36 · 06  L2  地面对脚的力，如何进入全身方程？

- [MIT 多体动力学与接触](https://underactuated.mit.edu/multibody.html) · 正逆动力学、广义力、库仑摩擦
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 浮动基建模所用的二十九个关节
- [Modern Robotics §5.2](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-2-statics-of-open-chains/) · 功率与雅可比转置
- [TSID 基座动力学](https://github.com/stack-of-tasks/tsid/blob/c1d15c88a6bccbd6790bc1070e0ca28b4ef3f2f3/src/formulations/inverse-dynamics-formulation-acc-force.cpp#L298-L311) · 浮动基与驱动行分开计算
- [教学程序 walk.py](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py#L65-L123) · 带噪观测、样本时间与仿真真值

## 00:18:02 · 07  L3  有约束时，控制器该怎么选？

- [运动控制路线 M04](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m04) · 单位惯量单关节与逐拍更新公式
- [Modern Robotics §11.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/) · 单关节力矩反馈与执行限制
- [MIT 机器人操作教材](https://manipulation.mit.edu/pick.html) · 带关节限速的微分逆运动学
- [OSQP 滚动控制算例](https://osqp.org/docs/examples/mpc.html) · 预测时域与逐拍重算
- [Zhao 等，图 3–5](https://arxiv.org/pdf/1501.02854#page=4) · 刚度与阻尼反馈延迟的影响

## 00:21:08 · 08  L4  用同一个迈步串起四个问题

- [MIT 双足机器人与空间动量](https://underactuated.mit.edu/humanoids.html) · 支撑、质心运动与全身模型的区别
- [Englsberger 与 Ott，式 1–4](https://elib.dlr.de/79926/1/JohannesEnglsberger_HumanoidsPaper_2012.pdf#page=2) · 恒高倒立摆的两个水平方向
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 关节数和足部几何
- [Dantec 等，§IV–V](https://homepages.inf.ed.ac.uk/svijayak/publications/dantec-ICRA2021.pdf#page=4) · 全身预测控制与底层力矩控制
- [教学程序 walk.py](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py#L8-L98) · 支点更新周期、右脚摆动与落地

## 00:23:54 · 09  L4.1  只靠左脚，能停住吗？

- [Sardain 与 Bessonnet，2004](https://doi.org/10.1109/TSMCA.2004.832811) · 共面接触与零力矩点
- [Kajita 等，2003](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf) · 倒立摆与预览控制
- [Englsberger 与 Ott，2012](https://elib.dlr.de/79926/1/JohannesEnglsberger_HumanoidsPaper_2012.pdf) · 捕获点方程
- [Englsberger 等，2013](https://elib.dlr.de/87255/1/IROS_2013_FinalSubmission_JEnglsberger.pdf) · 发散分量
- [Unitree G1 与仓库步行实验](https://github.com/ImChong/Robotics_Notebooks/blob/5ec13d8599eb124b191d7a000bb4215caffb9cef/media/roadmap-motion-control-video/l41/SOURCES.md) · URDF、仿真与验收

## 00:28:37 · 10  L4.2  挥臂时，整机角动量一定会变吗？

- [MIT 空间动量与质心动力学](https://underactuated.mit.edu/humanoids.html) · 整机动量、外力和全身约束
- [Modern Robotics §3.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-4-wrenches/) · 力的作用线和关于参考点的力矩
- [Unitree G1 固定版模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) · 广义速度维数所用的关节数
- [Dantec 等，§IV、§V.C 与图 6](https://homepages.inf.ed.ac.uk/svijayak/publications/dantec-ICRA2021.pdf#page=5) · TALOS 全身跟踪任务、迭代与超时

## 00:31:55 · 11  L4.3  预测一段，为什么只走一步？

- [OSQP 模型预测控制示例](https://osqp.org/docs/examples/mpc.html) · 初态等式、滚动执行与约束更新
- [MIT 双足机器人与空间动量](https://underactuated.mit.edu/humanoids.html) · 接触受力与动量变化
- [Dantec 等，§IV.B](https://homepages.inf.ed.ac.uk/svijayak/publications/dantec-ICRA2021.pdf#page=4) · 移动时域与旧轨迹热启动
- [运动控制路线 L4.3](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#l43-trajectory-optimization--mpc) · 轨迹、代价、约束和求解延迟
- [实时控制教学程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/realtime.py#L17-L83) · 发送超期和动作失效分开判断

## 00:35:09 · 12  L4.4  站稳与伸手冲突时，谁让步？

- [MIT 多体动力学与接触](https://underactuated.mit.edu/multibody.html) · 接触加速度、单边约束和滑动条件
- [TSID 力矩恢复源码](https://github.com/stack-of-tasks/tsid/blob/c1d15c88a6bccbd6790bc1070e0ca28b4ef3f2f3/src/formulations/inverse-dynamics-formulation-acc-force.cpp#L402-L414) · 选出加速度与接触力，再算力矩
- [运动控制路线 L4.4](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#l44-tsid--whole-body-control) · 硬约束、任务优先级与加权代价
- [OSQP 状态码](https://osqp.org/docs/interfaces/status_values.html) · 区分不可行与求解超时
- [ROS 2 控制器管理器](https://control.ros.org/rolling/doc/ros2_control/controller_manager/doc/userdoc.html) · 回退控制器和接口可用条件

## 00:38:28 · 13  L5.0–5.1  裁剪究竟限制了什么？

- [OpenAI 强化学习基础](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · 状态、观测、策略、回报与价值
- [Schulman 等，广义优势估计，式 16–18](https://arxiv.org/pdf/1506.02438) · 多步权重与两端取值
- [Gymnasium 时间限制](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · 真正终止与采样截断
- [OpenAI PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · 正负优势的裁剪方向与早停
- [运动控制路线 M06、M07](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m06) · 策略的观测、估计及训练接口

## 00:41:31 · 14  L5.2  一个策略输出怎样变成一步？

- [legged_gym 关节控制源码](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L326-L346) · 动作缩放、位置反馈及力矩裁限
- [Rudin 等，Learning to Walk in Minutes](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf) · 四足并行规模、训练硬件和地形
- [OpenAI PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · 策略更新和采样
- [运动控制路线 M07](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m07) · 速度与动作跟踪的分项验收
- [Unitree G1 模型](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L159-L165) · 左膝关节轴和角度范围

## 00:44:23 · 15  L5.3  第一次偏离示范后怎么办？

- [Ross 等，DAgger 定理 2.1 与算法 3.1](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · 行为克隆的代价上界与迭代补标
- [Peng 等，DeepMimic](https://arxiv.org/pdf/1804.02717) · 动作模仿、投球目标及受扰恢复
- [Peng 等，AMP](https://arxiv.org/pdf/2104.02180) · 状态转移判别、任务分与风格分
- [运动控制路线 M06](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m06) · 等标注预算与留出闭环对照

## 00:47:41 · 16  L5.4  姿势很像，为什么跟不上？

- [G1 迈步动画原始程序](https://github.com/ImChong/Robotics_Notebooks/blob/5ec13d859/media/roadmap-motion-control-video/l41/g1/render.py#L77-L144) · 骨盆平滑曲线、固定支撑脚及帧号
- [Unitree G1 关节描述](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L159-L165) · 左膝转轴和角度限位
- [Modern Robotics 第六章](https://modernrobotics.northwestern.edu/nu-gm-book-resource/inverse-kinematics-of-open-chains/) · 从足端位姿反求关节角
- [MIT 双足机器人动力学](https://underactuated.mit.edu/humanoids.html) · 质心运动与零力矩点的关系
- [运动控制路线 L5.4](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#l54-动作重定向) · 参考轨迹筛选及动力学跟踪验收

## 00:50:39 · 17  L6  先查哪一拍出了错？

- [共用步行仿真源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/walk.py) · 观测缓存、扰动、限幅与学习策略
- [仿真回归与验收程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/run.py) · 阈值、种子和同条件比较
- [Tan 等，Sim-to-Real](https://arxiv.org/pdf/1804.10332) · 延迟建模及训练参数随机化
- [Lee 等，复杂地形运动控制](https://arxiv.org/pdf/2010.11251) · 训练教师及本体感知学生
- [运动控制路线 M08](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m08) · 观测对齐、留出测试与部署边界

## 00:53:34 · 18  L7  从看见红块到抓住它

- [MIT 机器人操作，第 4 章](https://manipulation.mit.edu/pose.html) · 深度、像素与物体位姿估计
- [MIT 机器人操作，第 3 章](https://manipulation.mit.edu/pick.html) · 接近点和抓取位姿
- [二维取放核验源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/manipulation.py) · 臂展、容差、提起、偏放与重试
- [运动控制路线 M09](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m09) · 留出验证及三类故障回放

## 00:56:26 · 19  L8  一个颜色词如何参与计算？

- [Transformer 原论文 §3](https://arxiv.org/pdf/1706.03762) · 查询、键、值与缩放点积
- [ViT 原论文 §3.1](https://arxiv.org/pdf/2010.11929) · 图像分块、投影与位置编码
- [Xiong 等，图 1](https://arxiv.org/pdf/2002.04745) · 层归一化的两种位置
- [π₀ 原论文第 5 页](https://arxiv.org/pdf/2410.24164) · 视觉、语言和本体状态输入
- [PyTorch Softmax](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Softmax.html) · 指数归一化与手算示例

## 00:59:26 · 20  L9  一次预测多少步，实际走多少步？

- [Diffusion Policy 图 2](https://arxiv.org/pdf/2303.04137) · 去噪和滚动执行
- [Flow Matching §3–4](https://arxiv.org/pdf/2210.02747) · 速度场与条件插值
- [Rectified Flow 图 2](https://arxiv.org/pdf/2209.03003) · 插值路线与生成路线
- [GR00T N1 图 3](https://arxiv.org/html/2503.14734v1) · 动作生成中的交叉注意力
- [运动控制路线 L9、M10](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#physical-ai-l9-action-generation) · 绕障对照和验收条件

## 01:02:24 · 21  L10  动作频率等于模型调用频率吗？

- [π₀ 原论文第 5 页](https://arxiv.org/pdf/2410.24164#page=5) · 动作专家和五十步动作块
- [π₀ 附录 D 与表 I](https://arxiv.org/pdf/2410.24164#page=16) · 平台频率与机载推理计时
- [GR00T N1 §2](https://arxiv.org/html/2503.14734v1) · 双系统、动作块与推理硬件
- [π₀.₅ 官方说明](https://www.pi.website/blog/pi05) · 异构数据共训与子任务
- [主路线 M10](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m10) · 目标切换与过期动作验收

## 01:05:15 · 22  L11  能生成画面，就能判断抓稳了吗？

- [Deep Visual Foresight](https://arxiv.org/pdf/1610.00696) · 按动作预测未来画面与规划
- [MuJoCo 计算文档](https://mujoco.readthedocs.io/en/stable/computation/index.html) · 接触检测与接触力模型
- [Cosmos Transfer1](https://github.com/nvidia-cosmos/cosmos-transfer1) · 深度和轮廓条件下的视频生成
- [取放脚本 run_task](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/manipulation.py) · 固定基座、偏抓与独立核验
- [主路线 M11](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m11) · 移动目标的预测与决策对照

## 01:08:11 · 23  L12  准时发出的动作，为什么被拒绝？

- [实时控制练习源码](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/examples/roadmap/realtime.py) · 异步调度、接管与回退复跑
- [TensorRT 精度文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html) · 浮点降精度与整数量化
- [主路线 M08](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#module-m08) · 输入核对和仿真部署验收
- [主路线五级验收](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8/roadmap/motion-control.md#practice-evidence) · 区分仿真与硬件证据

## 01:10:58 · 24  收尾  用一次失败回放收束全课

- [全栈项目](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#module-m12) · 独立核验与三份回放
- [取放程序](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/examples/roadmap/manipulation.py) · 物体状态及重试
- [纵深学习](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#return-work) · 回到主线
- [阅读五问](https://github.com/ImChong/Robotics_Notebooks/blob/bf61546a8137262df60ec056308bc4b97bc58044/roadmap/motion-control.md#physical-ai-signal-vs-noise) · 判断新工作
