# mujoco-robot-lab

- **类型：** repo / simulation
- **维护：** Everloom-129
- **原文：** [GitHub README](https://github.com/Everloom-129/mujoco-robot-lab/blob/a3f52a3a17c8fbfaad8de369d4bf3846e2d0feaf/README.md)
- **代码：** https://github.com/Everloom-129/mujoco-robot-lab ，固定 a3f52a3a17c8fbfaad8de369d4bf3846e2d0feaf
- **演示：** https://huggingface.co/spaces/Everloom/mujoco-robot-lab
- **许可：** MIT 代码及生成资产，字体另有许可；机器人来自外部 MuJoCo Menagerie，各模型单独许可；Blender GPL。
- **核对范围：** 2026-12-30 README、docs/ASSETS.md、源文件结构、control/tasks/lab/film与三个测试脚本等；47文本文件取回，43 Python AST通过，8个原始纯数学函数CPU断言通过（AST提取，未导入MuJoCo或Blender），无mujoco/bpy/pytest环境，未构建完整模型或重跑48次。
- **通读：** 已完成

## 架构
资产builder从一套代码生成视觉网格、碰撞原语、关节、质量和site，导出.blend与OBJ/MJCF；米/千克、Z-up、前向−Y。Scene合成MjSpec，Lab默认七job（GPU、DIMM、server tray、USB-C、gantry、motor、printer），整室261自由度（作者），物理timestep .001s=1000Hz，任务generator/笛卡尔控制 TICK=.004s=250Hz、4子步。Arm在独立MjData运动学副本做DLS IK，默认6迭代、旋转权重0.35、阻尼1e-5、null-space home、关节限位、2.2rad/s目标速率限制；控制目标经位置servo和接触，不使用任务中的焊接/瞬移。初始化可直接设置qpos；插拔与抓放读取仿真真实位姿，非视觉闭环。插入限制命令超前距离不是独立力安全保证。Sim记录qpos和探针，film默认120Hz采录、24fps剪辑，物理与渲染频率分开；Cycles离线、Filament烘焙环境光实时。

## 验收
五个操作任务的test_jobs 初态必须失败、20秒后成功（另gantry/printer）、检查无weld、排除线缆锚固关联目标件；GPU成功需轴向深度绝对值<1.5mm、横向误差<1mm、倾角<2.5°及与Panda接触力<0.01N，绝对值双侧拒绝未正确入位。robustness脚本8个道具xy±8mm、yaw±4°、机器人固定，22秒试验；README报48次GPU/DIMM/USB-C/motor各48/48、tray46/48（未独立复现）；不是七项均48。原始 frame/smooth/yaw_mat/at/seated 的8条NumPy断言覆盖端点、正交、90°偏移、深度负偏、横向和倾角拒绝。仅纯数学。
作者报告9950X3D上22s仿真16s；不是策略训练吞吐。4K Cycles一帧RTX5090约15s，10GB模型编译峰值、每渲染worker15GB显存、鲁棒脚本每worker14GB内存。演示仅仿真；夹爪/重力补偿/脚轮/碰撞代理有简化，缺真实传感、摩擦和装配误差实测，不能宣称工业硬件成功。
