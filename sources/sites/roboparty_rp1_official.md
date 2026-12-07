# RoboParty RP1 官方产品与文档

> 来源归档（ingest · 官方产品页、技术文档与开源状态）

- **日期：** 2026-12-07（复核更新；初查 2026-10-27）
- **机构：** 上海萝博派对科技有限公司（RoboParty）
- **类型：** site（产品页与技术文档）
- **产品页：** https://roboparty.com/products/RP1
- **技术文档：** https://roboparty.com/documents/roboto-01
- **GitHub 总览：** https://github.com/Roboparty/RP1
- **一句话说明：** RoboParty 将 ROBOTO 01（RP1）定位为全栈开放的人形机器人平台，官方页面提供产品参数、子仓库索引及从 MuJoCo 仿真到真机的入门路径。
- **源码：** https://github.com/Roboparty/RP1（总览；具体实现分布在下属仓库，许可证因仓库而异）
- **沉淀到 wiki：** 是（`wiki/entities/roboparty-rp1.md`）
- **核对范围：** 完整抓取并通读官网产品页 `https://roboparty.com/products/RP1` 全文，以及官方技术文档站 `https://roboparty.com/documents/roboto-01` 的核心章节（`overview/introduction`、`overview/quick-start`、`hardware/cad` 电气系统与硬件设计、`training/index`、`training/export`、`deployment/index`、`sdk/robot`、`sdk/ros2`、`sdk/hand`、`examples/catalog`；`tech-report` 白皮书页面目前无正文/下载文件）
- **通读：** 已完成

## 官方资料摘录

- 产品页与文档《简介》标注：RP1（24 主动自由度，约 39 kg）与 RP1 Pro（30 主动自由度，约 41 kg）身高均 1.35 m、站立尺寸 1350 × 450 × 200 mm（大腿 250 mm、小腿 300 mm；单臂 500 mm / 670 mm），100 mm 外径关节模组峰值扭矩 160 N·m（四款自研双级行星内转子模组），负载 3 kg、最高跑步速度 ≤4 m/s、爬坡 30°、最大台阶跨越 50 mm；采用 **6 Ah** 电池（48V 主电池组 + 30V 热插拔备用小电池双电池设计，140 W USB-C 快充与磁吸充电，1.5 h 充电、约 3 h 续航）。页面注明运动性能与续航会随负载、地形、电池和软件配置变化，属于厂商规格，非独立测评。
- 自由度口径区分（《简介》）：开源模型按身体运动关节分为 **24 轴**（双腿 6×2 + 腰 2 + 双臂 5×2，`rp1_24dof`）与 **28 轴**（双臂各增腕部 Yaw/Pitch 2 轴，`rp1`）；RP1 Pro 的 30 个主动自由度 = 28 个身体关节 + 2 个头部关节，灵巧手自由度另计（RP Hand 为 6 主动轴 + 5 被动/联动自由度，共 11 机械自由度）。1.3 版结构改进包括髋关节 Pitch 电机上移、双腿间距缩小、手部电机改串联及关节旋转截面改圆形。
- 电气与计算架构（《简介》《电气系统与硬件设计》）：共 14 块板卡（`RP1_hardware` 含 Gerber/BOM/贴装坐标/3D 模型）。主控板 `RBE-MAIN-RK3588S`（V1.6.1pro）采用双处理器分离架构：RK3588（NPU 6 TOPS、8 GB LPDDR4x、32 GB eMMC）跑视觉/语音/推理，480 MHz 实时 MCU 负责运动调度、电源时序与硬线/433 MHz 独立急停（直接切断电机使能，不经 OS）；RP1 Pro 另配 A733，均可选配 Jetson Orin NX 16G（经 `RBE_PWR_BACKHUB` 背部接口板扩展）。关节内置驱动器通过 5 路 CAN-FD 互联（24 轴实际使用 `can0–can3` 四路电机总线 + `can_hipnuc` IMU）。
- 软件与训练/部署链路（《快速上手》《强化学习训练》《评估与仿真》《部署流程》）：
  - 快速上手给出三条路线：A（`RP1_description` + MuJoCo `rp1_hold_demo.py` 仿真查看）、B（`roboparty_train` Isaac Lab 训练 `RP1.3-Flat`/`RP1.3-Rough`/`RP1.3-AMP`/`RP1.3-BeyondMimic` → `play.py` 导出 `policy.pt` 与 `policy.onnx` → `sim2sim_rp1.3.py` / `sim2sim_rp1.3_bm.py` MuJoCo 验证）、C（`roboparty_deploy` 24 轴真机运行：Ubuntu 22.04 + ROS 2 Humble、`rtprio 98`、`set_zero.py`、`./tools/start_robot.sh --robot rp1_24dof --policy default|beyondmimic`）。
  - 默认 24 轴控制步长 4 ms（250 Hz），每 5 步运行策略（50 Hz）；单帧观测 81 维（角速度 3 + 重力投影 3 + 速度指令 3 + 关节位置偏移 24 + 关节速度偏移 24 + 上一步动作 24），3 帧历史拼接为 243 维输入，输出 24 维动作偏移（缩放 0.25）加到默认姿态由 PD 跟踪。
  - 文档站记录的训练基线为 Python 3.11 + Isaac Sim 5.1.0 + Isaac Lab 2.3.2（固定提交 `613193a725`），而 `roboparty_train` 仓库已进一步演进至 Isaac Lab 3.0 + RSL-RL 5.5.1 + Newton/MJWarp；此外 `部署流程` 明确标出 `rp1_24dof/ufo` 缺 `FBcprAuxModel.onnx` 与 `latents/zs_66.npz`，28 轴 `rp1/default` 缺 `models/policy.onnx`，30/42 轴训练与部署链路暂不可用。
- 配套生态：`roboparty_deploy` 提供 `RobotInterface`（含 `imu_py`、`motors_py`、`robot_py` Python 绑定）及 ROS 2 Trigger 服务与话题；`roboparty_dexhand` 提供 `dexhand_py`（`HandDriver`）与 CAN-FD ROS 路线；`roboparty_joystick` 提供 Android UDP/BLE 控制端；`rp1_test` 公开臂/胸/腿老化台架与 18 项整机可靠性测试草案。

## 开源与许可核查

RP1 总览仓库链接到多个独立子仓库，不能仅凭“全栈开源”概括为所有文件采用同一许可证。文档《简介》与各仓库 LICENSE 明确分列：RoboParty 自有硬件设计（CAD、PCB、线束、BOM）采用 CERN-OHL-W-2.0，硬件说明文档与图片采用 CC BY-SA 4.0，固件（`RP1_firmware`）与部署软件（`roboparty_deploy`）采用 GPL-3.0，训练代码（`robolab`、`rsl_rl`）采用 BSD-3-Clause，ROMOMO 公开资料 CC BY 4.0（不含软件/固件源码）；其它仓库及第三方内容应逐仓核对 LICENSE / LICENSES.md。

## 官方入口

- [RP1 总览仓库](https://github.com/Roboparty/RP1)
- [RP1 硬件设计](https://github.com/Roboparty/rp1_hardware)
- [机器人描述与仿真模型](https://github.com/Roboparty/RP1_description)
- [ROS 2 部署框架](https://github.com/Roboparty/roboparty_deploy)
- [RP1 固件](https://github.com/Roboparty/RP1_firmware)
- [Isaac Lab 训练仓库](https://github.com/Roboparty/roboparty_train)

## 使用注意

以上是 RoboParty 自有产品页面、文档与代码仓库的归档。产品参数、跑步速度、坡度和续航等宣传指标不是独立实验结果；项目配置、代码支持状态和授权以对应仓库文件与版本为准。RP1 与同一公司的 RPO（Roboto Origin）是不同产品/项目，不应混用其参数、固件或训练结论。
