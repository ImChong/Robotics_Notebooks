# DexSkydive — Unitree H2 + Dual Sharpa Wave

- **地址：** https://github.com/wxx7777/dex-skydive
- **发布：** [v0.1.0](https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0)，2026-12-22，tag 提交 bdba8b8（发布页显示）；固定核对 main 提交 2e7b59cce369abc61388365839f8c790d24f2dfd。
- **作者：** wxx7777（CITATION.cff），MIT；上游 H2/Sharpa/GraspQP/Isaac 资产与组件另有许可。
- **核对范围：** 2026-12-28 阅读英文 README、中文演示说明、官方 release 全文、LICENSE、CITATION、pyproject、CI、CLI、Python 客户端、核心 MuJoCo worker/HTTP、任务注册、动作规格、QP-IK、RGB-D 重建、GPU/CPU grasp 分支和 Isaac 主循环/命令分发等。未逐行审计约万行源码或逐帧观看发布视频。
- **通读：** 已完成
- **身份区别：** 此软件无配套论文，和 gulucaptain/DexSkydive arXiv:2612.30130 WUJI Hand 2 转笔无关，不能套用彼论文成功率。

## 实现和验证

- 双臂各7、双手各22个主动自由度，共58（不是完整可走动H2的全身自由度）；机载3个 RGB-D 相机（6个图像流），头部25–135cm、左右腕4–65cm。统一 v2-unified 动作，输入矢量检查 seed/finite/边界。
- MuJoCo CLI serve -> web.server.create_app -> SimSession worker FIFO -> env.apply_command -> controller/SharpaCerebellum -> publish state/RGB-D/trace。默认 host localhost，命令超时可取消尚未执行队列项，不能撤销已开始动作。公开 trace 剔除 grader；物体评估真值仍在服务器端。图像请求各自读取快照，客户端先后两次 HTTP 不保证跨请求同帧，需 frame_seq 协议保障。
- Isaac web_server.main 需 EULA 许可，LabBridge 队列 -> H2DualSharpaLabEnv.execute_command -> motion.py -> sim step -> publish，不在空队列持续推进物理。MuJoCo 物理0.002s、10 substeps/control，名义50Hz 控制/Slip-Guard（默认渲染15fps不是控制频率）；Isaac 实际物理dt=1/120且每仿真步调用 guard，非同样50Hz，二者都不证明壁钟实时。
- bimanual_ik.solve_bimanual_qp_ik_step 构造姿态/位置 Jacobian 正则 QP，关节/步长约束、近距离球与躯干胶囊、活动臂变量消除，软碰撞行加事后退步；不是完整连续碰撞安全证明。
- GraspQP 由腕附近深度反投影、桌面/机器人自身 mask、聚类、表面补全与闭合 hull 构造几何；固定腕的22关节动作 pre/contact/hold；仿真接触检测和近感知面交集验证（若无感知面则退回接触本身），对向接触有效才持握。CPU local_compliant 不运行 GraspQP/SDF force closure，逐指闭合按触觉止动、预载、对向接触及Slip-Guard。禁止将物理仿真接触描述为硬件触觉。
- README 作者报告 RTX4090 双服务器约8.1GB VRAM；正式 GPU 要求 >=16GB（测试4090 24GB）、驱动>=550、CUDA12.x、磁盘约25GB；1.3–1.6s grasp solve、0–0.5mm penetration、Isaac标准收纳2/2 seeds、MuJoCo pick_place 3/3 seeds，均脚本化仿真。56/56 作者全套；CI 52 个无资产CPU用例。中文 README 标题“实机演示”所示实为 Isaac RTX 仿真。
- 本地固定 main 代码实际跑原始 pytest（Python3.12、MuJoCo3.5.0、NumPy2.3.5、Pillow12.3.0，测试依赖隔离）：52 passed,4 skipped（缺 H2/Sharpa 完整资产），1 Starlette 兼容告警。测试包括 stub 58DoF MuJoCo、mock GPU Isaac 路径、payload/IK、RGB-D 及 API，非完整资产闭环、GPU GraspQP 或硬件。仅核对发布页视频条目（53s、41s、53s）未观看原片。

## 关联
- [H2 双 Sharpa 项目](../../wiki/entities/project-dex-skydive-h2.md)
- [同名转笔论文](../../wiki/entities/paper-dexskydive.md)
