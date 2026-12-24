# AGenCode 官方代码与发布边界

- **源码：** [Panda-Shawn/AGenCode 固定提交 65adc0951d15b13cf6f4c3e156bbbed5d1d75abd](https://github.com/Panda-Shawn/AGenCode/tree/65adc0951d15b13cf6f4c3e156bbbed5d1d75abd)（根仓 MIT，2026-12-24 仍为 HEAD）。
- **论文/项目：** [论文归档](../papers/agencode-arxiv-2612-20951.md) · [官网归档](../sites/agencode.md)。
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交 2,808 文件路径，README/LICENSE、develop/launch.py 与 prompt/stopping、四个任务及 task README、develop.json、任务配置、抓取数据准备/评估入口/worker/物理服务及冻结策略、真机对应仿真入口、Allegro 公开控制器和评测模块、G1 SamplingMPC 与参数/评估接口。67 个项目相关 Python 文件下载后 AST 解析成功；另有 5 个站点可下载 Python 文件亦通过。未逐行审计全部 vendored IsaacGym/HORA/mjlab/SuperMimic 与二进制资产；未运行 GPU rollout 或真机。
- **通读：** 已完成

## 开发与部署是两套接口

- **开发入口** `develop/launch.py`：读取任务的 `develop.json`、复制 task 并过滤 hidden patterns，训练数据 read-only mount，写入独立 work；程序依据模板与 stopping criteria 启动 Claude Code session，跨 session 累计报告成本，并冻结 spec.artifacts 与可选参数、SHA256 manifest。代码默认 3 agents、USD 100、每 session 6 h、最多 13 session，仅默认值/示例，论文未逐任务证明按此预算训练。无 result 事件时成本记 null，累计会低估；不可将默认 100 美元作为实际成本保证。网络可用且挂载的数据须由操作员确保只含训练实例，文件过滤不是独立无泄漏证明。
- **停止条件** `prompts/stopping_criteria.md`：预选固定开发集/指标及全 episode 设置；参考 best 与当前 best 比较累积相对改善 ≥1% 才更新基准，零值不用任意 epsilon；连续可比、完整、不同代码版本多次停滞才停止，无固定次数，训练内验证不接触独立测试。以冻结的最佳已评估文件为目标，保留停止理由、指标、参数和版本。
- **抓取** `tasks/dexterous_grasping/task/evaluate.py` → evaluate_native → isaacsim_vectorized → policy_worker，state/action shared memory 和 pipe barrier。worker 加载冻结 Policy，以 NumPy/SciPy 白名单 AST/动作形状与有限值校验；不是通用安全沙箱保证。每步接收点云（scene world m）、q、qdot、上次目标、step/dt/重力状态，返回 18 绝对目标（0:6 虚拟 wrist，6:18 指关节）并带合法 phase。控制 20 Hz、200 步，sim 0.0025 s / 400 Hz；目标重力按 phase 或阈值在后续步激活。该 sim 任务并不直接用真实相机点云。实际策略定义 Model/Planner/Policy，以点云体素扫掠选择抓姿、闭环调整与失败恢复。
- **真机对应代码** `dexterous_grasping_real_world/Policy` 是 7 臂 + 12 指的 19 维 xArm7 仿真/部署用策略，20 Hz、200 步仿真；任务包明确 10,000 训练资产、2,578 留出，真实采集的 50 物体是另一项实验。README 明确没有真机集成（相机分割/标定/驱动），未提供这一 10k 任务的场景库制备。抓取数据须另取 TROGraspV2，普通 XHand 论文 8,489 场景精确选择未随仓；数据制备脚本从训练/测试资产重建，不能冒充原始复现实验。
- **手内旋转** `inhand_manipulation/task/tools/eval_prim.py` 通过 prim_sets.jobs 选择 PANEL/DEV/HELD，spawns 分片进程，`sim.official_eval.run_batch` 运行 HORA HingeNative；`ZPrimGr` 由 ctrl 模块和共享 params.json 构成。接口 16 维 [-1,1] 增量，每步目标 += action/24 rad，20 Hz、399 步；mass 0.01–0.25 kg、friction 0.3–3，转轴 -Z，初态可读这些随机参数。汇总器要求全部批次/行数齐全才写 summary.json/rows.jsonl，成功口径是 success_v2，与 torque L1、RotR 分开。
- **G1** `humanoid_control/task/eval/run_eval.py` 或 `box/run_box_eval.py` 调用同一 `SamplingMPC`/params.yaml。reset 从参考初态，act 每个仿真控制步返回按 joint_names 排列的 29 个绝对关节位置目标，控制 50 Hz（物理 200 Hz）；接口允许 READ 包括完整 qpos、qvel、qacc_warmstart、未来 reference、randomized model fields，禁止写入被评分 env，IntegrityGuard 检查。SamplingMPC 按参数 samples=128、iters=12（初始 8）、horizon=30 控制步即 0.6 s、knot_dt=5、replan_every=2（模拟时间 40 ms）在自建 MuJoCo-Warp rollout 中 CEM 搜索，使用逆动力学前馈、残差样条及 box 成本；两控制步执行上次计划，输出加 encoder bias（harness 再减）。README 标注约 0.2 s GPU time/control step，无实时要求；不能由 50 Hz 推导 50 Hz 实机推理性能。LAFAN1 与 OmniRetarget 原始参考需外取；官网脚本化 box 数据见 README，相关许可证 LAFAN1 CC BY-NC-ND 4.0、OmniRetarget MIT，第三方依赖另计。
- **双臂：** GitHub 固定树没有独立双臂任务包，但官网确实可下载 [bimanual.py](https://agencodeweb.github.io/assets/code/bimanual.py)（SHA256 与站点声明完全一致）。两侧 19 维、合计 38 绝对目标，用臂 tracking error、模型重力与 Jacobian 转置估计挤压力并回授深度、阻尼 IK 与 live point cloud 纠偏，非外加力传感器。缺任务几何/评测器/完整训练库，不能仅凭策略文件复现 Table III。官网 inhand.py 是另一版本轴向 ZPrimAx 系列代码片段，不能冒充仓库当前 ZPrimGr 入口。官网两 G1 Python 文件彼此相同，与 repo MPC 唯一文本差为 docstring 前缀。

## 本次低成本静态/接口检查

- 67 个仓库 Python + 5 个官网 Python AST 解析通过；`develop/launch.py --help` 正常（未发起代理/API 调用）。
- `prim_sets.py PANEL DEV HELD` 实际输出 512/4096/4096 场景映射；未运行 Isaac Gym。
- XHand `policy_worker.load_policy` 用真实冻结代码导入 Policy 类通过（未造场景/调用 act）。不宣称策略成功率已复现。
