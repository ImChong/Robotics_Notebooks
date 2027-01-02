# YanLing — official source

- **类型：** repo
- **原始仓库：** https://github.com/ForgeAI-Robotics/YanLing
- **固定提交：** https://github.com/ForgeAI-Robotics/YanLing/tree/7f47a23e3520b65881697b36a93aaf5923cd7d68e30aae660a9b05955921b9e6
- **许可：** Apache-2.0（自有源码；NOTICE与第三方条款）
- **核对日期：** 2026-12-26
- **映射：** [YanLing](../../wiki/entities/paper-yanling.md)

README与doc/release、native-policy、video2policy、policy、gallery、checkpoint README、release/source.sha256及实际核心代码确认。Text2Video routes/search.py 检索候选需真实搜索引用；Commons只接受明确许可/正确媒体域；不发送请求或下载媒体。Video2Sim retargeting/wrench.py 用摩擦wrench、LP正负deficit变量和非负weights，力矩缩放长度，失败deficit1。DataAugment/verification.py 验证hash、源suffix逐帧一致、标志必须kinematic未批准，check_events测试实际函数5/5：已有抓取延长、整体shift均可通过，缺事件、错误end、超prefix新增support被拒；验收调用者仍须保证语义。没有运行MuJoCo/GPU。

公开native采用 paired recovery BONES-SEED 100K（上游检查weights）；13 layouts正常/受阻，两种成功且电机不同才成bank。41motor 50Hz、10×2ms积分；native actor直接117 proprio/前命令、scene、内部41nominal，residual bounded0.07rad；world widths pedal138/chair130/jug128。JointTraining.collect真实采样，reset pre-decision，连续8步预测用 smooth L1 分块，不同于论文适配actor的L2+BCE描述；native doc亦采用32步actor梯度，但不能混同训练分支。原论文adapted actor、公开native冻结tracker恢复branch、旧compact三条接口。紧凑版89本体+objects→bin109 state，不能混作13scene+原tracker观测。native simulation允许初始paper weld/满足对向接触的jug no-slip约束，纯GRAB L2无weld。源包无原始私有录制、缓存、机器人网格、权重、真机部署包；需外部UMR 0.1.0 wheel、BONES、CUDA等。chair pilot仅有已校准profile而无validation私有cache，pedal/jug需既有bank；不能承诺任意视频端到端复现。

## 2027-01-02 增量核对

- **最新固定提交：** https://github.com/ForgeAI-Robotics/YanLing/tree/817d9b251434ab6072fc9d3be4ebf9a7da6ce1b398bc1841a31c4a709a5a9f08
- **比较：** https://github.com/ForgeAI-Robotics/YanLing/compare/7f47a23e3520b65881697b36a93aaf5923cd7d68e30aae660a9b05955921b9e6...817d9b251434ab6072fc9d3be4ebf9a7da6ce1b398bc1841a31c4a709a5a9f08
- **核对范围：** 原论文仍 v1，已在原论文归档完整通读；本次读取新版 README、doc/policy.md、native-policy.md、interaction-policy.md、video2policy.md、release.md，三次 commit changelist，核心 trainer/worker/course/inputs/course_review/refine/repeated_course/physical_course、测试及 release/source.sha256。

12-29 统一 world-model trainer、移除旧 native episode/paired bank training 和 lab-only showcase；12-30 加冻结网络仿真 controller 校准及 confirmation；01-01 foundation/continuation 的 development 冠军选取统一于 `course_review.course_winner/refinement_source`，平分保留 foundation、不以 final replay 选择。最新 `Policy/__main__.py` 支持 `--check`、`--refine`、`--review`、`--physical-from`、`--confirm-from`；先由 inputs.bind 核对 run-local verified bundle，再由 course.run 21000/24000 tick 与 worker 执行。接触修正冻结基础 actor、600 tick 反复 development 比较、必要时回滚；校准冻结网络，CEM 拟合物理仿真反馈后另行 confirmation。完整条件与作者新增仿真结果见[实体页](../../wiki/entities/paper-yanling.md)。

官方文档内的 123/153、135/153、153/153、152/153 是早前 foundation-only 选择规则下的内部重复仿真确认，不是最新双阶段冠军代码的成绩，权重与场景仍私有。独立核验：已取得 release manifest 所列 83 文件 SHA-256 全匹配，67 个 Python 文件 AST 成功；执行原版 `test_refinement_source.py` + `test_contact_refine.py` 13 项 CPU 成功、8 项 native runtime 跳过（MUJOCO_GL=disable，未下载权重）。未完成整个仓库运行、未跑 GPU 学习、策略物理轨迹或真机。
