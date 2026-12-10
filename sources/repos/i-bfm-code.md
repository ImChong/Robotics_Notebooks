# RoboParty I-BFM-Code：官方训练与部署源码

- **类型：** 官方仓库与源码
- **查询日期：** 2026-12-10
- **通读：** 已完成
- **核对范围：** 固定提交 `4f19b33a88efaf82fefdab0bc3387747e1f9489b` 的根 README、Carry 交互入口、G1 部署 README、工作站与只读入口、离线预检、solve-close 入口和 RP1 训练说明；未运行训练、模型推理或硬件。
- **仓库：** [Roboparty/I-BFM-Code](https://github.com/Roboparty/I-BFM-Code/tree/4f19b33a88efaf82fefdab0bc3387747e1f9489b) · [项目页](https://iamhardworking.github.io/I-BFM/) · [arXiv v1](https://arxiv.org/html/2610.06129v1)

## 源码追踪

| 范围 | 固定来源 | 核对结论 |
|---|---|---|
| 权重与资源 | [README](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/README.md) | G1 166.560M 预训练 checkpoint 有独立的 MuJoCo 和真机部署路径；三项模拟任务可直接使用配置中的 latent。 |
| G1 仿真 | [Carry 入口](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/ibfm/tasks/carry_box/run_interactive.sh) | 先生成随机高度场景，再加载 checkpoint 和已提供的 latent，运行闭环交互并写 trace；不是论文 Table I 的评测启动器。 |
| G1 真机 | [部署 README](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/deploy/g1_carry_box_166m/README.md) · [只读启动](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/deploy/g1_carry_box_166m/run_g1_carry_intact_logmap166559744_solve_close_gpu_readonly.sh) · [工作站启动](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/deploy/g1_carry_box_166m/run_g1_carry_intact_logmap166559744_solve_close_gpu_workstation.sh) | 输入为 LuMo 根部/箱体与 G1 本体状态；只读入口加只读参数且不设 LowCmd 发布。现场演示与离线预检是不同层次。 |
| 预检与阶段 | [preflight](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/deploy/g1_carry_box_166m/tools/preflight_g1_carry.py) · [ONNX 部署入口](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/deploy/g1_carry_box_166m/rl_policy/ufo_policy_solve_close_166559744.py) | 检查资源、输入契约、FK 和运行后端；部署入口把 solve-close runtime 接到公共控制器。 |
| RP1 | [RP1 训练](https://github.com/Roboparty/I-BFM-Code/blob/4f19b33a88efaf82fefdab0bc3387747e1f9489b/ibfm/docs/RP1_TRAINING.md) | 28 自由度模型配置、六个 cache 的校验清单及训练机制公开；视频 checkpoint、latent 与 cache 不随包分发。 |

## 对应 wiki

- [I-BFM](../../wiki/entities/paper-i-bfm.md)
