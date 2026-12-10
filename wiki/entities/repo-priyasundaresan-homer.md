---
type: entity
status: complete
project_id: repo-priyasundaresan-homer
updated: '2026-12-10'
tags:
- repo
- github
summary: priyasundaresan/homer 的仓库级技术档案；结合全身控制（WBC）与“关键位姿点云+稠密扩散策略”混合动作表示的移动操作模仿学习框架。
code: https://github.com/priyasundaresan/homer
repository_owner: priyasundaresan
original:
- ../../sources/repos/repo-priyasundaresan-homer.md
sources:
- ../../sources/repos/repo-priyasundaresan-homer.md
related:
- ../methods/vla.md
- ../methods/robot-policy-learning.md
---

# homer 仓库详情 | priyasundaresan/homer

## 一句话定义

`priyasundaresan/homer` 是移动操作模仿学习框架 HoMeR（Hybrid Whole-Body Policies for Mobile Robots）的官方代码库，通过将全身控制（WBC）与“关键位姿点云策略 + 稠密扩散策略”混合动作表示相结合，实现仿真与真机移动操作任务。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| WBC | Whole-Body Control | 全身控制动作空间，统一规划底盘与机械臂协同运动（对比解耦 `base_arm` 基线） |
| MJCF | MuJoCo XML Modeling Format | MuJoCo 仿真模型描述格式，存放于 `mj_assets/stanford_tidybot2/` |
| FPS | Farthest Point Sampling | 最远点采样，训练关键位姿策略时通过 `triton_farthest_point_sample` 降采样点云 |
| EMA | Exponential Moving Average | 指数滑动平均，用于保存平滑后的策略权重用于评测 |

## 为什么重要

移动操作任务既需要大范围底盘接近目标的稀疏导航/对齐，又需要近距离精细交互（如开柜门、关洗碗机、拾取方块、清扫桌面）。纯稠密动作策略在长程阶段易累积漂移，而纯关键帧策略在接触阶段缺乏高频闭环。`HoMeR` 提供了从遥操作采集（`interactive_scripts/`）、模式与显著点标注（`dataset_utils/`）、双策略分离训练到测试时自动切换执行的完整 MuJoCo 仿真及 TidyBot++ 真机参考流程。

## 核心机制与资料入口

从 `README.md`、`SIM.md`、`REAL.md` 与 `scripts/` 源码可见系统由以下组件构成：
1. **双分支混合策略架构**：
   - **关键位姿策略（`scripts/train_waypoint.py`）**：基于 `PointCloudDataset` 与 `WaypointTransformer`，输入场景点云（`triton_fps` 采样）、本体感觉和人工标注显著点标签（或测试时由 `GeminiWrapper` 外部指代点云坐标的 `HoMeR-Cond` 变体），预测下一关键位姿与动作模式。
   - **稠密策略（`scripts/train_dense.py`）**：基于 `DenseDataset` 与 `DiffusionPolicy`，以图像多视角观测和本体状态输出动作块与连续模式得分（`raw_mode`）。
2. **模式切换与闭环执行（`scripts/eval_hybrid.py` / `eval_hybrid_real.py`）**：在 `run_dense_mode` 中连续统计 `raw_mode` 历史（`consecutive_modes_required=5`）：若低于 `WAYPOINT_THRESH`（`0.5`）则切回 `ArmWaypoint` 或 `BaseWaypoint` 模式，高于 `TERMINATE_THRESH`（`1.3`/`1.9`）则终止回合；真机部署通过 `envs/utils/` 中的 `arm_server.py`、`base_server.py` 与 `policy_server.py` 对接 TidyBot++ NUC 与人工安全介入（`TeleopPolicy`）。

### 项目流程

```mermaid
flowchart LR
    Data["遥操作采集 (record_sim / record_real)"] --> Mode["模式分割标注 (annotate_modes.py)"]
    Mode --> Salient["显著点标注 (annotate_salient_points.py)"]
    Salient --> TrainWP["train_waypoint.py (WaypointTransformer)"]
    Mode --> TrainDP["train_dense.py (DiffusionPolicy)"]
    TrainWP --> Hybrid["混合策略评估 (eval_hybrid / eval_hybrid_real)"]
    TrainDP --> Hybrid
    Hybrid <-->|WBC 或 base_arm 动作| Env["MuJoCo 仿真 / TidyBot++ 真机"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Script as "评估入口 (scripts/eval_hybrid.py)"
    participant WP as "关键位姿模型 (WaypointTransformer)"
    participant DP as "稠密扩散模型 (DiffusionPolicy)"
    participant Env as "MuJoCo 环境 (envs/common_mj_env)"

    Script->>WP: "load_waypoint() 加载关键位姿检查点"
    Script->>DP: "load_model() 加载稠密策略检查点"
    Script->>Env: "env.seed() 与 env.reset() 初始化场景"
    loop "混合控制回合直到 Terminate 或超时"
        alt "Waypoint 模式 (ArmWaypoint / BaseWaypoint)"
            Script->>Env: "pcl_from_obs 提取彩色点云与本体状态"
            Script->>WP: "policy.inference(points, colors, proprio)"
            WP-->>Script: "返回 pos_cmd, rot_cmd, gripper_cmd 与下一模式"
            Script->>Env: "执行底盘或末端路径点移动"
        else "Dense 模式 (run_dense_mode)"
            Script->>DP: "dense_policy.act(dense_obs) 预测动作序列与 raw_mode"
            Script->>Env: "按 POLICY_CONTROL_PERIOD 下发动作字典"
            Script->>Script: "连续 5 步检查 raw_mode 决定切回 Waypoint 或终止"
        end
    end
```

图依据：基于提交 `672aed1` 下的 `SIM.md`、`scripts/train_waypoint.py`、`scripts/train_dense.py` 与 `scripts/eval_hybrid.py` 整理。

## 工程实践

- **环境配置提醒**：不要误用仓库根目录的 `pyproject.toml`（其中 `name = "mink"` 为嵌入式逆解库 `kevinzakka/mink` 的残留配置）；应按 `SIM.md` 指引使用 `mamba env create -f linux_env.yml`（或 `mac_env.yml`）创建环境，并在每次 shell 会话执行 `source set_env.sh`。
- **数据标注与重训流程**：仿真演示采集（`record_sim.py`）后，需先运行 `dataset_utils/annotate_modes.py` 在本地 `http://127.0.0.1:5000` Web 界面分段标注模式，再运行 `annotate_salient_points.py` 标注显著点，随后更新 `cfgs/` 下的 YAML 配置路径再训练；官方同时在 Stanford 服务器提供了 `cube`、`dishwasher`、`cabinet` 预采集 `.tar.zst` 数据集下载链接。
- **真机安全接入**：`REAL.md` 指出真机基于 Kinova 兼容的 TidyBot++ 平台，需先核对 `tidybot2/constants.py` 中的 `ENCODER_MAGNET_OFFSETS`，并在 NUC 端启动 arm/base 服务；条件指代版本 `eval_hybrid_cond_real.py` 需额外配置 `GeminiWrapper` API Key 并确保像素反投影深度标定有效。

## 局限

- 本页是对固定提交 `672aed17cade3c330cb9a5c78dddcb0589c462d3` 的静态源码与文档核对，未下载 Stanford 数据集、安装 Conda 环境或运行 MuJoCo 仿真与真机验证。
- 仓库根目录未提供标准 `LICENSE` 文件，商用或再分发前需联系作者确认源码与 `mj_assets` 资产许可。
- `eval_waypoint_cond.py` 与 `eval_hybrid_cond_real.py` 默认依赖 `GeminiWrapper` 外部视觉指代服务（源码中 API Key 需用户自行填入），且 `SIM.md` 提示 macOS 下需关闭实时图像显示以避免 `weakref` pickle 报错。

## 关联页面

- [vla](../methods/vla.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/priyasundaresan/homer)
- [核对的 README](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/README.md)
- [仿真指南 SIM.md](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/SIM.md)
- [混合评估脚本 eval_hybrid.py](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/scripts/eval_hybrid.py)
- [档案与版本信息](../../sources/repos/repo-priyasundaresan-homer.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
