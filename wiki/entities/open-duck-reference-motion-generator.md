---

type: entity
tags: [imitation, locomotion, placo, reference-motion, open-source, biped, disney, open-duck]
status: complete
updated: 2026-12-12
related:
  - ./open-duck-mini.md
  - ./open-duck-playground.md
  - ../methods/imitation-learning.md
  - ../concepts/reward-design.md
  - ../methods/disney-olaf-character-robot.md
  - ./open-duck-mini-viewer.md
original:
  - ../../sources/repos/next500-inbound-health-20261212-160.md
sources:
  - ../../sources/repos/next500-inbound-health-20261212-160.md
  - ../../sources/repos/open_duck_reference_motion_generator.md
summary: "Open Duck Reference Motion Generator 用 Rhoban Placo 参数化生成双足参考步态，批量 sweep 后拟合多项式系数，供 Playground 模仿奖励与 Isaac Gym 训练栈消费。"
---

# Open Duck Reference Motion Generator

## 一句话定义

**Open Duck Reference Motion Generator** 为 Open Duck 生态提供 **可批量再生的参考运动**：基于 [Placo](https://github.com/Rhoban/placo) 的自动步态引擎生成 JSON 轨迹，再拟合为 `polynomial_coefficients.pkl`，供 RL 模仿奖励读取。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| STL | Stereolithography (3D model file) | 3D 打印常用的三角网格模型文件格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |

## 为什么重要

- **解耦「步态设计」与「策略优化」：** 研究者可在 `auto_gait.json` 里 sweep 步态参数，而不必手调 mocap 或动画曲线。
- **多后端一致：** 同一套运动可服务 **MuJoCo Playground**（主线）与 **Isaac Gym / AWD**（早期或社区 fork）。
- **贴近 Disney BDX 管线：** 与 BDX 论文中「参数化参考 + RL 跟踪」的工程思路一致，便于与 [Disney Olaf](../methods/disney-olaf-character-robot.md) 等娱乐双足对照。

## 核心结构/机制

1. **`auto_waddle.py`** — 按 `--duck`（`open_duck_mini_v2` 等）与 `--sweep` / `--num` 生成 `recordings/*.json`
2. **`fit_poly.py`** — 将轨迹拟合为多项式系数 → **`polynomial_coefficients.pkl`**
3. **`gait_playground.py`** — 交互调试步态参数
4. **机器人描述** — `robots/<duck>/auto_gait.json` 定义 sweep 范围

**典型流水线：**

```bash
uv run scripts/auto_waddle.py -j8 --duck open_duck_mini_v2 --sweep
uv run scripts/fit_poly.py --ref_motion recordings/
# 复制 polynomial_coefficients.pkl → Open_Duck_Playground/.../data/
```

## 常见误区或局限

- **必须 git-lfs：** STL 网格未拉取会导致 Placo 加载失败（`git lfs pull`）。
- **格式文档缺失：** 从 mocap 转换需自行对齐 JSON 字段；上游 TODO 中计划补规范。
- **机器人描述重复：** 未来拟拆 submodule，当前与 Playground MJCF 需手动保持版本一致。

## 源码运行时序图

入口：`uv run scripts/auto_waddle.py --duck open_duck_mini_v2 --sweep`（批量；`auto_waddle.py` 以子进程逐条调用 `gait_generator.py`）

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户命令行
    participant AW as scripts/auto_waddle.py main()
    participant CFG as robots/duck/auto_gait.json 与 placo_presets/medium.json
    participant GG as gait_generator.py（子进程 python）
    participant PWE as placo_walk_engine.py PlacoWalkEngine
    participant OUT as output_dir 下的 JSON
    U->>AW: uv run auto_waddle.py --duck --sweep 或 --num，可加 -j
    AW->>CFG: 读取 dx/dy/dtheta 范围与 sweep 粒度
    loop 每个待生成动作 i
        AW->>AW: 写 tmp preset（sweep 取网格值，否则随机 dx/dy/dtheta）
        AW->>GG: 组装 cmd: --duck --preset --name --output_dir
    end
    alt -j 且大于 1
        AW->>GG: ThreadPoolExecutor 并行 run_command_with_logging
    else 顺序执行
        AW->>GG: 逐条 subprocess.run
    end
    GG->>CFG: 读取 placo_defaults.json 或传入的 preset
    GG->>PWE: PlacoWalkEngine(asset_path, urdf, gait_parameters)
    GG->>PWE: set_traj(dx, dy, dtheta + 0.00955)
    loop 每个仿真步 DT=0.001，直到录满 length×FPS 帧
        GG->>PWE: tick(DT)
        GG->>PWE: get_angles / robot.get_T_world_fbase / get_current_support_phase
        GG->>GG: 差分得到速度与脚接触，追加 episode Frames
    end
    GG->>OUT: 写 <name>_<vx>_<vy>_<vtheta>.json
    AW->>OUT: 读取 Placo.avg_x/y_lin_vel 与 preset_name
    AW->>OUT: 速度不在 slow/medium/fast 区间内则删除该文件
```

图依据：apirrone/Open_Duck_reference_motion_generator@3d7bc6f，读过 `README.md`、`scripts/auto_waddle.py`、`open_duck_reference_motion_generator/gait_generator.py`、`open_duck_reference_motion_generator/placo_walk_engine.py`（构造、`set_traj`、`tick` 片段）。

## 参考来源

- [固定版原文核对](../../sources/repos/next500-inbound-health-20261212-160.md)

- [sources/repos/open_duck_reference_motion_generator.md](../../sources/repos/open_duck_reference_motion_generator.md)
- [apirrone/Open_Duck_reference_motion_generator](https://github.com/apirrone/Open_Duck_reference_motion_generator)
- 源码核对（2026-11-02）：apirrone/Open_Duck_reference_motion_generator@3d7bc6f，读过 README.md、scripts/auto_waddle.py、open_duck_reference_motion_generator/gait_generator.py、open_duck_reference_motion_generator/placo_walk_engine.py；时序图依据以上文件，未运行代码。

## 核心原理

auto_waddle 针对多种 Duck 机体生成参考轨迹，README 的两个下游强化学习项目是独立实现。

## 工程实践

选资产后检查 LFS 模型、关节顺序和轨迹采样。

### 原文核对：证据与适用边界

auto_waddle 针对多种 Duck 机体生成参考轨迹，README 的两个下游强化学习项目是独立实现。

参考运动库不是训练后策略，不保证物理机器人稳定。

## 关联页面

- [Open Duck Mini](./open-duck-mini.md)
- [Open Duck Playground](./open-duck-playground.md)
- [Open Duck Mini Viewer](./open-duck-mini-viewer.md) — 浏览器关键帧动作，不是本仓 Placo 轨迹
- [Imitation Learning](../methods/imitation-learning.md)
- [Reward Design](../concepts/reward-design.md)

## 推荐继续阅读

- [Rhoban/placo](https://github.com/Rhoban/placo) — 逆运动学与步态引擎
- [Peng et al., DeepMimic](https://arxiv.org/abs/1804.06401) — 物理角色模仿 RL 经典参照
