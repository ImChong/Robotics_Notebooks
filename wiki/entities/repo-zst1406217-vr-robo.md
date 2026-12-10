---
type: entity
status: complete
project_id: repo-zst1406217-vr-robo
updated: '2026-12-10'
tags:
- repo
- github
summary: zst1406217/VR-Robo 是 RA-L 2025 Real-to-Sim-to-Real 视觉导航与运动框架 VR-Robo 的官方仓库，通过 RPyC/Socket 解耦 3DGS 渲染服务与 Isaac Lab 策略训练。
code: https://github.com/zst1406217/VR-Robo
repository_owner: zst1406217
original:
- ../../sources/repos/repo-zst1406217-vr-robo.md
sources:
- ../../sources/repos/repo-zst1406217-vr-robo.md
related:
- ../methods/vla.md
- ../methods/robot-policy-learning.md
---

# VR-Robo 仓库详情 | zst1406217/VR-Robo

## 一句话定义

`zst1406217/VR-Robo` 是 IEEE RA-L 2025 论文 *VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion*（`arXiv:2502.01536`）的官方开源仓库，将真实场景的 3D Gaussian Splatting（3DGS）重建渲染接入 Isaac Lab 强化学习仿真闭环，实现面向 Unitree Go2 的视觉导航与运动控制 Real-to-Sim-to-Real 迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| 3DGS | 3D Gaussian Splatting | 3D 高斯泼溅，仓库 `vrrobo_renderer` 基于 `diff-plane-rasterization` 进行真实感相机渲染 |
| RPyC | Remote Python Call | 跨环境 Python 远程过程调用，用于将 Isaac Lab（Python 3.10）的相机请求发给渲染进程（Python 3.8） |
| ViT | Vision Transformer | 视觉 Transformer，`observations.py` 使用 `timm` 的 `vit_tiny_patch16_224` 编码渲染图像 |
| PPO | Proximal Policy Optimization | 近端策略优化，借助内置 `exts/rsl_rl` 与 `RslRlGSEnvWrapper` 训练视觉导航策略 |

## 为什么重要

传统物理仿真器（如 Isaac Sim 默认管线）在室内外真实纹理光照与反射细节上存在明显的视觉 Sim-to-Real 鸿沟，而直接把 CUDA 3DGS 光栅化器编进 Isaac Lab 的 Python/CUDA 栈又极易触发依赖冲突。`VR-Robo` 展示了用轻量跨进程通信（RPyC + TCP Socket）将独立重建渲染服务（`vrrobo_renderer`）作为 Isaac Lab 观测插件（`gs_image_feature`）接入的实用工程模式。

## 核心机制与资料入口

- **双环境解耦的渲染服务（`vrrobo_renderer/render_server.py`）**：运行在 `python=3.8`、`torch==2.1.2+cu118` 环境中，从 `vr-robo-dataset` 加载静态环境点云与红/绿/蓝目标锥桶高斯模型（`.ply` + `transform.json`），经 `transform_gaussians` 对齐坐标系与球谐系数（SH）后合并高斯数组并记录索引偏移；通过 `RenderService` 暴露 `exposed_render(pos, ori, red_pos, green_pos, blue_pos)`，调用 `gaussian_renderer.render()` 光栅化 `320×180` 视图并通过 TCP 端口 `12345` 发送序列化 uint8 张量。
- **Isaac Lab 视觉观测与延迟模拟（`observations.py`）**：`gs_image_feature` 初始化时通过 `rpyc.connect("localhost", 18861)` 连上渲染服务并启动 `GSServer` 后台接收线程（附带 0/1 帧随机通信延迟模拟）；每步根据机器人位姿加随机相机抖动与坐标转换后请求渲染，随后对回传图像施加 `ColorJitter`、高斯模糊与高斯噪声域随机化，再送入去头 `vit_tiny_patch16_224` 提取特征。
- **策略训练、回放与层间结构（`train_gs.py` / `play_gs.py` / `gs_env_wrapper.py`）**：`RslRlGSEnvWrapper` 将 `policy` 图像特征与特权 `critic` 观测拼接，配合内置 `exts/rsl_rl` `OnPolicyRunner` 在 `go2_gs` 任务上训练；仓库已随附示例检查点 `vrrobo_isaaclab/ckpt/2025-01-11_20-23-09/model_7400.pt` 与底层运动策略 `low_level_policy/model.pt`，`play_gs.py` 支持键盘 `WASD`/`FG`/`NM` 交互式覆盖指令并导出 `policy.pt`（JIT）与 `policy.onnx`。

### 项目流程

```mermaid
flowchart LR
    Data["真实采集场景点云 + transform.json (3DGS/2DGS/PGSR)"] --> Render["vrrobo_renderer/render_server.py (RPyC :18861 / Socket :12345)"]
    Isaac["vrrobo_isaaclab (train_gs.py / play_gs.py)"] -->|"相机位姿与锥桶坐标"| Render
    Render -->|"320x180 渲染图"| Obs["gs_image_feature (域随机化 + ViT-Tiny)"]
    Obs --> Wrap["RslRlGSEnvWrapper -> OnPolicyRunner (rsl_rl)"]
    Wrap --> Policy["导出 policy.pt / policy.onnx (配合 low_level_policy)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Runner as "train_gs.py / play_gs.py"
    participant Wrap as "RslRlGSEnvWrapper"
    participant Obs as "gs_image_feature & GSServer"
    participant Server as "RenderService (render_server.py)"
    participant ViT as "vit_tiny_patch16_224"

    Runner->>Wrap: "env = RslRlGSEnvWrapper(gym.make(task))"
    Wrap->>Obs: "初始化 rpyc.connect(:18861) 与 GSServer(:12345)"
    loop "仿真步 (step)"
        Wrap->>Obs: "计算当前观测 (__call__)"
        Obs->>Server: "conn.root.render(camera_pos_r, camera_rot_r, cones)"
        Server->>Server: "更新动态锥桶偏移并光栅化 320x180 RGB"
        Server-->>Obs: "TCP Socket 发送 pickle uint8 张量"
        Obs->>ViT: "图像域随机化 + ViT-Tiny 提取视觉特征"
        Obs-->>Wrap: "返回 image_feature 拼接观测"
        Runner->>Wrap: "step(actions) 推进 Isaac Sim 并更新策略"
    end
```

> 图依据：基于 `vrrobo_renderer/render_server.py`、`vrrobo_isaaclab/scripts/rsl_rl/train_gs.py`、`play_gs.py`、`vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/wrapper/gs_env_wrapper.py` 及 `mdp/observations.py` 整理。

## 工程实践

- **严格拆分两个 Conda 环境**：`vrrobo_renderer` 要求 `python=3.8`、`torch==2.1.2+cu118`、CUDA 11.8 Toolkit 与编译 `submodules/diff-plane-rasterization`、`submodules/simple-knn`；`vrrobo_isaaclab` 要求 `python=3.10`、Isaac Sim `4.2.0.2` 与 Isaac Lab `v1.3.0`（且按 `vrrobo_isaaclab/README.md` 提示需从 `omni.isaac.lab_tasks/setup.py` 删除默认 `rsl-rl` 依赖以避免与仓库内置 `exts/rsl_rl` 冲突）。
- **启动顺序与数据依赖**：需先下载重建点云包 `vr-robo-dataset.zip` 并在渲染环境启动 `python render_server.py`，再在 Isaac Lab 环境运行 `play_gs.py` 或 `train_gs.py`；运行演示前还需手动将 `vrrobo_isaaclab/ckpt/2025-01-11_20-23-09/` 复制到 `logs/rsl_rl/unitree_go2_gs/` 并修改 `rsl_rl_ppo_cfg.py` 中的 `resume` 与 `load_run` 配置。
- **开源许可注意事项**：仓库根目录 `LICENSE` 为 **MIT**，但 `vrrobo_renderer/` 下的原始 3DGS 代码头部保留了 Inria 的非商业研究/评估授权条款（non-commercial, research and evaluation use），涉及商业化产品时需单独评估替换。

## 局限

本页面是在固定提交 `0d519b534158` 下的静态源码核对结果，未在双 Conda + CUDA 环境中实际启动 `render_server.py` 与 Isaac Lab 联合训练或回放测试，亦未验证真实 Unitree Go2 实机迁移表现。

## 关联页面

- [vla](../methods/vla.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/zst1406217/VR-Robo)
- [核对的 README](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/README.md)
- [render_server.py 渲染服务](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/render_server.py)
- [train_gs.py 训练入口](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/scripts/rsl_rl/train_gs.py)
- [observations.py RPC 观测插件](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/tasks/vrrobo/mdp/observations.py)
- [档案与版本信息](../../sources/repos/repo-zst1406217-vr-robo.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
