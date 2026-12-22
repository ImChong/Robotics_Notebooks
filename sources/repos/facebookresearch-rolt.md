# facebookresearch/RoLT 官方实现

- **机构：** Meta（Meta）
- **代码：** <https://github.com/facebookresearch/RoLT>
- **核查版本：** [d1e69f5](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203)
- **许可：** 仓库 CC BY-NC 4.0；论文 HTML 的 CC BY-NC-SA 4.0 不等于代码许可。
- **项目发布入口：** [README 与演示归档](../sites/rolt.md)
- **论文：** [arXiv:2612.30082v1 原文归档](../papers/rolt-arxiv-2612-30082.md)
- **核对范围：** 官方 README、训练与评测入口、基准配置、LIBERO 请求及编解码调用链、RoboTwin 和 GR-1 关节动作配置与解析路径、训练数据入口。静态核对，未运行训练或仿真。
- **通读：** 已完成

## 入口与边界

- `scripts/train.sh` 下载数据，经 `train_libero.py` 或 `train_robots.py` 从 Qwen3.5-4B 单阶段训练，训练开始即混入带已承诺动作前缀的样本，然后用 `train_dflash.py` 适配草稿。公开 YAML 的默认步数依次为 2,500、190,000、47,032；LIBERO YAML 还配置了色彩扰动幅度。对照论文表 1–2 和表 5 时应分别核对阶段、步数和数据增强。
- `scripts/eval.sh` 默认读取 `outputs/<benchmark>/final` 和已有的本地 DFlash 草稿，也可指定本地检查点。LIBERO 的 `eval_libero.py` 启动 `serve_libero.py`，`evaluator.Episode` 通过 `ipc.PlanClient.plan` 请求文本，`plan_codec.decode` 对平移线性插值、对旋转做球面线性插值，再向仿真器推进。
- `rolt/robots/embodiments.py` 将 RoboTwin 配为相对关节角、GR-1 配为绝对关节目标。GR-1 的数据预处理由 `scripts/prepare_gr1.py` 生成默认的 `gr1_abs` 格式，含双臂、腰和三态手部命令；`rolt/robots/policy.py` 将这些级别映射为仿真动作。
- 代码的 LIBERO 简化器按时间插值误差迭代拆分区间；保留端点和夹爪事件。论文描述与发布代码不一定逐行相同。
- 2026-12-22 核查时，README 将模型标为待发布，GitHub Releases 未列出模型。训练依赖的 [Qwen3.5-4B 底座](https://huggingface.co/Qwen/Qwen3.5-4B) 和 [DFlash 初始草稿](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) 已公开。基准训练和仿真评测入口随仓库公开，未发现真机部署入口。

## 训练数据入口

三个数据仓库的 Hugging Face 数据页与公开文件树可访问，仓库均未设申请门槛。本次核对了文件目录与训练脚本，未完整下载数据。

| 基准 | 发布方数据及脚本使用范围 |
| --- | --- |
| LIBERO | [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero)，LeRobot 格式 |
| RoboTwin 2.0 | [StarVLA/RoboTwin-Randomized](https://huggingface.co/datasets/StarVLA/RoboTwin-Randomized)，`Clean/*` 和 `Randomized/*`，经 `prepare_robotwin.py` 打包 |
| RoboCasa-GR1 | [NVIDIA PhysicalAI-Robotics-GR00T-X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim)，`gr1_unified.*` 任务目录，经 `prepare_gr1.py` 打包 |

## 对 wiki 的映射

- [RoLT 详情](../../wiki/entities/paper-rolt.md)
