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

## 2026-12-24 固定提交复核与最小测试

- 当前固定提交：[2b9abdaadc6c97acf938318ba8d22c8f689bf9b4](https://github.com/facebookresearch/RoLT/tree/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4)。核对 README、LICENSE、全部 YAML 及依赖清单、数据读取/训练 collator 与模型保存入口、动作 codec、真实推理服务和仿真执行/指标源代码。模型仍标记 Coming soon，无公开 RoLT 任务权重。
- [LIBERO codec](https://github.com/facebookresearch/RoLT/blob/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4/rolt/libero/plan_codec.py) 按归一化时刻插值误差保留关键点，夹爪变化强制保留；[关节 codec](https://github.com/facebookresearch/RoLT/blob/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4/rolt/robots/plan.py) 的关节误差是各分量最大绝对差，离散开合/手等级另行处理。
- [本体定义](https://github.com/facebookresearch/RoLT/blob/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4/rolt/robots/embodiments.py) 与 LIBERO YAML：分别 4、6、2 张输入图；计划段 8、50、16 步；名义控制 20、15、20 Hz。GR-1 输出两臂和腰绝对关节目标，手等级通过 [policy.py](https://github.com/facebookresearch/RoLT/blob/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4/rolt/robots/policy.py) 展开为真实仿真协议的 29D 行。
- [推理服务](https://github.com/facebookresearch/RoLT/blob/2b9abdaadc6c97acf938318ba8d22c8f689bf9b4/scripts/serve_robots.py) 返回完整文本及生成时间戳，客户端同步接收。仿真评测根据时间戳重建等待步，按名义频率乘以 motion/(motion+hold) 统计，启动等待单列、hold 不扣任务步数预算，不是验证真实硬件严格并行与 wall-clock 频率。
- **本次最小测试：** NumPy/SciPy 合成直线轨迹的 LIBERO/RoboTwin 双 codec 编解码、夹爪切换和 hold 计算均通过；28 个 Python 源码 AST 解析及所有 shell 脚本语法检查通过。缺 PyTorch 和已训练的 RoLT 权重；未运行 SFT、DFlash、vLLM、完整仿真或真机。

## 对 wiki 的映射

- [RoLT 详情](../../wiki/entities/paper-rolt.md)
