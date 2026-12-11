# HorizonRobotics/HWM｜官方仓库与评测源码

- **来源：** <https://github.com/HorizonRobotics/HWM>
- **核对日期：** 2026-12-12
- **核对范围：** 逐一核对官方主分支、两个评测分支 README、RoboCasa365 启动和仿真客户端/服务路径及对应模型卡。仅静态核对，未安装依赖、下载权重或运行策略。
- **通读：** 已完成

## 当前可验证的公开材料

- [主分支固定提交](https://github.com/HorizonRobotics/HWM/tree/1a7f3770a58c3701a25dd1177054421b55a381e2)包含 README、架构图、引用和技术报告预览；不包含主模型训练或推理入口。
- [RoboCasa365 固定提交](https://github.com/HorizonRobotics/HWM/tree/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122)提供 [启动脚本](https://github.com/HorizonRobotics/HWM/blob/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122/run.sh)、[环境 runner](https://github.com/HorizonRobotics/HWM/blob/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122/hwm/evaluation/runner.py)、[本地服务启动](https://github.com/HorizonRobotics/HWM/blob/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122/hwm/evaluation/runtime.py)、[策略服务](https://github.com/HorizonRobotics/HWM/blob/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122/hwm/policy/serve.py) 与 [权重清单](https://github.com/HorizonRobotics/HWM/blob/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122/hwm/evaluation/weights.py)。官方 Python 模型包与 HTTP 评测入口在这一分支，不在 main。配套 [HF 固定权重](https://huggingface.co/HorizonRobotics/HWM-0-Robocasa365/tree/1bc20c2aa2db7be83487c013f168378f20278282)；README 给出的权重下载量为 16.14 GiB，不等于显存。未实测。
- [Mind2Act 分支](https://github.com/HorizonRobotics/HWM/tree/779b9229d3c3506a164f720849d7a1f3c3cca3aa)提供基准专用适配器和坐标校准入口，其 [README](https://github.com/HorizonRobotics/HWM/blob/779b9229d3c3506a164f720849d7a1f3c3cca3aa/README.md) 固定配套 [HF 50k EMA 权重](https://huggingface.co/HorizonRobotics/HWM-0-Mind2Act/tree/b4c74a6addefb64f05a38af5bab76abe4a1e1ebf)。源码快照的许可证与外部模拟器、模型资产各自分开核对。
- [HF 集合](https://huggingface.co/collections/HorizonRobotics/hwm)还列出 RoboDojo、RoboTwin 等不同任务资产。集合条目不证明这些配置的完整训练与评测实现均公开。本次没有对未取得的检查点和适配器做对应性断言。API 仍标待发布。

## 评测调用关系

RoboCasa365 的 `run.sh` 调到 `hwm.evaluation.runner`；默认 `local_servers` 校验或准备权重，启动 `hwm.policy.serve`。回合把多路图像、指令、末端和底座状态、历史与噪声种子封进 MessagePack。服务端合批调 `model.predict`，客户端校验 48×11 浮点矩阵，重采样后最多执行 16 个仿真步并在成功、终止或超期时提前结束。统计输出分回合及汇总。外部服务器模式是独立分支。

## 关联

- [HWM-0 项目节点](../../wiki/entities/hwm-0.md)
