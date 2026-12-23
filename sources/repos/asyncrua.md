# AsyncRUA 官方源码归档

- **原文：** [GitHub](https://github.com/SuhZhang/AsyncRUA)
- **代码：** https://github.com/SuhZhang/AsyncRUA
- **许可证：** MIT
- **版本：** 2026-12-23 克隆 [master](https://github.com/SuhZhang/AsyncRUA/tree/master)，提交 `78eee8fa2cf13548dae8ef3e6adc936ae2a029d0e8dca3927c982bd12794c4f7`。
- **核对范围：** README、LICENSE、setup.sh、defaults.json、evaluate.py、demo.py、调度、控制器、Fast adapter 和模拟接口，另核查固定版本的公开下载端点。
- **通读：** 已完成
- **交叉归档：** [论文](../papers/asyncrua-arxiv-2612-35234.md) · [项目页](../sites/asyncrua-project.md)
- **对应节点：** [AsyncRUA](../../wiki/entities/paper-async-rua.md)

## 运行入口

`python evaluate.py --benchmark libero --method AsyncRUA` 加载适配器、预热，再按初态列表执行 `schedule.run`。比较时对同一列表运行 `--method SyncRUA`。`python demo.py --case basket --method both` 在单卡上顺序执行两种调度并记录视频。

`schedules.AsyncRUA` 复用 `SyncRUA.run`。首条校正使用空草稿，异步路径再调用 `forecast_command`，随后 `execute_turn` 将预测就绪、字段制动和衔接事件交给模拟器。仿真按实测推理事件时间和 20 Hz 控制步重建重叠时序。适配器设置 BF16、贪婪生成并在解码时记录字段时间。

## 开放范围

| 资源 | 获取方式与核查结果 |
|---|---|
| AsyncRUA 代码 | GitHub 可公开克隆，仓库 `LICENSE` 为 MIT，提供模拟器安装、推理适配、同步/异步评测与视频演示入口。 |
| SPAR-9B-RL-LIBERO-Fast | [Hugging Face 检查点](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast) 公开、无需申请，模型卡标注 Apache-2.0。`setup.sh model` 固定版本 `687eef37396ac265732b496f26148beadee94365` 并校验权重 SHA-256；该版本的 `model.safetensors` 已匿名验证字节范围下载。 |
| LIBERO | [官方仓库](https://github.com/Lifelong-Robot-Learning/LIBERO)，`setup.sh libero` 固定 `8f1084e3132a39270c3a13ebe37270a43ece2a01`，使用仓库随附的仿真资产、任务定义和初始状态。 |
| LIBERO-Plus | [官方仓库](https://github.com/sylvestf/LIBERO-plus) 固定 `4976dc30028e805ff8094b55501d532c48fec182`，提供任务变体和初态；[Hugging Face 仿真资产](https://huggingface.co/datasets/Sylvest/LIBERO-plus) 固定 `dd2bd61b7d9a6fef1abc52d606e983b41886a149`，已匿名验证 `assets.zip` 字节范围下载。 |
| LIBERO-PRO | [官方模拟器](https://github.com/Zxy-MLlab/LIBERO-PRO) 固定 `eafdb809426b13153aa1e4c42d6601844217dfec`；[Hugging Face 扰动任务与初态](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) 固定 `c86fc3b8293185a6f373677018ff3e37f8391602`，安装脚本选取任务定义与初态目录，两个目录均已匿名抽样下载。 |

评测使用上述环境资产、任务定义与初始状态，无须示教轨迹。项目页提供选定回放，仓库提供汇总指标及生成 `episodes.jsonl`、`summary.json` 的脚本。核对范围内未见论文全量逐回合日志的下载入口。核查采用源码静读和公开端点抽样，未完整下载大文件或运行 H100 评测。
