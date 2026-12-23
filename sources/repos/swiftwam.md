# SwiftWAM 官方代码

- **代码：** [DAGroup-PKU/SwiftWAM](https://github.com/DAGroup-PKU/SwiftWAM)
- **核对日期与版本：** 2026-12-23，Git 提交 [f6a7fd1](https://github.com/DAGroup-PKU/SwiftWAM/tree/f6a7fd11c3655c2a237b888399ec84abfe0615c9)。
- **许可证：** [MIT](https://github.com/DAGroup-PKU/SwiftWAM/blob/f6a7fd11c3655c2a237b888399ec84abfe0615c9/LICENSE)，第三方依赖遵循各自许可。
- **配套资源：** [论文归档](../papers/paper-swiftwam.md) · [项目页归档](../sites/swiftwam.md) · [权重归档](../models/swiftwam.md)

| 入口 | 核对结果 |
| --- | --- |
| `scripts/data_robotwin.sh`、`scripts/data_libero.sh` | RoboTwin 2.0 clean、2D、3D 与 LIBERO 标准、2D 数据构建及冻结特征提取。LIBERO 合成数据发布改写表，未附约 3.1 万条新增演示的生成器。 |
| `scripts/launch.sh configs/{robotwin,libero}/...` | 读取配置后启动 `swiftwam.train` 或 `swiftwam.idm`；前者支持多卡 `torchrun`，LIBERO 另有单帧规范化器训练配置。 |
| [README Quick start](https://github.com/DAGroup-PKU/SwiftWAM/blob/f6a7fd11c3655c2a237b888399ec84abfe0615c9/README.md#-quick-start) | 自备环境循环，`Policy.text_row` 编码指令，`Policy.step` 处理观测并返回动作块，外部执行前 `exec` 步；默认同步，`idm_stale="obs"` 切换 Async。 |
| [`swiftwam/policy.py`](https://github.com/DAGroup-PKU/SwiftWAM/blob/f6a7fd11c3655c2a237b888399ec84abfe0615c9/swiftwam/policy.py) | 同步模式调用 `rolling` 更新计划后解码。Async 用 `rolling_pre` 给动作头取缓存，首轮同步采样；动作数组拷贝到主机后，在同一调用内执行 `roll_commit`，随后 `Policy.step` 才返回。 |

README 明列评测 harness、SwiftWAM-Hist 和真机运行栈未包含；所核对的文件树与此一致。公开 API 可接入自有循环，论文的独立真机请求服务、后台调度和 TensorRT 部署为作者报告。本次阅读入口与相关模块，未执行外部代码。
