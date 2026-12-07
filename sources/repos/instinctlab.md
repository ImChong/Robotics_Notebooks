# Project Instinct InstinctLab

> 来源归档（Humanoid Motion Intelligence 开源项目主表）

- **通读：** 已完成
- **本次通读范围（2026-12-07）：** [官方项目说明全文](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md)和 [Project Instinct 主站全文](https://project-instinct.github.io/)；分别核对环境层和研究站边界，未运行训练与真机。
- **标题：** Project Instinct InstinctLab
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/project-instinct/instinctlab
- **入库日期：** 2026-07-30
- **一句话说明：** 作为Project Instinct的Isaac Lab环境层，它把任务注册、实验目录和ONNX导出连接到instinct_rl训练器及instinct_onboard部署链路，可沿同一实验记录追踪策略从仿真训练到本体执行。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/project-instinct.md`](../../wiki/entities/project-instinct.md)（不另建重复实体；合并入已有节点）

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [project-instinct](../../wiki/entities/project-instinct.md) — InstinctLab：project-instinct/instinctlab — Isaac Lab 环境/任务与 ONNX 导出层
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

## 固定版本的一手资料复核（2026-12-07）

InstinctLab 是 Isaac Lab 的独立环境扩展，不是训练器或机载运行时；Gymnasium 注册分别指定环境和 PPO runner 配置，并用时间戳目录承载实验和 ONNX 导出。官方主页是多个研究子项目的索引，不是统一跨任务基准。源码 README 固定 Isaac Sim 5.1.0 与 IsaacLab f73c331738，并说明此次范围内 InstinctLab 的 CC BY-NC 4.0 许可。
