# Optimist 作者技术报告与公开实现

- **链接：** <https://maxsobolmark.com/optimist/>
- **版本：** 2026-12-17 核对，作者网页标注 Draft，引用类型为 Blog post。
- **作者：** Max Sobol Mark、Sreyas Venkataraman、Nir Pechuk、Alan Wei、Anthony Liang、Aviral Kumar；卡内基梅隆大学、Toyota Research Institute。
- **核对范围：** 作者网页正文各节（跨本体验证、数据过滤和标注、动作表示、模型与训练、基础设施、后续工作），以及官方仓库 README、发布资产说明、服务启动器和策略客户端入口。未下载模型权重或运行真机。
- **通读：** 已完成

## 来源与证据

- [作者技术报告](https://maxsobolmark.com/optimist/)：30,300 小时数据池包含机器人、第一视角人类视频和 UMI，训练没有遍历完整一轮。部署时真正生成未来视觉表征，再由动作专家解出短时末端轨迹。
- [代码快照](https://github.com/MaxSobolMark/Optimist/tree/2cb8a0e5218f596976bb534ec1f05a34437a6fd2)：Apache-2.0 主许可证；派生组件、上游模型与训练数据须另查各自许可。
- [发布资产和原始数据覆盖](https://github.com/MaxSobolMark/Optimist/blob/2cb8a0e5218f596976bb534ec1f05a34437a6fd2/docs/release/assets.md#source-coverage)：部分来源需要额外的筛选表、上游权限或历史衍生文件；公开数据工具不意味着原始训练混合可逐样本重建。
- 权重：[Optimist](https://huggingface.co/CMU-AIRe/Optimist) 与 [Optimist-Base](https://huggingface.co/CMU-AIRe/Optimist-Base)；正式版对应蒸馏后骨干、动作专家及另存的评分器，Base 为视频教师与对应动作专家。权重下载需接受条款。
- [知识节点](../../wiki/entities/optimist-world-action-value.md)：分开记录作者真机结果、发布代码接口和未验证的完整复现。
