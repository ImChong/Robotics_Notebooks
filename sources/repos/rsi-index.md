# RSI-Index 官方任务包及运行接口核查

- **原文：** <https://github.com/Novix-Lab/RSI-Index/tree/cad1c34df19304b3339de76c051f831be563e96a>
- **论文：** <https://arxiv.org/abs/2612.23623v1>
- **通读：** 已完成
- **核对范围：** README、中文 README、许可证与第三方声明、docs/running、taxonomy、manifest README、完整 packages.json/taxonomy.json、scripts/tasks.py/test_tasks.py/smoke.py/add_package.py 及固定提交文件树；未逐个打开104个二进制归档、未运行 Docker/agent。
- **入库日期：** 2026-12-30

Apache-2.0 原创工具文档，第三方素材依上游许可独立判断；公开任务包不代表完整 Novix-Infra 控制面。固定文件树417个条目，104个 tgz；从 manifest 与树核对104/104路径、大小、ID哈希前缀，总269,333,212字节，40个包有 external_assets，32个有 fetchable_assets。未下载实际归档、不可宣称104个 SHA256 实际验签。

- tasks.py load/find 查唯一任务；inspect 检查字节数和完整 SHA256、目录必须 task/、禁止路径越界、非普通文件、重复/超大文件、已生成研究日志，检查 Harbor 四必需文件及资产清单；unpack staging 恢复资产，缺失且 require 则失败。--fetch 仅指定允许的 HTTPS 源并核对长度与摘要，授权文件需使用者自行提供。
- scripts/smoke.py --full 以一个顶点的候选检查 OPT-01 公开一个实例后用五个实例最终打分；非模型评估。README 说明 Harbor 独立传入 tests，任务包需要适当环境、服务、GPU、judge、访问权；本次未执行烟测。
- docs/running 明确部分任务需要独立保留集、PaperBench等私有/额外镜像或模型授权、PostTrain 需要真实当前 trial 轨迹、模型数据和 judge。NatureBench/MLS 部分源需要联网构建与校验。零 external_assets 并不表示运行无下载需求。

- [论文归档](../papers/rsi-index-arxiv-2612-23623.md)
