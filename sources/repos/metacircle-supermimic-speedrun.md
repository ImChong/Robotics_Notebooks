# SuperMimic Speedrun | 单 H100 全身跟踪训练竞速

- **一手资料：** [源码与 README](https://github.com/MetaCircleAI/supermimic-speedrun/tree/3a4d1e1ed6bd68962f2797ac9f6c67d93beb1a87) · [规则](https://github.com/MetaCircleAI/supermimic-speedrun/blob/3a4d1e1ed6bd68962f2797ac9f6c67d93beb1a87/RULES.md)
- **机构：** 架构与竞速维护为 MetaCircle AI；所固定的 [Motphys Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee) 是底座复现，非原论文仓库。
- **核对范围：** 通读 README、规则和三条记录说明；静态追踪 `run.sh`、launcher、训练计时、边界补丁、policy DAG、配方及评测入口。
- **通读：** 已完成
- **公开与许可：** Apache-2.0，保留 Uni-SuperMimic 衍生代码声明；Adam/Muon 末次 checkpoint、日志、逐片段结果和源码快照公开。BONES-SEED 不随仓库发布，另需接受数据协议；公布的片段键为名称哈希。
- **独立核验：** `tools/verify_records.py --full` 通过，分别对三条公开记录重算 129,487 个独立片段的均值，校验归档哈希，并匹配两个公开末权重与各自评测所读的 checkpoint。 `tools/run_record.py --verify` 通过两个冻结源码与 launcher 的校验。不等于在 H100 复训、重跑物理评测或真机验证。

- [知识库详情](../../wiki/entities/metacircle-supermimic-speedrun.md)
