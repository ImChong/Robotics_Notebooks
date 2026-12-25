# DexLoop：官方网站、报告和汇总表格仓库

- **类型：** repo
- **链接：** https://github.com/dexmal/dexloop
- **版本：** 58cb7016e4fec91f6200fb99d85fa418eb8c4b42，commit message 为网站初始提交；截至 2026-12-25。
- **项目页：** https://dexmal.github.io/dexloop/
- **论文：** https://arxiv.org/abs/2612.29272v1
- **核对范围：** 完整目录树、README、package.json、site/assets/data/README.md、5份CSV、docs/source-snapshot.json、静态服务及校验入口、证据图与预录影片回退逻辑。
- **通读：** 已完成

## 公开资源与不公开边界

- `site/index.html`、`site/assets/` 和 `site/playground/` 为静态报告、可交互图示和 Three.js 预录演示；`python3 scripts/serve.py --host 0.0.0.0 --port 8793 --base /dexloop/` 启动本地网站，`npm run check` 校验页面、翻译、来源哈希及资产。不是 Agent Gateway 或云端训练服务。
- `site/assets/data/table-3.csv` 至 `table-7.csv`：作者汇总数据、任务、次数、成功数、工作流耗时、GPU配置；Table3与4的成功数按论文百分比×20推导，非逐回合原始日志。源快照记录随仓 PDF 的 SHA256 1783f2be219b8a65934b7df4d4c83a7eaa063b79e6a135de5b6fa94db1b3c02c；本次下载 arXiv v1 文件 SHA256 e1c07e752d7438a10d8fa54a9b913e1102d50de5b25951a58f3eae1b4e2b5428，项目页 PDF 下载60秒超时，未取得该二进制，故未独立验证仓库快照哈希；不能将不同二进制混同。
- 16单任务（320回合）成功298次，Table30 V2 子集190/200，追加108/120。工作流比较每任务每方法一训练 run，20次最终无干预回合；与Table3不同 run。3.9–8.3倍是15.5–33h / 4h的周转时间比，并非 GPU 单步提速。跨机四任务与持续学习四到八任务也是独立实验。
- 未见 Gateway/Bridge、Rollout/Replay/Learner 可执行训练部署源码、权重或原始示范轨迹；未见仓库 LICENSE，不把公开网页自动当成自由再分发许可。未运行策略，未复现作者结果。

- [官方数据目录](https://github.com/dexmal/dexloop/tree/58cb7016e4fec91f6200fb99d85fa418eb8c4b42/site/assets/data)
- [原文档案](../papers/paper-dexloop.md)、[项目页档案](../sites/dexloop.md)
- [实体页](../../wiki/entities/paper-dexloop.md)
