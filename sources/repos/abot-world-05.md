# ABot-World-0.5 官方源码

- 仓库：<https://github.com/amap-cvlab/ABot-World>
- 固定版本：[ad97aac0bf68ad3751e8927da2699f42fc5637b7](https://github.com/amap-cvlab/ABot-World/tree/ad97aac0bf68ad3751e8927da2699f42fc5637b7)
- 核验日期：2026-12-05

仓库 Apache-2.0。abot_world/iris/stream_cli.py 通过 load_streaming_model 读配置，按块调用 generate_next_block 和 decode_block_and_write，保存 origin.mp4 与 result.json。README 区分 Iris、Iris-BiT 权重和旧版资料；500h、4D 数据入口不等同全量训练语料。未下载权重或实测推理。

- 知识节点：[对应详情](../../wiki/entities/paper-abot-world-05.md)
