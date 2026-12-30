# OmniSense-Bench 官方评测数据

- **链接：** [Hugging Face 固定版本](https://huggingface.co/datasets/Omni-Verses/OmniSense-Bench/tree/c5e2d804f57c99467f68c3ff52a64e9e35e8e6da)
- **代码与评测：** https://github.com/Omni-Verses/Omni-Agent/tree/af231250b073917ac1e1e6a3d8a660e0e103fd29/bench
- **许可：** 输入归档整体 CC BY-NC 4.0；任务规格和合成输入 CC BY 4.0；第三方数据各自条款。
- **核对范围：** 数据卡、仓库与 HF manifest、dev/test JSONL、238 份 truth.json、官方评分实现与相关单测。
- **通读：** 已完成

公开非 gated。清单两端完全一致：1,187 文件，851,890,348 B；压缩归档 688,855,160 B，公布 SHA-256 0bd35d6e46cee31c1b74b9f0494bd0604b8806e1b326c292070a7d398930d015。未下载完整归档，因此未独立计算其哈希；构造输入的生成脚本未包含在发布中。

独立统计 238 份 truth.json：S1=245、S2=120、S3=158、S4=34，共557；M1=104、M2=218、M3=25、M4=95，共442。测试 S1=150、S2=79、S3=107、S4=25，M1=64、M2=150、M3=9、M4=73；开发 88 条、测试 150 条 JSONL，与论文一致。抽取模型不读取真值，Python 比对数值/时间容差、标签及非确定答复；每任务等权、M4 独立。没有重新执行论文模型或数据生成。

[知识页](../../wiki/entities/paper-omni-agent.md)
