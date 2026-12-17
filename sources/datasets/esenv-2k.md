# ESEnv-2k · 首批房间级仿真环境

- **类型：** 数据集与官方发布资料
- **项目页：** https://embodiedsmith.github.io/esenv-2k/
- **数据集：** https://huggingface.co/datasets/ES-Lab/ESEnv-2k
- **发布仓库：** [EmbodiedSmith 项目 Hub，fb1d0ac](https://github.com/EmbodiedSmith/embodiedsmith-project/tree/fb1d0ac1891b863e2f4013cfa66cacfc2436f239)，为发布说明，不是生成器源码。
- **固定版本：** [Hugging Face 6de32e3](https://huggingface.co/datasets/ES-Lab/ESEnv-2k/tree/6de32e359ada1eb448a9a1696aff530fccede579)，首批于 2026-12-15 发布。
- **原论文：** https://arxiv.org/abs/2610.07969v1
- **核对范围：** 官网公开说明、内联 Three.js GLB 加载器、作者发布 README、数据卡、固定版 CSV 与 Hugging Face API 文件清单；不含所有场景文件内容或运行验证。
- **通读：** 已完成

| 证据 | 核对结论 |
|---|---|
| [固定版 env_index.csv](https://huggingface.co/datasets/ES-Lab/ESEnv-2k/blob/6de32e359ada1eb448a9a1696aff530fccede579/env_index.csv) 与 API | 20 个唯一环境类型各 10 个变体，200 个 USDZ 索引路径与仓库列表完全相符；索引合计 40,649,626,977 字节，不含视频等 |
| 交互 Demo 源码 | `pick` 缓存并加载低分辨率 GLB，`sharpen` 在支持设备上尝试升级；当前场景确认后替换，不执行物理 |
| 官网方法与发布 Hub | Text-to-Sim，非真实房间重建；首批可访问，余下环境和生成器待发布，未核实明确的数据许可证 |

[数据集详情](../../wiki/entities/dataset-esenv-2k.md) · [原论文节点](../../wiki/entities/paper-agentic-2610-07969.md)
