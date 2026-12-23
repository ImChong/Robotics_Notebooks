# ZDTaichu5.1-RUA-SFT 官方数据卡

- **类型：** dataset
- **发布方：** TaichuAI
- **链接：** <https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT>
- **镜像：** <https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT>
- **固定 HF 版本：** e3c675bdc173602f71ea0a5b638a683747d8c50a
- **核对范围：** 全文官方数据卡、HF API 文件列表、metadata/stats.json 与 schema.json、load_trajectories.py 与 convert_to_swift.py 逻辑，并以合成回合做 loss mask 小测试（非原始轨迹复现）、ModelScope 发布页身份。未下载全部 222 TAR 分片、未核验每条轨迹/模型生成标签。
- **通读：** 已完成
- **入库日期：** 2026-12-22

24,607 条仿真轨迹（9,607 成功，15,000 失败）；612,671 监督助手轮及 593,858 图像。失败轨迹的 train=1 共 402,301 轮，转换器按轮映射 loss。全部为 train；LIBERO 原 130 suites、RoboCasa Pretrain300 等训练范围不等于评测。CC BY-NC 4.0 及基准/生成模型上游条件。

2026-12-23 复核 HF API，数据公开且无需申请。固定版本的 [LICENSE](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT/blob/e3c675bdc173602f71ea0a5b638a683747d8c50a/LICENSE) 声明 CC BY-NC 4.0，并列出LIBERO（MIT）、RoboCasa（代码 MIT、资产 CC BY 4.0）、RoboTwin 2.0（MIT / Apache-2.0）、RoboDojo（MIT），以及 DeepSeek-V4.1（MIT）与生成 RoboDojo 轨迹的 OpenAI 模型使用条款。 复核使用 PyArrow 读取索引，确认 24,607 行、222 个分片路径，监督轮次和图像计数字段合计为 612,671 与 593,858。
