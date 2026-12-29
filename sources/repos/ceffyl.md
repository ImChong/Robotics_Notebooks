# CEFFYL 官方实现

- **类型：** repo
- **链接：** <https://github.com/rhodriguerrier/CEFFYL>
- **固定提交：** [b65975eb](https://github.com/rhodriguerrier/CEFFYL/tree/b65975eb7cda1d04a663dc072aa2ff3d1683725f)
- **论文：** <https://arxiv.org/abs/2612.11240v1>
- **项目页：** <https://rhodriguerrier.github.io/CEFFYL/>
- **模型：** [HF 固定版本 ac490e60](https://huggingface.co/rhodriguerrier/CEFFYL/tree/ac490e60de26cacbe867033e6c1ca3a4dc151417)
- **核对日期：** 2026-12-29

README 与核心入口：`train_CEFFYL.py`、`train_CEFFYL_desc_head.py`、`point_track_eval_CEFFYL.py`、`models.py`、`dataloaders/sg_benchmark.py`；27 个 Python 文件 AST 解析通过。未下载权重或执行 GPU 训练/评测。评估器接受 horse10 及 sg_horse/sg_dog/sg_cat，使用已经生成的裁剪、掩膜、标注，不包含从任意新视频生成 SAM3 掩膜的独立评测入口。论文公式严格限制占据阈值；实现 `--filter_w_occup` 对占据低于 0.9 的候选距离乘 10，并非彻底剔除，之后按 topk25 和归一化描述符点积重排。

HF 模型仓库公开且非 gated，四个 checkpoint 每个 776,885,322 bytes（约 777 MB）；三个 Showground tar 合计 15,820,462,080 bytes。已读 30 条来源清单与逐视频许可，未下载大文件核验其实际内容/哈希。权重卡 CC BY-NC 4.0；仓库没有根 LICENSE，只有 VGGT/DINOv2 第三方许可，不能推定作者新增代码获 OSI 许可。视频帧 CC BY 3.0 或 CC BY-SA 3.0；标注、掩膜和裁剪框的许可待定。VarenPoser 点图不再分发，需按其上游许可生成。合成狗猫训练数据 API 401，尚未确认可公开获取。

