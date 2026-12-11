# RynnWorld-Teleop

> 来源归档（国内具身开源全景）

- **标题：** RynnWorld-Teleop
- **类型：** repo
- **机构：** 阿里巴巴
- **链接：** https://github.com/alibaba-damo-academy/RynnWorld-Teleop
- **分类：** 遥操作与数据采集
- **入库日期：** 2026-09-06
- **一句话说明：** 阿里巴巴 开源项目 RynnWorld-Teleop（遥操作与数据采集），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md`](../../wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)

## 开源状态

- **已开源（Apache-2.0，2026-12-11 复核 `@ e0f4780`）：** 公开 Stage 0/1/2 训练（`finetune.py`、`core/streaming/train_distill.py`）、非流式（`inference_user.py`）与 FP8/compile 流式（`inference_streaming.py`）推理脚本、8 组 `example/` 样例及 HF `Alibaba-DAMO-Academy/RynnWorld-Teleop` / `RynnWorld-Teleop-Causal` 权重（Apache-2.0）；需另下载 `Wan2.2-TI2V-5B-Diffusers` 底座权重，下游策略训练与真实硬件遥操作驱动不包含在本仓库。

## 对 wiki 的映射

- [wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md](../../wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)
