- **核对范围：** 通读 `alibaba-damo-academy/RynnWorld-4D@2c74853` 的 `README.md`、`rynnworld4d_policy/README.md`、`scripts/rynnworld4d-stage1.sh`、`scripts/rynnworld4d-stage3.sh`、`scripts/rynnworld4d-policy.sh`、`rynnworld4d_policy/policy_conf/train_config.yaml`、`finetune_rynnworld4d.py`、`inference-sft.py`、`rynnworld4d_policy/train.py`、`rynnworld4d_policy/serve_rynnworld4d_policy.py`、`rynnworld4d_policy/policy_models/vpp_policy.py`、`rynnworld4d_policy/policy_models/module/wan_feature_extractor.py`、`rynnworld4d_policy/policy_models/edm_diffusion/flow_matching.py`
- **通读：** 已完成

# RynnWorld-4D

> 来源归档（官方源码与国内具身开源全景）

- **标题：** RynnWorld-4D
- **类型：** repo
- **机构：** 阿里巴巴达摩院（DAMO Academy, Alibaba Group）、港中大（CUHK）、湖畔实验室（Hupan Lab）
- **链接：** <https://github.com/alibaba-damo-academy/RynnWorld-4D>
- **项目页：** <https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io>
- **论文：** [arXiv:2607.06559](https://arxiv.org/abs/2607.06559)（[论文摘录](../papers/rynnworld_4d_arxiv_2607_06559.md)）
- **权重：** Hugging Face <https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-4D>；ModelScope <https://www.modelscope.cn/models/DAMO_Academy/RynnWorld-4D>
- **许可证：** Apache-2.0（第三方 `third_party/*` 保留各自上游许可证）
- **分类：** 世界模型 / 4D 生成与操作策略
- **入库日期：** 2026-09-06（2026-12-07 核对源码 `@2c74853`）
- **一句话说明：** 阿里巴巴达摩院等开源的 4D 具身世界模型与操作策略仓库，包含三阶段世界模型训练/推理（基于 `Wan2.2-TI2V-5B`）、`rynnworld4d_policy` 流匹配动作头及 OpenPI WebSocket 真机服务接口。
- **沉淀到 wiki：** [`wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md`](../../wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md)

## 开源状态

- **已开源**（代码 + Stage-3 权重 + 示例数据，Apache-2.0；**未完整公开** 2.544 亿帧 `Rynn4DDataset 1.0` 全量数据集，仅随仓附带世界模型 `data/sample.json` 与策略 `data/tianji_sample/` 3 条 Tianji Pick-Place 示例 episode）：
  - **前置依赖权重**：需自行下载 `Wan-AI/Wan2.2-TI2V-5B-Diffusers`（世界模型与策略均必需）及 `depth-anything/Depth-Anything-3`（仅 `RynnWorld-4D-Policy` 推理阶段在线估深必需）。
  - **世界模型入口**：三阶段脚本 `scripts/rynnworld4d-stage1.sh` / `stage2.sh` / `stage3.sh` 调用 `finetune_rynnworld4d.py`（DeepSpeed + Accelerate）；推理入口 `inference-sft.py` 输出 `rgb.mp4`、`depth.mp4` 与 `flow.mp4`。
  - **策略与真机服务入口**：`scripts/rynnworld4d-policy.sh` 调用 `rynnworld4d_policy/train.py`（Hydra 配置 `policy_conf/train_config.yaml`）；`rynnworld4d_policy/serve_rynnworld4d_policy.py` 封装为 OpenPI `BasePolicy` WebSocket 服务（默认监听 8099/8000 端口，`smoke_test_serve.py` 验证）。
  - **工程实现差异备注**：`rynnworld4d_policy/README.md` 说明策略训练支持将主相机图像增强裁切至 `224x224`（比 `480x640` 提速约 3×，单卡 `batch_size=1` 约占 ~43 GB 显存）；服务端 `serve_rynnworld4d_policy.py` 读取配置文件 `wan_height=480, wan_width=640` 对原始头戴相机图做中心裁切，并使用预计算的 UMT5 文本嵌入与 EMA 可训练参数覆盖（跳过重复加载冻结的 3 分支主干权重）。

## 对 wiki 的映射

- [wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md](../../wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md)
