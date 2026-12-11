# In the Eye of MLLM: Benchmarking Egocentric Video Intent Understanding with Gaze-Guided Prompting
- **核对范围：** 正文 §§1–5 与附录 A–E：核对 913 段视频、1,757 题、三种注视提示、表 3/8/9 以及眼动估计和场景代表性限制。静态阅读代码仓固定提交 `c288b5e444dc056cb0e5ffaf96396e47f34e5f9e` 的 [README](https://github.com/taiyi98/EgoGazeVQA-Plus/blob/c288b5e444dc056cb0e5ffaf96396e47f34e5f9e/README.md)、[LICENSE](https://github.com/taiyi98/EgoGazeVQA-Plus/blob/c288b5e444dc056cb0e5ffaf96396e47f34e5f9e/LICENSE) 与 [文本注视评测入口](https://github.com/taiyi98/EgoGazeVQA-Plus/blob/c288b5e444dc056cb0e5ffaf96396e47f34e5f9e/test_tool/qwenvl_test/test_gaze.py)。未运行或读取需授权的视频数据。
- **通读：** 已完成

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision)
- **分组：** 25 Gaze Attention & Intention Prediction
- **编号：** 062/249
- **入库日期：** 2026-08-10
- **arXiv：** <https://arxiv.org/abs/2509.07447v2>
- **出处：** NeurIPS 2025 Datasets and Benchmarks Track
- **论文：** [作者原文 HTML](https://arxiv.org/html/2509.07447v2) · [PDF](https://arxiv.org/pdf/2509.07447v2)
- **代码：** <https://github.com/taiyi98/EgoGazeVQA-Plus>
- **项目：** <https://taiyi98.github.io/projects/EgoGazeVQA/>

- **Highlights（清单）：** The EgoGazeVQA benchmark systematically evaluates the ability of multimodal LLMs to infer user intent via eye movement signals
- **沉淀到 wiki：** [`wiki/entities/paper-sa-ego-062-in-the-eye-of-mllm-benchmarking-egocentric-video.md`](../../wiki/entities/paper-sa-ego-062-in-the-eye-of-mllm-benchmarking-egocentric-video.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 保留目录索引；全文核查以上述原文为准，不转存正文 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-ego-062-in-the-eye-of-mllm-benchmarking-egocentric-video.md`](../../wiki/entities/paper-sa-ego-062-in-the-eye-of-mllm-benchmarking-egocentric-video.md)
- 列表实体：[`wiki/entities/awesome-egocentric-vision.md`](../../wiki/entities/awesome-egocentric-vision.md)

## 关键边界

- 表 3：Qwen2.5-VL-72B 的综合分从 60.5% 升至 GazeS 的 66.3%；表 9 同一骨干用模型自行估计的眼动只达 61.5%，不应混作同一输入条件。表 8 属跨数据集 LoRA 实验，不能归因为所有模型都能从热图同等受益。
- 作者项目页的代码链接现跳转至 [EgoGazeVQA-Plus](https://github.com/taiyi98/EgoGazeVQA-Plus)；仓库许可证为 MIT，[数据集卡](https://huggingface.co/datasets/taiyi09/EgoGazeVQA) 标注 Apache-2.0，并设访问授权界面。未检验全部上游视频许可。
