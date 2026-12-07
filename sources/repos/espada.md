# ESpaDa: Extracting Spatial Data from Internet Videos

- **类型：** RGB 空间标注工具 / VLM 到 VLA 迁移实验
- **机构：** 俄罗斯联邦储蓄银行人工智能（Sber AI）的 [Frontier AI 团队](https://github.com/frontier-ai-next)。
- **源码：** [官方仓库](https://github.com/frontier-ai-next/ESpaDa) · [固定版本 4188383](https://github.com/frontier-ai-next/ESpaDa/tree/4188383359e54cdcea31521f9b7402701e9081d0)（2026-12-04）。
- **许可：** 自有代码 Apache-2.0；YOLO-World GPLv3、默认 Depth Anything 3 权重 CC BY-NC 4.0、PerspectiveFields 为 Adobe Research License，后者限制非商业使用及再分发。外部模型与数据分别按上游授权。
- **核对范围：** 官方 README、Docker / native 运行说明、迁移实验及论文协议差异、CLI/生产 DAG、状态恢复代码、示例输出和 LICENSE。论文标题见 README；未找到可核验的独立论文全文，故以发布的工具为本次归档主体。
- **通读：** 已完成

从只读图像输入运行 `bash docker/run.sh annotate`，容器入口验证两组 VLM 凭据与输入后执行 `espada run`。`src/espada_pipeline/pipeline/spec.py` 定义 11 阶段依赖，`runner.py` 使用 AsyncDagRunner 并打开按样本持久化状态；审查和校验后才写出分片。

`transfer/prepare_espada.py` 按场景隔离训练与验证并记录 provenance；Notebook 01 LoRA 微调 SmolVLM2-500M 并导出合并权重，Notebook 02 冻结该骨干并与原始骨干对照训练动作专家和状态投影。在匹配的 LIBERO Spatial 初始状态上比较原始与扰动观测，非论文全套评测。

本地通过原生 CLI dry-run、3 项 CLI 配置根路径测试和 4 项模拟服务响应的重试测试；未调用外部服务、运行模型、安装 GPU 镜像或重做仿真实验。

- 对应实体：[ESpaDa](../../wiki/entities/espada.md)。
