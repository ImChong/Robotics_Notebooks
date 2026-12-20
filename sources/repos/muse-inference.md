# muse-inference：官方说明与入口 / Engine Source Notes

- **原文：** [GitHub](https://github.com/meta-models/muse-inference) · [对应 ExecuTorch 制品](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch)
- **核对范围：** README 安装、模型选择、工具接入、Python 和 HTTP 接口全页；核对 Apache-2.0、ROCm 文档、默认配置及 Python 下载、启动与后端运行入口，固定于提交 `2324b706ff1ff6d140b4cff1961caf16d2e0570b`。
- **通读：** 已完成
- [默认配置](https://github.com/meta-models/muse-inference/blob/2324b706ff1ff6d140b4cff1961caf16d2e0570b/default_config.toml)区分固定默认、目录制品和命令行覆盖；[runtime.py](https://github.com/meta-models/muse-inference/blob/2324b706ff1ff6d140b4cff1961caf16d2e0570b/python/src/muse_inference/runtime.py)处理本地导出、监听和启动；`glimmer.py` 依导出格式与运行环境选择相关原生路径，不表示兼容任意硬件。
- 只核对上述发布文档和入口，未逐行审阅上游 ExecuTorch 子模块，未下载大权重或做硬件吞吐基准。
