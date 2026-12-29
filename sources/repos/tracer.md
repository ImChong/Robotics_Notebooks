# TRACER 官方源码

- **链接：** https://github.com/robbyant-research/TRACER/tree/5d02c86d6184619dcbdc6e169f1a21a139406de0
- **许可：** 原创推理代码 Apache-2.0；上游 HY-WorldPlay/HunyuanVideo 条款及 LingBot CC BY-NC-SA 4.0 独立。
- **通读：** 已完成
- **核对范围：** README、benchmark.py 入口、quant/tracer.py、tracer_checkpoint.py 与下载脚本、推理配置及测试目录。

发布是预拟合修正推理，**没有敏感度采样和校准源代码**；仅GPTQ/TurboBoA可运行，SVDQuant/DVD-Quant仅论文对比。TracerLinear先执行量化线性层再加α/r低秩分支，校验paired权重模型族、位宽与来源。Linux Python3.10 Ada SM89 CUDA toolkit12.4/PyTorch2.5.1 cu121，Humming指定版本需配置。下载脚本默认旧FelixYuan-YF仓库名，显式HF_RELEASE_REPO=Robbyant-Research/TRACER可正确解析相匹配两文件。

实际执行下载脚本和benchmark的dry-run均退出0，打印HYWorld GPTQ W4A8 paired文件、runner与77帧对应配置；未加载权重、运行GPU或执行真实校准。

[知识页](../../wiki/entities/paper-tracer.md)
