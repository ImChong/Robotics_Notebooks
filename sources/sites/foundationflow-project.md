# FoundationFlow 官方项目页

- **项目页：** <https://nvidia-isaac.github.io/FoundationFlow/>
- **论文：** <https://arxiv.org/abs/2612.02196>
- **代码：** <https://github.com/nvidia-isaac/FoundationFlow>（非商业研究许可，推理/评测）
- **模型：** <https://huggingface.co/nvidia/FoundationFlow>（需接受许可）
- **数据集：** <https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset>（数据卡可读，文件需授权）
- **核对日期：** 2026-12-24
- **核对范围：** 官网公开正文的架构、六域评测表、应用与失效示例文字、资源链接。未将交互式示例当独立复现。
- **通读：** 已完成

页面显示从真实 DROID 视频串接相邻流生成运动轨迹、估算相机轨迹并检测运动物体，明确这些应用视频仅作定性展示。3D 查看器的箭头已去除相机运动，不等于 Python API 原始输出天然世界系静态背景为零。反射、快速相机运动和模糊导致输入深度异常，可能在非运动区预测出假运动。主页已列源码、模型和 FFSD 数据入口，不再只是论文发布时的预告。

[论文归档](../papers/foundationflow_arxiv_2612_02196.md) · [源码归档](../repos/foundationflow.md) · [站内实体](../../wiki/entities/paper-foundationflow.md)
