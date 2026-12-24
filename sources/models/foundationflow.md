# FoundationFlow 官方模型卡

- **模型：** <https://huggingface.co/nvidia/FoundationFlow>
- **权重文件：** foundationflow_v1.pth
- **发布日期：** 2026-12-21（模型卡）
- **许可与访问：** 模型卡公开可见；HF 要求登录、共享账户信息并接受条款才能读取文件。非商业研究 NVIDIA License 与嵌入的原版 DINOv3 License 并存。
- **核对范围：** 通读固定发布仓 model_card.md，核对 HF 可见卡片及门控提示、输入输出和评测协议；未登录或取得权重文件。
- **通读：** 已完成

13.9M 可训练参数加约 300M 冻结 ViT-L/16；输入为两张 RGB uint8 图、两张 float32 米制深度与共享 3×3 K；输出每像素 (H,W,2) 像素光流、(H,W) 逆深度变化、(H,W,3) 米制三维流。表格平均值来自作者评测。卡片明确模型是研究用途，不应将单元预测误差当机器人系统安全或任务通过标准。需按源码把缺失深度与尺度以及相机参考系处理好。

[论文](../papers/foundationflow_arxiv_2612_02196.md) · [源码](../repos/foundationflow.md) · [实体](../../wiki/entities/paper-foundationflow.md)
