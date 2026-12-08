# Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning｜VLD-WAM 作者原文

- **作者：** Jiangyong Huang、Yubin Hu、Mengya Liu、Song-Chun Zhu、Baoxiong Jia、Siyuan Huang、Nan Xue
- **机构：** Robbyant、北京大学、北京通用人工智能研究院（BIGAI，State Key Laboratory of General Artificial Intelligence）
- **版本：** arXiv:2612.07087v1，2026-12-04
- **全文：** [HTML](https://arxiv.org/html/2612.07087v1) · [PDF](https://arxiv.org/pdf/2612.07087v1)
- **项目主页：** <https://robbyant-research.github.io/VLD-WAM/>
- **代码：** [官方源码归档](../repos/robbyant-vld-wam.md)
- **核对范围：** 20 页作者 PDF 正文 §1–5、表 1–7、附录 A–G（架构、训练/评测协议、消融、RoboTwin、延迟、可视化、局限）；与仓库入口和模型列表交叉核对。
- **通读：** 已完成

## 核对结果

视觉教师冻结，未来帧只供训练监督；推理仍经当前图像、视觉特征及动作流匹配，不生成未来图像。DiT-L 在 RoboCasa-GR1 的 82.2% 来自每任务 1,000 条演示设定；LIBERO-Plus 的 85.7% 落后于表 3 中 NowWAM 的 87.7%。这两项都是仿真，不是真机结果。

- **Wiki：** [VLD-WAM](../../wiki/entities/paper-vld-wam.md)
