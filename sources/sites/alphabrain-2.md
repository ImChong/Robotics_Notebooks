# AlphaBrain 2.0 官方技术博客

- **机构：** 智平方 AI² Robotics XLab
- **项目页：** <https://alphabrain2.ai2robotics.com/>
- **原文：** [72 页技术报告 PDF](https://ai2r-files.oss-rg-china-mainland.aliyuncs.com/research/AlphaBrain-2.0-Technical-Report.pdf)
- **核对范围：** 2026-12-29 直接 GET 成功（HTTP 200），核对双语正文、说明文字、架构与图表内容、演示标题及真实资源链接；未逐一下载/重放真机视频。2026-12-31 自本主机访问 `alphabrain2.ai2robotics.com` 与阿里云 OSS PDF 均超时（未复拉页面），但通过 GitHub / Hugging Face / arXiv 直接核查到代码仓与预印本状态更新。报告全文详见独立归档。
- **通读：** 已完成

官方网站 2026-12-29 可访问、报告链接有效，彼时页内 GitHub/Hugging Face 按钮标注 **Coming soon**。**2026-12-31 复核纠偏：** GitHub 组织 `AlphaBrainGroup` 实际上已于 2026-12-24 公开 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](../repos/alphabrain2_0_robocasa365.md)（commit `ed90710053`，MIT 附上游归因条款，仅 **RoboCasa365 eval-only** 推理评测代码，无训练代码）；但脚本引用的 Hugging Face 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` 与 `AlphaBrain2/RoboTwin` 匿名请求均返回 **HTTP 401**，且 [`arXiv:2612.45040`](https://arxiv.org/abs/2612.45040)（2026-12-28 提交）已被管理员移除（PDF 404）。既有 [AlphaBrain 框架](../repos/alphabrain.md) 对应 NeuroVLA，不冒充当前版本。

博客另称 SNN 头与脉冲脊髓、20ms/0.4W、200Hz 以上冲击响应，及九设置不确定性探测率 0.69、真机双臂 0.94；技术报告 §4.4/4.5 描述方法但未给同等实测协议和对应数字，且引用更早 NeuroVLA、SpikeFlowVLA 与 flow matching uncertainty 工作。保留为官方博客陈述，不能推断整套 4.8B 模型端到端 20ms/0.4W 或故障检测覆盖所有失败。报告未列 LIBERO-Pro 独立数字，博客提及套件不等于可核验成绩。

- [报告全文核读](../papers/alphabrain-2-technical-report-202612.md)
- [RoboCasa365 评测仓归档](../repos/alphabrain2_0_robocasa365.md)
- [机器人前瞻报道核验](../blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md)
- [Wiki 独立论文节点](../../wiki/entities/paper-alphabrain-2.md)
