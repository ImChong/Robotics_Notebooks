# Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces

- **作者与机构：** Yixian Zhang、Yi Nie、Zuojun Li、Huanming Zhang、Jing Wei 等，通讯作者 Chao Yu；清华大学、Striding AI、Infinigence、中关村学院，报告日期 2026-12-14。
- **原文：** [作者项目页](https://lento-1.github.io/) · [PDF](https://lento-1.github.io/lento-1.pdf) · [项目源码仓固定 PDF](https://github.com/lento-1/lento-1.github.io/blob/8da4c791b94a97aede76de4c862b67bd3267feab/lento-1.pdf)。核对时官网 arXiv 按钮禁用，未确认独立 arXiv ID。
- **核对范围：** 48 页报告正文与附录 A–G，重点为 §2 接口消融、§3 仿真与真机、§4 数据与 SFT、§5 延迟、§6 局限及附录 C/F/G 的接口和计时定义。
- **通读：** 已完成
- **官方实现与发布：** [RPent](https://github.com/RLinf/RPent) · [Lento 开发分支](https://github.com/RLinf/RPent/tree/76c81bbe18d6888b4a9801312a05cf4f0fc3e415) · [RUAInfer](https://github.com/RLinf/RUAInfer) · [RLark](https://github.com/RLinf/RLark) · [官网列出模型](https://huggingface.co/RLinf/Lento-1.0)（未验证下载与权重许可）。
- **核验边界：** 未执行真机、仿真或下载权重；技术报告的端到端部署图不当作单仓可运行证明。

## 本次复核

2026-12-15：补核对 [arXiv:2612.18627v1](https://arxiv.org/abs/2612.18627v1) 正文表 3 与附录；[模型卡](https://huggingface.co/RLinf/Lento-1.0)明确标注 Apache-2.0。0.89 秒是稳态单动作且去掉网络上传影响的口径，不能外推为整回合十倍加速。未下载或执行权重。
