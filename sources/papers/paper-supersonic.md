# SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation

- **作者：** Zhengyi Luo、Jinhyung Park、Fernando Castañeda、Chenran Li、Qingwei Ben、Ye Yuan、Tingwu Wang 等，NVIDIA。
- **原文：** [作者主页](https://nvlabs.github.io/SuperSONIC/) · [SuperSONIC v0 PDF](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf)。
- **版本：** 2026-12-18 官方技术报告 v0，123 页；PDF SHA-256：`7358bbd6c80f59ff8cad1abb6d2adcfb90e3378b31e44441eaf6965cfa85687b`。
- **核对范围：** 正文 §1–9 与附录 A–H 分段通读，从作者原版读取图注及可提取图内标注、公式和表格，并抽查渲染。参考文献仅核对书目信息，未把其引文另算为已通读。重点复核 §5.4 潜码重拟合、表 7–11 真机与重试设置、表 27 解码维数、附录 F 部署链路、附录 H 记录重叠与模拟碰撞设置。
- **通读：** 已完成
- **2026-12-21 后训练复核：** 重新核对同一 SHA-256 的 v0 §5.5、图 29、图 33、表 4–5 与附录 E；对照官方项目页和作者[发布串原帖](https://x.com/zhengyiluo/status/2133984773743976930)（[公开存档](https://xitter.cf/zhengyiluo/status/2133984773743976930)）。严格真机楼梯指标 88%→98% 指 50 次上楼与 50 次下楼合计，不是单独下楼；脚尖对比是定性展示。
- **复现边界：** 官方入口仍标注 Code coming soon；仅核对报告及公开项目页，未运行权重、控制器、仿真或真机。

## 2026-12-26 项目页复查

[NVIDIA 官方 Agentic Control](https://nvlabs.github.io/SuperSONIC/#agentic) 文本全文核对：Skydive GUI 7.7 min 六件物品分类，Astra API 7.5 min 八段导航五次递送，均为单次真机展示、3× 播放；未独立播放视频或测量。S0、S1 仍独立，Code Coming soon。用户提供的 NVIDIA-AI-IOT/supersonic 无法公开访问。
