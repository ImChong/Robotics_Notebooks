# RoboForcing: Streaming Action-Conditioned World Models across Embodiments

- **原文：** [作者发布](https://arxiv.org/abs/2612.28590v1) · [PDF](https://arxiv.org/pdf/2612.28590v1)。
- **核对范围：** arXiv v1。18 页，正文 §1–5、附录 A–C、算法 1、图 1–11 和表 1–7，并查看 PDF 渲染。
- **通读：** 已完成
- **复现边界：** 总参数 30B、每 token 激活约 2.9B，二者不可互换；PSNR 是画面保真，不是策略成功率、抓取力精度或碰撞验收。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/UNIA0735/roboforcing-code/blob/c2254898449131f89253bd22ff39e02a6c2c2644/lingbot_video/inference_backend.py)（静态核对，未执行）

- **正文核对补记：** §3.6 和表 1 中，81 帧对应首帧加 20 个四帧潜块；学生 101 次 block forward = 1 次预填充 + 20×（4 次去噪 + 1 次 KV 写入），教师 1621 次含每步双分支 CFG。这是约 16 倍的前向次数差，不是画面帧率或墙钟速度。表 2–5 中，最终 Causal-DMD 相对 Causal-CD 的成对 PSNR 中位变化为 −0.28 dB，但在人类子集 30 个案例上的归一化手部关键点误差中位降 0.006，23/30 改善。
