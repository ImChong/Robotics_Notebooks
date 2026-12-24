# PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh

- **类型：** paper / VLA / WAM / inference
- **原文版本：** arXiv:2612.37657v1，2026-12-22，预印本
- **论文：** <https://arxiv.org/abs/2612.37657>
- **全文：** <https://arxiv.org/html/2612.37657v1>
- **PDF：** <https://arxiv.org/pdf/2612.37657v1>
- **项目页：** <https://wu-didi.github.io/PipeKV/>
- **作者：** Di Wu, Xiaohui Wang, Rongtian Shen, Lihao Shang, Zhiwei Feng
- **机构：** 东南大学（Southeast University）、东北大学（Northeastern University，China）、哈尔滨工业大学（Harbin Institute of Technology）
- **入库日期：** 2026-12-24
- **核对范围：** v1 HTML 全文 §§1–5、公式 1–5、图 1–7 对应文字和表 1–5、作者声明及参考文献；无独立附录。另直接打开官方项目页，核对方法、结果、演示标签与全部可见链接。
- **通读：** 已完成
- **开放状态：** 论文与项目演示可读；官方项目页未列实现、模型或训练数据下载入口，不将网页动画当作控制实现。

## 原文要点及映射

### 1. 条件缓存与十步流匹配（§§3.1–3.3）

上周期和当前观测分别产生逐层 KV。第 i 步固定前沿选取前 F_i 层的新 KV，其余层保持上一周期值；18 层、10 步时 F_i=2(i−1)，平均新 KV 占比 50%。每步仍执行全部 AE 层与 Euler 更新。前沿固定，不按实时就绪数量动态调整。

- 对 wiki 的映射：[PipeKV](../../wiki/entities/paper-pipekv.md)

### 2. 训练适配与同步（§§3.4–3.5）

同示范 episode 配对观测，历史索引在边界裁剪；训练依采样流时间选择混合 KV 前沿，保持原 flow-matching loss。独立 CUDA streams 用逐层 readiness event 控制依赖，跨设备须等待 KV 传输完成。episode 重置清历史及动作队列，首次全新 KV；计时到编码和去噪完成，不含后续动作执行。

- 对 wiki 的映射：[PipeKV](../../wiki/entities/paper-pipekv.md)

### 3. 评测边界（§4，表 1–5，图 3–7）

LIBERO 96.45% vs 全当前 KV 97.00%；LIBERO-Plus 81.67% vs 86.09%，相机视角扰动最大降幅 −11.82 个百分点。Fast-WAM RoboTwin 91.06% vs 91.80%。模型调用 p95 π0.5 176.83→127.49 ms、Fast-WAM 163.38→119.91 ms；项目页明确前者使用双 RTX 3090，后者对照单卡串行、双卡流水。真机移动目标 25/30 vs 18/30、积木收纳 27/30 vs 28/30；各法每任务 30 次试验，不是全部动态类别通用性。项目页与论文在历史 KV 相似度样本计数表述不同，保留原文各自口径。

- 对 wiki 的映射：[PipeKV](../../wiki/entities/paper-pipekv.md)
- [项目页归档](../sites/pipekv.md)
