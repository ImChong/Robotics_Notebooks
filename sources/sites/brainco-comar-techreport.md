# CoMaR and RevoHuman 官方技术报告

- **原文：** <https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report>
- **机构：** 强脑科技（BrainCo）
- **论文：** <https://arxiv.org/abs/2612.22294v2>
- **设备：** <https://braincotech.github.io/brainco-revohuman-sdk/revohuman/>
- **代码：** <https://github.com/BrainCoTech/brainco-revohuman-sdk>
- **数据：** <https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman>
- **通读：** 已完成
- **核对范围：** 官网完整 HTML 正文，Abstract、章节 01–08、References、附录 A.1–A.5 及交互图表的文本与数值；与 6 页 arXiv v2 对照。未下载视频、大数据、设备实测。
- **核验日期：** 2026-12-25

## 报告相对论文补充的测量边界

- taxel 在 CAD 安装几何上的名义坐标，不是逐点标定；软组织/TPU 环变形、穿戴和人体关节轴偏差未分别标定；法向读数为传感器名义单位，逐 taxel 力校准、机械采样延时未验证，未测剪切或关节力矩，掌部无 taxel。
- 单关节单样机、54 静止窗、0–90°、离线双表回放静态 RMSE 0.0383°，不等于整手动态精度或厂家额定 ±0.5°。
- 500 mm 杠杆与 20 相机动捕对照，HV 的位置 RMSE 2.9/3.2 mm、姿态 RMS 0.3/1.0°（平移/八字）；每条记录拟合对齐，可能低估误差。
- Appendix A.2 时钟映射残差最大 576 µs；真事件对齐剔除恒定偏移后，头/左腕/右腕追踪 P95 9.16/3.84/5.01 ms，最大 11.51/4.46/6.24 ms，运动相关延迟仍未补偿。这两个指标不是同一延迟、不能直接相加。相机 P95 0.33/1.14/0.95 ms。
- 50 个静态指尖目标 hold，RevoHuman 5.26 mm（中位 4.50，范围 1.8–14.2），视频 19.82 mm（中位 17.45，范围 4.5–48.4）。度量从目标到末节表面，不是单个有效 taxel 定位。
- 75 任务 ×10 次/条件；失败与未记录均计入。采集耗时按每 1000 成功段归一。论文 104 任务、约 100 h/18000 段为作者报告快照，实际公开 HF 文件数量与版本另核。
