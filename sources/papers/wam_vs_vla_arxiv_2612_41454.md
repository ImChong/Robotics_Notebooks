# WAM Beats VLA on Most Tasks in a Controlled Comparison

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.41454
- **全文：** https://arxiv.org/html/2612.41454v1
- **代码：** https://github.com/iPPLab/WAM-vs-VLA
- **权重：** https://huggingface.co/ipplab/WAM-vs-VLA
- **核对范围：** v1 HTML正文§§1–6，附录 A–F（A1–2/B1–2/D1–4及全部逐任务表），Table1–15与S1–S24、图注和公式；官方源码、配方及HF metadata。未逐视频查看所有示例。
- **通读：** 已完成
- **入库日期：** 2026-12-26
- **映射：** [WAM vs VLA](../../wiki/entities/paper-wam-vs-vla-controlled.md)

## 阅读归档

同expert设计独立权重，30层/638M/1024/4096/24×128，Qwen层F30/M30/L30；Wan-5B使用冻结5.68B UMT5，Qwen 8B，非同预训练/FLOPs。训练mask Q前缀不读action、action读prefix；W current不读future/action，future读current/future，action读current/action；Standard训练未来latent监督无未来K/V，推理只动作。独立时刻/噪声，首latent干净。10欧拉步32动作。A2真实LIBERO1712轨迹/277713窗（少于名义2000），RoboTwin27500中27225 train，RoboCasa2399中2361 train；21,700/29,365/50,850更新。LIBERO/RoboCasa相对EEF+gripper，RoboTwin绝对关节。

§4 40/50/24标准任务同权，62/20/32，所有基准平均胜但LIBERO只16/40胜，Long差4.60pp。Plus语言净+679、其余合计−34，整体+645；Pro语言净+583/908。原背景全5个W-WAM variants低于全部3 VLA；追加视觉数据反转。真机4任务各25，W78 Q72 π0.5外部93；干扰4×3×10 each，W pickup88/full48、Q68/32、π0.5 97/82。1000真机示范按200/400/200/200，30k更新，7关节+夹爪，30Hz同步16动作再等待。成功条件口径含1秒支撑清除/释放后1秒稳定；成功试验的完成时长不是全体统计。

§5数据RoboCasa nominal50/100/200/250，实际更新48620/50850/52220/52448，按轨迹窗口数不是严格同FLOPs；LIBERO追加12/24/51 per-task，其实际trajectory 2192/2672/3752与1712，实际倍率1.28/1.56/2.19；固定10epoch意味着更多训练更新。预算对比1.5×14 epoch47978 vs2×10 epoch48380。训练视频监督消融+10.65–16pp，所有6设置反转对M30；RoboCasa human-only Standard仍低于L30；Joint额外0.50–4.67pp，Plus 1.5×平均83.25→399.91ms（200单样本、12warmup、5090、固定图像/状态循环四指令，排除网络）。S24 W-WAM/Q-VLA 23.61/18.54GiB peak，不能外推低显存。直接跨注意力、Wan插值初始化有不同敏感性，不能认为一律有效。Appendix E逐任务和类别表（S13–S23）核对，模型汇总和任务/扰动单位不同；未进行新的模型推理或真实对照。
