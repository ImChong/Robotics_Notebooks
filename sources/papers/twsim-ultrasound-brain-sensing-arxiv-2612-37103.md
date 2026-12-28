# Simulating Ultrasound Brain Sensing Through the Human Skull: An Open-Source Framework for Wearable BCI Design

- **论文：** [arXiv:2612.37103v1](https://arxiv.org/abs/2612.37103v1)，[HTML](https://arxiv.org/html/2612.37103v1)，[PDF](https://arxiv.org/pdf/2612.37103v1)，2026-12-22。
- **作者与机构：** Adam Cohen Hillel，独立研究者（Independent researcher）。
- **核对范围：** v1 13 页全文 §§1–6、图 1–5、表 1–3、Code and data availability 与参考文献，无另列论文附录；同步核读仓库 README、DATA.md、三个方法文档与核心接收、检测及回放实现。
- **通读：** 已完成
- **代码：** [官方源码](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator)，详见 [源码归档](../repos/adamcohenhillel-twsim.md)。

## 核心事实与证据

1. §2：复用三维 CT 介质的 k-Wave 发射幅值与 256 路头减水参考回波，以近似直线路径、散射、组织/探头运动和电子噪声构造各阵元接收信号；ADC 逐样本量化后再波束形成。20 个均为开发头模型。
2. §3：五段 0.5 s 基线和五段响应，五秒是拼接采样证据而非连续生理记录。5/252 的置换尾部排名在可交换性假设下给出约 1.984% 假警上限，运动系统性变化时无保证；4096 个重叠组合不是独立受试者。
3. §4.1–4.3：运动 0.30→0.45 mm/s RMS、血回波不变时，基线/空间逆滤波/校准/二者结合假警率 38.06%/48.14%/5.31%/5.57%。目标功率占比中位数 49.30%→64.21% 不表示检测更好。所有完整接收器未达到五秒 80% 平均检测目标。更大运动变化即使校准也可超过 99% 假警。
4. §4.4–5：流体近似缺骨剪切波、独立脑脊液层；附加平板弹性模型并非真实颅骨验证。4 mm 偏心重复实验校准仅保留 16.01%/4.43% 目标功率增益（流体/弹性）；ADC 舍入可反转运动导致的功率变化。独立数值基准、实测声场及流室对照未校准运动颅骨完整链。
5. Code and data availability：H1 已缓存数值模型、合成平板分数及统计表公开；原始 CT/MRI、完整三维声场、原始剪辑未分发。固定种子回放仅验证实现一致性。未推断神经活动或解码语言。

对 wiki 的映射：[twsim](../../wiki/entities/paper-twsim-ultrasound-brain-sensing.md)。
