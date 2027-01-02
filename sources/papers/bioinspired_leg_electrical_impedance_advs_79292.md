# Bio-Inspired Robotic Leg with Electrically Tunable Mechanical Impedance for Sub-Millisecond Perturbation Response

- **类型：** paper
- **作者：** Toshihiko Fukushima, Steven L. Zhang, Mustafa Orhon, Johannes R. Walter, Yasunori Toshimitsu, Andrew K. Schulz, Christoph Keplinger
- **机构：** Max Planck Institute for Intelligent Systems、OMRON SINIC X Corporation、University of Colorado Boulder（以论文署名为准）
- **原文：** [DOI 10.1002/advs.79292](https://doi.org/10.1002/advs.79292) · [PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875176/) · [Europe PMC 全文 XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13875176/fullTextXML) · [作者主页](https://tsfk.me/publication/advs_2026_fukushima/)
- **日期：** Advanced Science 2026-12-16 Early View, e79292；2027-01-02 核对。
- **通读：** 未完成
- **核对范围：** 已取得 Europe PMC 发表版完整 XML，读正文 Introduction、Results §2.1–2.6、Discussion and Conclusion、作者贡献、利益冲突、数据声明、图1–6及图注；出版者补充 PDF（7.4 MB）403、PMC 下载返回准备下载页、Europe PMC 补充包超时，S1–S10、Table S1、五段影片及详细测试方法未取得，不能称正文与补充完整通读。已从作者 Edmond 数据 DOI 实际下载固件并核对 README、核心任务和过零逻辑。
- **开放资源：** [Edmond V1](https://doi.org/10.17617/3.KLAUSG) 实际公开 MIT 控制固件 ZIP；当前文件列表只有固件，未见独立原始测试记录或完整机械 CAD；论文 CC BY 4.0。论文列有 HASEL 相关专利与 EPO 申请，MIT 固件许可不等于硬件专利授权。
- **对应节点：** [机器人腿电调阻抗](../../wiki/entities/paper-bioinspired-leg-electrical-impedance.md)

## 原文证据索引

- §2.1–2.2 / 图1–2：通过软静电换能器耦合串联电路与机械系统，电压、串联电容和串联电阻改变力-位移以及耗能行为；平板电容仿真为示意，不等同于真实 Peano-HASEL。
- §2.3–2.4 / 图3–4：软袋液体介质的电容随几何变化，反驱造成电荷流动；串联电阻增大一般增加耗能，但高阻值/高频可能反转，不能简单线性等同阻尼系数。
- §2.5 / 图5：单自由度导轨落地，电压 0→6 kV 最大压缩比 26.6±0.1%→21.4±0.1%（各 n=5）；串联阻值试验首周期耗散 81.0→85.6 mJ（各 n=6）。
- §2.6 / 图6：10 kHz 采样控制结合电路切换，作者报告检测至电路输出 0.1–0.2 ms；电压固定关闭 n=7 与主动切换 n=9：峰值力 10.7±0.1→7.9±0.1 N，耗散 47.9±0.8→107.2±1.9 mJ；从均值重算相对变化 −26.17% / +123.80%。薯片破损数均值 3.0±0.0（n=3）→0.8±1.2（n=5），不是每轮零损坏。
- §3：台式高压放大器、受控导轨实验，并未验证完整移动多足机器人或通用电磁伺服；更紧凑电源、其他电路拓扑是未来研究。
