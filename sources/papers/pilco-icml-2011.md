# PILCO: A Model-Based and Data-Efficient Approach to Policy Search

- **类型：** 会议论文（ICML 2011）
- **作者：** Marc Peter Deisenroth、Carl Edward Rasmussen
- **原文：** [作者条目](https://www.deisenroth.cc/publication/deisenroth-2011-c/)；[Cambridge 作者 PDF](https://mlg.eng.cam.ac.uk/pub/pdf/DeiRas11.pdf)，8 页，SHA-256：`6f34abaa935fe326120d5f4206c9cf0df97369986fc6f31c7456ea7ee93a9bfc`。
- **通读：** 已完成
- **核对范围：** §§1–4、式 (1)–(32)、算法 1、表 1 与图 1–5。区分 GP 单步模型、多步矩匹配、可微代价和实机数据采样；实车摆 §3.1 的经验时长为 17.5 s，表 1 约为 20 s；它不是训练墙钟耗时。5 自由度独轮车的表 1、图 4 是仿真。
- **源码核对：** [作者仓 UCL-SML/pilco-matlab 固定提交](https://github.com/UCL-SML/pilco-matlab/tree/a0b48b7831911837d060617903c76c22e4180d0b)。读取 README、LICENSE、`scenarios/cartPole/cartPole_learn.m`、`base/trainDynModel.m`、`base/learnPolicy.m`、`base/applyController.m`、`base/rollout.m`。README 版本 0.9（2013-07-04）；许可证采用 BSD 三条款形式。此脚本走 MATLAB 仿真对象，不是 2011 年真实装置的驱动；本次未执行。
