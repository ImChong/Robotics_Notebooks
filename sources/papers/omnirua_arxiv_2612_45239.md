# OmniRUA: A Unified Model for Real-Time and Full-Duplex Robot-Use Agents

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.45239v1) · [PDF](https://arxiv.org/pdf/2612.45239v1) · [官方项目页](https://boss-server-ops.github.io/OmniRUA-Page/)
- **作者机构：** Yixiang Zhu、Chenxi Xu、Jiangtao Xu、Yonghan Jiang、Ruilong Wu、Yusong Hu、Xinyu Chen，HKUST(GZ) 与 OneRobotics。
- **通读：** 已完成
- **核对范围：** 17页论文正文及附录 A.1–A.8、表1–19、图注与参考文献；固定代码 README、部署指南、实验指南、关键模块、模型卡和文件元数据。未独立观看全部演示视频或运行完整模型。
- **代码：** [固定版本](https://github.com/boss-server-ops/OmniRUA/tree/8cf428e619657748f64c1b8b0ae3d66166d75030)，Apache-2.0；评测/inference release，训练未发布。
- **模型：** [9B v4](https://huggingface.co/heart666888/OmniRUA-9B/tree/030411629503d88d86477d4af32c71e1c3c431fd)，14文件20,909,054,966 bytes；[27B v4](https://huggingface.co/heart666888/OmniRUA-27B/tree/45ec0127cd2d06ad7d067f69335048114514240d)，27文件57,125,081,338 bytes，非 gated、Apache-2.0。两个模型含648M audio_tower；LFS 头 SHA前缀 bb8d863e/d288df56 与 v4 模型卡一致，旧 guide 前缀不同；未独立下载哈希核验。
- **验证：** 34 AST；官方 [verify_paper_numbers.py](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/experiments/verify_paper_numbers.py) 10个区块PASS，早期 JSON 版本与正文表1、8不同；原始 realtime_duplex_loop.py --mock、subsecond_voice_loop.py --dry-run 都正常退出；原 memory.py 3项 CPU 断言。未运行 CUDA/真实感知/机械执行。
 
## 固定入口

- [engine.py](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/uniduplex/engine.py)：浅层监控无 cache，后续视觉确认同步；SSE audio 两级 gate，推理锁。
- [memory.py](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/uniduplex/memory.py)：bounded消息账本，近似token统计，fixed-character truncation。不能替代完整真实 token 播放边界缓存回退。
- [audio_bridge.py](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/uniduplex/audio_bridge.py)、[stateful_deltanet.py](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/uniduplex/stateful_deltanet.py)。
- [实验指南](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/experiments/README.md)、[真机部署指南](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/docs/REAL_ROBOT_GUIDE.md)。
- [并发审计 C001/C002/C006](https://github.com/boss-server-ops/OmniRUA/blob/8cf428e619657748f64c1b8b0ae3d66166d75030/experiments/exp_audit_c126_v3b.py)；早期权重和脚本验证结果不自动证明论文最新全部数据。
- 真机halt cmd从音频块ready到指令，不含捕获或机械制动；0/误停来自代表演示分母，独立30×6试验统计任务成功。

## 知识映射

- [OmniRUA](../../wiki/entities/paper-omnirua.md)
