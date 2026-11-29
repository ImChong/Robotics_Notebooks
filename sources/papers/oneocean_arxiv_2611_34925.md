# One Ocean, Many Tasks: A Data-Grounded Simulation Suite and Benchmark for Marine Robotics

- **作者：** Shuaijun Liu、Qifu Wen、Xingwei Chen、Xinwen Hu、Feiyang You、Sijia Chen、Ningxin Su
- **机构：** 香港科技大学（广州）、波士顿大学（Boston University）、上海交通大学（Shanghai Jiao Tong University）、腾讯（Tencent）
- **版本：** arXiv:2611.34925v1，2026-11-25；预印本。
- **原文：** [摘要](https://arxiv.org/abs/2611.34925) · [HTML](https://arxiv.org/html/2611.34925v1) · [PDF](https://arxiv.org/pdf/2611.34925v1)
- **项目：** [作者项目页](https://nebulis-lab.com/OneOcean/) · [源码归档](../repos/oneocean.md)
- **核对范围：** v1 全文（含任务与双后端、主要实验和局限）和附录 A–F（数据契约、任务完成标准、工程默认值、评测和诊断）。
- **通读：** 已完成

## 核对记录

- 将 GEBCO 水深和 Copernicus Marine GOPAF 水平海流及可选潮流合并为 NetCDF。核心后端固定时间、深度切片，场景后端推进数据时钟。tiny 只有一个近表层，scene/public 实保有 26 层至约 186 m；不等于模拟 3D 潮流或竖向速度。
- 10 项任务、三级难度，主表为核心 6DoF、每任务每级 50 回合。启发式 Tier 2/3 84.6%/29.0%，行为克隆 58.6%/6.0%；时间计入失败超时，动作能量代理不含推理成本，近碰比也不是实际碰撞率。
- 高层语言模型只提议分配或路点，操作仍依赖共有低层控制、约束和回退。外部四场景各级每场景 30 次路线跟踪，平均成功率 44.2%/24.2%；目的是移植验证而非模拟器吞吐对比。
- 简化对角 6DoF 不含附加质量、科氏与恢复力、推进器分配、双向流体耦合。海流产品契约和 ROS 2 冒烟验证是接口证据，不是现场保真验证。

- **Wiki：** [OneOcean](../../wiki/entities/paper-oneocean-marine-robotics-benchmark.md)
