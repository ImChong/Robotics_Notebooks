# NIST 装配任务板与 NVIDIA Factory 原始技术入口

- **NIST 官方：** [Assembly Performance Metrics and Test Methods](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly)（2026-10-01 更新）。
- **NVIDIA 官方技术博客：** [Advancing Robotic Assembly with a Novel Simulation Approach Using NVIDIA Isaac](https://developer.nvidia.com/blog/advancing-robotic-assembly-with-a-novel-simulation-approach-using-nvidia-isaac/)（2022）。
- **上游模拟器：** [MuJoCo Warp 官方文档](https://mujoco.readthedocs.io/en/latest/mjwarp/) · [开发仓库](https://github.com/google-deepmind/mujoco_warp)。
- **核对范围：** 2027-01-02 核对 NIST 任务板1–5的能力分类与 ATB1 的公开 CAD/复制说明/评分协议入口、Factory 关于标准件间隙和装配资产、仿真接触耗时的说明。未下载具体 CAD 或确认 XOS9000 的自定义实现；这些来源不能证明 XOS9000 的实验指标。
- **通读：** 未完成
- **关键区别：** ATB1 是多种插入、啮合和螺纹操作评测板，NVIDIA Factory 根据实际装配公差修正模型，公开覆盖 ATB1 的仿真资产。Factory 文章列出 ATB1 38 种独立零件和 60 个模拟资产，这不是 XOS9000 视频声称的 20 个装配动作；[AlphaNIST](../../wiki/entities/paper-alphanist.md) 的 20 类任务也不是整板独立真机通过率。
