# MuJoCo、Newton、Genesis、Isaac Lab，具身智能仿真到底分几层？

> 来源归档（公众号原文；本页为归纳，未转载全文）

- **作者：** 具身智能研究室。
- **发布：** 2026-12-13 10:00（转载读取页标注）。
- **原始链接：** <https://mp.weixin.qq.com/s/OauLRDXeNyAUmItEs4bOfg>
- **读取入口：** [ReadGZH 文本版](https://api.readgzh.site/rd?s=OauLRDXeNyAUmItEs4bOfg)，核对标题、署名、五节正文及结尾原链；图片只按图注定位。
- **通读：** 已完成
- **核查日期：** 2026-12-14。
- **沉淀到 wiki：** [机器人仿真三层分工](../../wiki/concepts/robot-simulation-three-layers.md)。

## 正文归纳

1. **Newton 和训练接口：** Newton 同一 G1 示例能选择 MuJoCo 路径或 Kamino。对照 [Newton 固定提交的 G1 示例](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_g1.py)：MuJoCo 分支明确选择 Warp 而非 CPU；两个分支在 60 帧/仿真秒下分别用 6 和 4 个子步。Isaac Lab 的 Newton/MJWarp 路径与 mjlab 的直接 MJWarp 路径不能作为两个独立接触后端。[Isaac Lab 发布说明](https://github.com/isaac-sim/IsaacLab/releases)、[mjlab 仓库](https://github.com/mujocolab/mjlab)。
2. **Genesis 抓布：** 文章用 MJCF 导入与运行时求解说明区别：解析工具不负责随后的刚体时间推进。[Genesis World 发布日志](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/RELEASE.md)确认实验性 Libuipc 布料耦合支持。文章所引反向计时不作为通用性能结论。
3. **Alloy 多材料例子：** [官方仓库](https://github.com/argonrobotics-ai/alloy)区分刚体的 MuJoCo Warp／CPU MuJoCo、Newton 的 VBD 与 MPM、以及 Alloy 的 DFSPH 液体；Pour-v0 是接水任务，不是物理求解接口。
4. **SAPIEN 与 SuperDex：** [SAPIEN](https://github.com/haosulab/SAPIEN)提供场景接口和 PhysX 路径，ManiSkill 在其上定义学习任务。[SuperDex](https://github.com/facebookresearch/project_superdex)将自研物理、机器人建模与学习接口分别组织。
5. **NablaEngine：** [官方仓库](https://github.com/sailab-ai/NablaEngine)保留衍生代码的版权说明，并提供自己的 CUDA 计算与梯度接口。沿用部分代码或数学模型不等于运行时调用原引擎。

## 验证边界

代码只做静态核对；未执行仿真或复现性能基准。特别区分固定输入的指令回放与读取新观测的策略闭环，以及反向求导耗时与前向物理步耗时。
