# VLA-Fabric（arXiv:2610.23018）

- **原文版本：** [arXiv:2610.23018v1 PDF](https://arxiv.org/pdf/2610.23018v1)
- **核对范围：** 17 页原文；重点 §3–6、表 1–3、附录的固定权重干预及多臂设置。
- **通读：** 已完成

**复核要点：** 表 3 真机三臂传递 16%→56%，四臂共同操作框架 36%→60%；每个硬件任务收集 50 条示范，每策略配置 25 次实机试验。

> 来源归档（paper）

- **标题：** VLA-Fabric: Learning Interaction for Composable Multi-Arm VLA Agents
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.23018>
- **PDF：** <https://arxiv.org/pdf/2610.23018>
- **项目页：** <https://nebulis-lab.com/VLA-Fabric/>
- **代码：** <https://github.com/NEBULIS-Lab/VLA-Fabric>
- **入库日期：** 2026-11-01
- **线索来源：** [模型还在思考，目标已经移动：机器人评测该把时间算进来吗？](../blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)（具身智能小站，2026-11-01）
- **一句话说明：** VLA-Fabric保留各臂独立感知和动作输出，在模型内部学习跨策略通信；两种架构及三、四臂任务验证协作，强调通信机制需要随骨干重新实现。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-01）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 核心摘录（公众号转述，未核验原文表格）

- 每只机械臂一个VLA，显式交换协作信息。
- VLA-Fabric保留各臂独立感知和动作输出，在模型内部学习跨策略通信；两种架构及三、四臂任务验证协作，强调通信机制需要随骨干重新实现。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-vla-fabric](../../wiki/entities/paper-vla-fabric.md)
- [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-01-56-papers-technology-map.md)
