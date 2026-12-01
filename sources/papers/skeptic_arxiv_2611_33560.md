# Skeptic: Grounding Failure Diagnosis for Robot Skill Discovery

> 一手论文归档（arXiv:2611.33560 v1）

- **类型：** 论文 / arXiv 预印本
- **原文：** [arXiv:2611.33560](https://arxiv.org/abs/2611.33560) / [v1 PDF](https://arxiv.org/pdf/2611.33560v1)
- **作者：** Wenfang Sun、Jianghao Deng、Wenzhe Yin、Yingjun Du、Cees G. M. Snoek
- **机构：** 阿姆斯特丹大学、华南师范大学
- **提交日期：** 2026-11-25
- **入库日期：** 2026-12-01
- **通读：** 已完成
- **核对范围：** v1 正文 §1–5、表 1–3 与附录 A–H；核对官方项目页及仓库入口文件。
- **项目页：** <https://wenfangsun.cn/Skeptic/>
- **代码仓库：** <https://github.com/lmsdss/Skeptic>

## 核心论文摘录

### 1. 执行事件与物体终态（§3.2）

失败开发运行的动作返回、本体读数和深度关键帧按调用对齐；保留夹爪开度、目标余差、接触区域可见表面和已分割物体终态。读数、视觉观察和推断分别标记。

- **对 wiki 的映射：** [Skeptic：基于执行证据诊断失败并发现机器人技能](../../wiki/entities/paper-skeptic.md)

### 2. 修复与技能入库（§3.3）

协调器调度编程 worker 和独立 verifier。LIBERO-Pro 中源程序需在 15 个开发种子通过至少 8 个，且 verifier 独立复现获 sound；外部守护进程复核并提交只读技能库。

- **对 wiki 的映射：** [Skeptic：基于执行证据诊断失败并发现机器人技能](../../wiki/entities/paper-skeptic.md)

### 3. 对照与失效（§4、附录 E–H）

冻结 Qwen3.8-27B，保持程序修订预算、初始库和接口相同；两次主实验中 LIBERO-Pro 80 任务留出成功率 63.4%→78.3%，Robosuite 7 任务 35.3%→47.0%。真实操作和模型迁移未验证。

- **对 wiki 的映射：** [Skeptic：基于执行证据诊断失败并发现机器人技能](../../wiki/entities/paper-skeptic.md)

## 开放边界

仅两个仿真基准、主比较只有一个冻结模型；未做真机验证，终态摘要也只覆盖程序已分割物体。公开仓库说明覆盖 LIBERO-Pro 80 任务，未确认 Robosuite 完整复现入口。

- [项目页核查](../sites/skeptic.md)
- [源码核查](../repos/skeptic.md)
