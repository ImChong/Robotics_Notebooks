# RoboLiveMem 论文原文核对

- **版本：** arXiv:2611.30047v1，2026-11-23；[PDF](https://arxiv.org/pdf/2611.30047v1) · [HTML](https://arxiv.org/html/2611.30047v1)。
- **作者：** Yunbei Zhang、Yuyou Zhang、Janet Wang、Ming Liu、Yijiang Li、Yikai Wang、Weirui Ye、Ding Zhao、Jihun Hamm；Tulane、CMU、Amazon、UCSD、MIT。
- **核对范围：** 正文 §1–6、附录 A–D，重点核对表 2–5、表 11、图 4–6；对照官方项目页与固定代码版本。独立复跑不在此次范围。
- **通读：** 已完成

## 核对摘记

- 真实感层有 16 个 BEHAVIOR-1K 场景、半真实层有 8 类 MuJoCo 厨房任务、受控层有 5 类 ManiSkill 任务。正文称共 34,176 回合，表 4 的三层小计为 31,296，二者不可直接等同，论文未在该表给出完整对账。
- 主结果 97%→50% 是 BEHAVIOR-1K 的状态改变回合、8 个 Claude/GPT 模型的平均值，不是所有模型或所有回合总均值。附录 C 的观测、动作预算、推理额度和计时方式因层级与 harness 而异。
- 附录 D 的受控多次换位子集在执行前复核后仍有 12.5–57.5 个百分点的可见与隐藏差距，九个模型的成对置信区间均排除零。这里没有现实机器人测试。
- [官方项目页](https://robolivemem.github.io/) · [源码核对](../repos/robolivemem.md)。
