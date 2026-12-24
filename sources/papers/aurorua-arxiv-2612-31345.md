# AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

- **类型：** paper
- **原文：** [arXiv:2612.31345v1 HTML](https://arxiv.org/html/2612.31345v1) · [PDF](https://arxiv.org/pdf/2612.31345v1)
- **作者：** Rui Li、Zexin He、Chengkai Jin、Zhi Hou、Xingang Pan
- **机构：** 南洋理工大学 S-Lab、ACE Robotics
- **核对日期：** 2026-12-24
- **核对范围：** 复读 arXiv v1 11 页全文 §I–V、图 1–6、表 I–VIII；未独立列附录。另通读官方项目页公开文本及工具说明；嵌入视频未逐帧重放。
- **通读：** 已完成

## 摘录与核验

- **接口与方法：** 把失败回放到真正出错的那一轮，用审查提示引导重试，再用去掉提示的成功轨迹微调。
- **结果口径：** 论文表 VII 单臂分任务 5、4、3、2、3 次成功（各 5 次）；表 VIII 双臂两任务各 7/10。仿真审查与部署观察权限不同。
- **工程限制：** 续跑依赖可恢复的仿真快照与特权状态审查，不是在线真机训练。公开资源已更新，详见官网、源码与模型卡归档。

- **对照条件：** 表 I 中 80.9% 为不使用评测经验、两种设置宏平均；含经验闭源 Harness VLA 82.4%。表 VI 3.1/18.1/163.5 秒为单 A800、请求串行至完整工具调用，不含执行。
- **训练与局限：** 610 个仿真任务，约 2,800 教师轨迹与约 2,300 成功恢复轨迹；第二轮 81.8%，非默认第一轮 80.9%；审核特权只用于训练。第 V 节列四项限制：数据与动作多样性、工具调用与代码生成能力、真实环境难以回滚、迭代仍有改进余地。

## 关联材料

- [独立详情](../../wiki/entities/paper-aurorua.md)
- [官网归档](../../sources/sites/aurorua-project.md)

- [源码归档](../repos/auro-rua.md)
- [模型归档](../models/aurorua-27b.md)
