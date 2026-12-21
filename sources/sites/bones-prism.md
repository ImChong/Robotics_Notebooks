# BONES PRISM：官方演示与 RP02 数据说明

- **发布方：** BONES Studio（波兰华沙）。
- **原文：** [BONES Studio 官方动态：PRISM 演示](https://pl.linkedin.com/company/bonesstudio)（以 330,133 段动作开头的条目） · [官方数据目录：RP02](https://bones.studio/datasets)
- **核对范围：** 通读官方 PRISM 演示帖全文及 RP02 数据说明，核对官方 GitHub、Hugging Face 组织入口以及 NVIDIA SuperSONIC 项目的数据来源说明。演示的 0:13 遮挡细节来自发布者文字，未逐帧测量、未取得原始轨迹。未找到独立技术报告。
- **通读：** 已完成

## 公开材料说明

- 演示取一段 BONES RP02 的人体动作，复用动作并更换场景、照明和机位。发布者指出，约 0:13 箱沿挡住指尖，但渲染前的动作源仍有对应帧的三维信息。没有公开误差或标定结果可据此认定每帧真值精度。
- RP02 数据说明列出同步骨架与手部动作、脸部、第一视角双目、音频、多视角视频和时间标注；这是 RP02 的采集目录，不代表 PRISM 会导出所有字段。
- 截至 2026-12-22，公开材料未列出 PRISM 的渲染源码、命令行入口、许可证或该演示的素材与轨迹下载。BONES-SEED 的申请入口不等于 RP02 或 PRISM 开放。
- [NVIDIA SuperSONIC](https://nvlabs.github.io/SuperSONIC/) 把 BONES 动捕列为运动跟踪训练数据之一；不能据此说该控制器用了 PRISM 的渲染视频。

## 对 wiki 的映射

- [BONES PRISM](../../wiki/entities/bones-prism.md)
