# Hy World 3: Towards High-Resolution, Large-Scale, and Editable 3D Worlds Generation

- **论文：** [arXiv:2612.34622v2](https://arxiv.org/abs/2612.34622v2) · [PDF](https://arxiv.org/pdf/2612.34622v2)
- **版本：** 2026-12-21 v1，2026-12-23 v2（23 页）。
- **机构：** Tencent Hy（腾讯混元），Hy World Team。
- **署名：** Chenjie Cao, Junta Wu, Xuhui Zuo, Yisu Zhang, Yuning Gong, Zhenwei Wang, Coopers Li, Fan Yang, Hang Cao, Jianchen Zhu, Jiaxin Lin, Jinhao Zhang, Key Zhang, Lifu Wang, Peng He, Pengfei Wang, Penghao Zhao, Rui Chen, Rui Shao, Wangchen Qin, Xiang Yuan, Yi Sun, Yifei Tang, Yifu Sun, Yihang Lian, Yonghao Tan, Yuanbo Peng, Yuxue Yang, Yuyang Yin, Tengfei Wang, Chunchao Guo, Yonglong Tian。通讯 Tengfei Wang / Chunchao Guo；项目负责人 Chunchao Guo、Tengfei Wang、Chenjie Cao（p.18）。
- **项目：** [官方主页](https://3d-models.hunyuan.tencent.com/world/)；[在线产品](https://3d.hunyuan.tencent.com/sceneTo3D)；[站点核查](../sites/hy-world-3.md)。
- **核对范围：** 2027-01-02 通读 v2 pp.1–23，§1–5、式(1)–(2)、图1–15、贡献分工、参考文献目录；报告无独立附录。项目主页经浏览器读取完整技术和评测内容；未使用付费或登录体验，没有模型推理、作者原始评分或机器人任务复现。
- **通读：** 已完成
- **源码/权重：** 未见 v3 训练/推理仓库、权重或评测数据集；§4.5仅承诺日后释放游戏开发代码及3DGS整合，不等于 v3 开源。旧版 HY-World 2.0 的代码不作为本版本实现。

## 核心摘录（归纳）

1. §2.1：全景生成最高 8K；将视频扩散时序位置平滑迁移至 6D 相机位姿索引（式1），统一全景和透视新视角。
2. §2.2：前馈联合估计位姿、深度、点云和高斯；先初始化，再逐地点使用参考引导恢复、拼接一致的全景作为优化监督（式2），同时导出全局碰撞网格。
3. §2.3：Composer 由编码 Agent 反复渲染和修订脚本，拆出背景与物体，使用 Hy3D 生成独立 mesh，通过深度/参考几何定尺度、轮廓/地标和支撑/无穿透约束细化摆放，校准光影后输出 Blender 场景。
4. §3：200 场景，图6 全景总体偏好率对 Marble 1.1-Plus 83%、Hy-World 2.1 94%；图8 可探索 3D 综合分 3.07/5，3D 几何维度仅 2.66/5。评估是作者报告的第三方人工评分，不是机器人成功率、物理测量或数值仿真测试。
5. §4：局部增删补、组件编辑、白盒引导场景拼接、3DGS 持久参考下自回归漫游与游戏原型。模型运行速度和硬件配置未给出可复现量化表；内部 >1200 帧不等于公开基准或控制频率。

- **对 wiki 的映射：** [Hy-World 3](../../wiki/entities/paper-hy-world-3.md)、[生成式世界模型](../../wiki/methods/generative-world-models.md)、[机器人仿真场景生成](../../wiki/methods/robot-simulation-scene-generation.md)。
