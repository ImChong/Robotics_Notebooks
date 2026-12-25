# OpenXNav: A Generalist Physical Agent for Any Open-World Navigation

- **论文：** [arXiv:2612.39195v1](https://arxiv.org/abs/2612.39195v1) · [PDF](https://arxiv.org/pdf/2612.39195v1)
- **发布时间：** 2026-12-23（v1）
- **作者：** Han Zheng、Zhe Chen、Yijian Li、Guli Zhang、Kaixuan Wang、Xiaozhi Chen、Shaojie Shen、Ming Yang、Tong Qin
- **机构：** 上海交通大学（SJTU）、卓驭科技（Zhuoyu Technology）
- **项目页：** <https://zyt-aim.github.io/OpenXNav/>
- **代码入口：** <https://github.com/ZYT-AIM/OpenXNav>（预告）
- **通读：** 已完成
- **核对范围：** arXiv v1 完整15页，§1–4.5、Fig.1–4、Eq.1–6 及31条参考文献，无独立附录。官方项目HTML的资源、系统配置、演示与署名，以及官方仓库固定提交 README和文件树；未执行模型或真机。
- **核验：** 2026-12-25

## 原文结果口径

- 16次野外试验、十种设置、5.270km，全程未人工接管运动；3次需要人协助物理交互（门禁、电梯按钮、装餐）。1.723km送餐不是自主机械臂取餐。
- Habitat-GS 38个配对五目标：全历史 SR5 89.5%、SPL 54.3；去历史图像73.7/39.7、滑窗71.1/29.6；保留图像去位姿86.8/54.1。SR5 从34/38降至28/38；只有聚合数，不推断 McNemar 显著性。150段中133全部访问并主动Stop。
- OpenNav-100：像素91/77.69 SR/SPL，BEV77/67.40、离散59/53.23。LightNav-0 59/55.72，语言子任务串联57/50.18（未联合训练）。
- 同100路线异步相对串行均耗时42.88→32.27s，累计等待中位数5.92→0s；3条有短时等待。350轮背景压缩6次，峰33,924 token，25轮段均值2.16–3.30s；无压缩最后25轮6.01s。真机推理2–5秒不等于控制频率。
- 真实几何射线由LiDAR占据地图求交（非由VLM预测米制距离），在源帧位姿反投影，在当前位姿规划；仅当前捕获视图用于新Move。历史视觉与位姿是推理上下文，低层定位仍使用 Elevator-LIO。

## 开放边界

[官方仓库快照](https://github.com/ZYT-AIM/OpenXNav/tree/28d489a06158f19135bad3cd4004be049472490c) README 明确等待发布代码，只有README与演示图片/GIF；无模型权重/部署入口或LICENSE。上游 SCAN-Planner、Elevator-LIO 是独立公开项目，不能代替 OpenXNav 的模型工具编排。项目页公开演示，不是逐回合原始轨迹/独立复现。

- [项目页归档](../sites/openxnav.md)
- [知识节点](../../wiki/entities/paper-openxnav.md)
