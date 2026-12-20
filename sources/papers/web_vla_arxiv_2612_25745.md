# Web-VLA：用开放互联网视频预训练通用视觉语言动作模型

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.25745v1) · [PDF](https://arxiv.org/pdf/2612.25745v1) · [项目页 PDF](https://fffstrong.github.io/Web-VLA/Web_VLA.pdf?v=2)
- **版本：** arXiv:2612.25745v1，2026-12-16 提交，22 页。
- **作者：** Feng Jiang、YuAn Wang、Yuntian Wang、Yue Zhang、Shawn Xie、Yu Sun、Yifan Xie、Qian Li、Ruijun Zhang、Siyuan Ma、Xueyu Song、Yunpeng Mei、Yuanqi Yao、Jasper Lu、Zhenhao Shen、Haocheng Wang、Jinzhong Gu、Jiaqi Liang、Ruihai Wu。
- **机构：** 北京大学、字节跳动、加州大学伯克利分校。
- **项目页：** [官方项目页与开放范围核查](../sites/web-vla.md)
- **核对范围：** v1 摘要、§1–6、图 1–11、表 1–12 与附录 A.1–A.7，含数据整理阈值、OakInk 误差、数据组合、槽位与归一化、RSI 与逐任务测试、真机控制接口。比对项目页 PDF：正文和附录页提取文字一致，首页日期及版式不同；提交日期以 arXiv 记录为准。
- **通读：** 已完成

## 原文要点与知识页映射

1. **§3、附录 A.1–A.3：** 原始约 150 万小时中保留 85,242.59 小时完整片段，第三人称占时长 63.5%；只约 58.66% 的帧通过帧级有效性掩码。OakInk 第三人称全局关节误差由独立 WiLoR 的 213.25 mm 降到 109.82 mm；不能当作机器人定位精度。
   对 wiki 的映射：[Web-VLA 数据流程](../../wiki/entities/paper-web-vla.md#核心原理)。
2. **§4.1、表 7、附录 A.4：** 可变相机路数按 token 序列拼接，不为缺失视角补零；本体状态则对缺项补零并拼接有效位，动作只在有效槽和有效时间步计算训练损失。
   对 wiki 的映射：[VLA](../../wiki/methods/vla.md) 与 [Web-VLA 接口](../../wiki/entities/paper-web-vla.md#输入输出与索引)。
3. **§4.2–5、附录 A.5–A.7：** 数据配比搜索优化的是微调样本选择，不是部署时智能体在线控制。真机按平台各自微调、逐因素测试；30 Hz 控制步频不能解读为模型每秒推理 30 次。
   对 wiki 的映射：[动作分块](../../wiki/methods/action-chunking.md) 与 [Web-VLA 评估](../../wiki/entities/paper-web-vla.md#实验与边界)。
