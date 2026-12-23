# JoHan 官方项目页

- **标题：** JoHan | Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery
- **URL：** <https://hypnosxc.github.io/JoHan-project/>（方法节：`#method`）
- **网站源码：** <https://github.com/HypnosXC/JoHan-project>
- **核对日期：** 2026-12-23
- **论文：** <https://arxiv.org/abs/2610.10512>（归档见 [`sources/papers/johan_arxiv_2610_10512.md`](../papers/johan_arxiv_2610_10512.md)）
- **代码：** <https://github.com/HypnosXC/JoHan>（归档见 [`sources/repos/johan.md`](../repos/johan.md)）
- **模型权重：** <https://huggingface.co/HypnosXC/JoHan_pretrained>
- **署名作者与机构：** Chen Xu¹, Yunqi Li¹, Binbin Huang¹, Brent Yi², Shenghua Gao¹, Yi Ma¹ — ¹The University of Hong Kong，²UC Berkeley
- **开源状态：** **部分开源** — 项目页头部明确提供 GitHub 推理代码与 Hugging Face 权重（ViT-H/512 step 145,000 RAW）入口；截至 2026-12-23 未提供训练代码、训练数据、EMA 权重、bbox refiner 权重或世界系 SLAM 对齐脚本

## 页面内容摘要

1. **演示视频区（`#videos`）：** 展示 4 段对齐的 2D–3D 手部运动视频（HOT3D · 01/02 移动相机、HO3D · 01/02 静态相机），对比预测与真值 2D 关键点。
2. **交互式 3D 浏览器（`#world`）：** 基于 Three.js 加载 HOT3D 世界系重建序列，可切换显示 JoHan、Ground truth、HaWoR、手腕轨迹与重建场景。
3. **方法总览（`#method`）：**
   - 联合运动先验（两个 flow-matching 分支共享全帧视频特征同时生成 2D 关节轨迹与局部 3D 姿态）
   - 2D-Guided Fusion（每步将 2D 分支当前干净预测按可见性加权注入 3D 分支）
   - 几何全局恢复（结合相机内参用 PnP 将局部 3D 关节对齐至还原后的像素 2D 关节，得到相机系朝向与平移）
   - 展开的时空生成器图示（visual cross-attention + spatial self-attention + temporal self-attention + AdaLN-Zero）
4. **引用信息：** arXiv:2610.10512 BibTeX。

## 映射到 wiki

- [`wiki/entities/paper-johan.md`](../../wiki/entities/paper-johan.md)
