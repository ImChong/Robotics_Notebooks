# MemSeek 官方项目与后续初步结果

- **项目页：** <https://dscho1234.github.io/MemSeek/>
- **项目 PDF：** <https://dscho1234.github.io/MemSeek/MemSeek.pdf>
- **代码：** 官网 Code soon；[固定同名网站仓 08745b7](https://github.com/dscho1234/MemSeek/tree/08745b718e53b69e1798db2c65c96dda171f0c59) 公开 Astro 静态项目、PDF、图像与视频（372路径）；未发现策略训练、推理、部署或模型 checkpoint。站点模板 CC BY-SA4.0 不等同于模型许可。
- **数据：** <https://huggingface.co/datasets/sehoonha/memseek-dataset> 已公开；license TBD。
- **核验日期：** 2026-12-29
- **核对范围：** 实际 HTTP 下载原项目 HTML（69KB）、正文全部章节、Code soon 和 Dataset 出口、三张官网图表（逐图看标注）及站点固定 Git 树/README。视频为作者演示，有3×/4×或变速标注；未逐条下载全部视频，未把视频速度视为算法延迟。

## 论文和官网时间边界

官网新增的 [主动搜索](https://dscho1234.github.io/MemSeek/_astro/search.BhpAPViv.png) 图（MemSeek / scripted / π0.5 / GR00T）：毛巾20.4 /31.7 /40.7 /38.9s，玩偶18.1 /38.0 /41.4 /39.8s；按图上中位数复算约35.65–56.28%节省。与 v1 毛巾20.6 vs34.2设置数字不同，不将其当成 v1 的完整对照。

[记忆消融图](https://dscho1234.github.io/MemSeek/_astro/memory_abc.C4Kz_N3X.png)：P无扫描66.7/25，N20/16.7；镜像79.5/1.6；左76.5/16.7，右71.4/87.5。

[隐藏目标重新进入视野](https://dscho1234.github.io/MemSeek/_astro/hidden.XC1SQKlK.png)：毛巾39.0s/88.2% 对π0.5 108.8s/66.7%；玩偶46.0s/90.5%，π0.5 30.8%，scripted 0%；未达50%者无中位数。不是最终抓放成功率。网站 M 示例两项对照 4.5 vs17s、3s vs 未找到，属于选定演示，未公开各组样本量、全部原始试验和评估脚本。

## 映射

- [MemSeek](../../wiki/entities/paper-memseek.md)
