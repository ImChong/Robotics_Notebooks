# 灵巧操作分层策略综述：作者项目页与时序示意

- **入口：** [交互式分层与 200 毫秒时序](https://sage-physicalai.github.io/dexmanip_survey.github.io/#layers) · [作者英文 PDF](https://sage-physicalai.github.io/dexmanip_survey.github.io/assets/main_en.pdf)。
- **核对版本：** [网页源码](https://github.com/Sage-PhysicalAI/dexmanip_survey.github.io/blob/8204ff772c8b38ac50e934e5e3eaa4be038969d3/index.html)的 `#layers`、`timingSvg` 与时间轴脚本。网页英文附件共 57 页，与 56 页的 [arXiv v1](https://arxiv.org/pdf/2612.24999v1)为同一综述的两个发布入口；未把它们当作同一个 PDF 文件。
- **图示读法：** 0–200 ms 内，关节伺服 500 Hz，原始触觉采样最高 180 Hz，相机 30 Hz，视觉重规划范围 1–10 Hz（图中取 10 Hz）。脚本把滑移发生、触觉检出、下一帧分别标在 40、63、约 66.7 ms。23 ms 是这张图里的发生到检出时间差，不是手指完成纠偏的时延或所有系统的上限。下一帧到来不等于已经重规划。
- **开放边界：** 这是作者的网页示意与论文，不是机器人控制器源码或实测日志。图示引用 SlipSense；这里不把图中固定时刻写成 SlipSense 的实测时间分布。
