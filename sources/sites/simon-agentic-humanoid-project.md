# SIMON 官方项目与研究者技术博客

- **原文：** [项目页](https://simon-agentic-humanoid.github.io/) · [一作技术博客](https://runpeidong.web.illinois.edu/blog/simon/index.html)
- **核对日期：** 2026-12-23
- **核对范围：** 项目页面完整可读正文及表格、作者页、开放入口；配套博客全文六节（世界坐标反馈、经验及技能、两条Sim-to-Real路线、信息瓶颈、失败和真实成本、开放问题）。未逐帧审阅演示视频，仅核对项目页给出的演示文字和统计。
- **通读：** 已完成（可读正文）
- **配套资料：** [论文 v1 归档](../papers/simon_arxiv_2612_35514.md) · [官方实现核查](../repos/simon-agent.md)
- **代码：** 2026-12-23（北京时间），项目页 HTTP 200，顶部 Code 指向 [SIMON-Agent](https://github.com/amazon-far/SIMON-Agent)（匿名浏览器和 HTTP 请求均返回 404），HERO-S 指向 [HERO-S 模型合集](https://huggingface.co/collections/Amazon-FAR/simon)（浏览器显示 404 错误页，网络响应实际为 HTTP 401）。源码和权重的公开发布状态待核实。
- **数据：** 影片指向 [SIMON 项目页媒体目录](https://huggingface.co/datasets/RunpeiDong/SIMON-project-page)（HTTP 200）。项目页未找到约 60 万段验证轨迹的公开训练集入口。

博客强调：经验规则不是执行代码，代码是研究者选择的表示而非智能体发现；真机每任务经验+技能文件约3.6–16.8KB，不包含另写的13–22份Python脚本。跨仿真到真机的任务匹配对照只做了茶罐一项，不能推广到其他任务；多分钟现场推理、接触反应不足和硬件热负荷仍限制速度与可靠性。
