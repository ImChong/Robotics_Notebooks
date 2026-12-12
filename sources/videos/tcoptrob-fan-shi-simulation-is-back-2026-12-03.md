# Fan Shi：Simulation Is Back（IEEE RAS TCOptRob，2026-12-03）

- **类型：** 学术讲座录像。
- **讲者：** Fan Shi（National University of Singapore，Human-Centered Robotic Lab）。
- **活动：** IEEE Robotics and Automation Society Technical Committee on Optimization for Robotics（TCOptRob）2026–2027 虚拟研讨系列，2026-12-03 09:00–10:00 ET。
- **一手来源：** [主办方议程](https://www.tcoptrob.org/seminars/#line-up-and-video-links) · [讲座海报 PDF](https://www.tcoptrob.org/assets/flyer_FanShi_Dec03.pdf) · [主办方录像](https://www.youtube.com/watch?v=D9NWeXDxkxg) · [NUS HcRL 官方消息](https://nus-hcrl.github.io/)。
- **核对范围：** 通读主办方录像页显示的 10 章英语自动字幕，覆盖引言、正文、结论与问答（00:00–54:57）；用官方项目页和作者论文入口交叉核对缩写和研究身份。未获取独立幻灯片文件，不转存字幕。
- **通读：** 已完成

## 时间定位

| 时间 | 研讨会内容（转述） |
| --- | --- |
| [02:02](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=122s) | 真实数据仍重要；仿真的作用是把稀缺的真机观测变成可扩展的数据来源，不是证明真机不再需要。 |
| [07:29](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=449s) | 提出物理保真、任务覆盖、长程学习信号三道难题。以衣物多点和自接触说明，画面看似合理不保证约束和摩擦正确。 |
| [14:19](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=859s) | 展示折布策略：特权物理状态供教师学习；学生只接受深度图和本体状态并模仿教师。物性随机化及抓取滑脱扰动用于产生恢复状态。 |
| [20:57](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=1257s) | 部署时的另一条路径：从 RGB 估计布料状态，使用以基础策略为先验的并行 MPPI rollout 改进动作。 |
| [24:35](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=1475s) | 讨论用仿真发现策略的失败个例及辅助防护件共同设计；不是安全认证。 |
| [29:23](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=1763s) | 区分重建可渲染外观、让对象能交互，以及通过标准化观测对齐物理参数。 |
| [36:12](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=2172s) · [40:36](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=2436s) | 长任务的二值成功难以监督中间过程；视觉进度方法对齐示范片段与实际执行片段，遇到高不确定性时抑制进度误报。 |
| [52:12](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=3132s) | 问答：讲者把物理模拟也视为预测下一状态的一种世界模型；纯神经视频预测的外观优势不保证细粒度接触物理。 |

技术工作各自有独立出处：[FLASH](https://arxiv.org/abs/2604.17513)（训练侧）、[SILR](https://silr-cloth.github.io/)（执行侧）、[RARM](https://arxiv.org/abs/2606.22027)（奖励侧）。引用这些材料只用于标明技术线索，不把任何一个 arXiv 编号赋予讲座，也不把 RSS 或港科大同名场次当作此次录像。
