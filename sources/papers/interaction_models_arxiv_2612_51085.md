# Interaction Models: Foundations, Advances, and Opportunities

- **论文：** [arXiv:2612.51085v1](https://arxiv.org/abs/2612.51085v1) · [PDF](https://arxiv.org/pdf/2612.51085v1)
- **作者：** Chengbin Liang、Borui Kang、Jianan Shi（共同一作）、Yukun Cui、Yueran Zhong、Chunxun Zhang、Qizhen Wang、Hangjie Yuan、Zixiang Zhao、Qi Zhu、Zhijin Qin、Tao Feng、Minlie Huang（后两位通讯）
- **机构：** Tsinghua University、Zhejiang University、ETH Zürich、LingX Intelligence；论文 † 为清华实习生，未为实习成员编造额外机构。
- **项目：** https://interaction-models.github.io/
- **资源列表：** https://github.com/Chengbin-Liang/Awesome-Interaction-Models（项目官网主动链接认可，当前 GitHub Web/API/raw/ls-remote 未能取得列表内容）
- **核对日期：** 2027-01-02；v1 2026-12-31，PDF 44页 SHA256 8727e723be1e536c7d9843e20288c3803ce6551b9c86313a98c4d44b3273ca48；正文 §1–9、图1–19、表1–8 可提取正文全部读完（表内图标可能无法完整文本提取）；参考文献187条为定位索引，未逐篇阅读。
- **通读：** 已完成
- **性质：** 综述而非新模型、统一新实验或开源软件实现。具体研究数字为作者对原始引用的摘录，并非本综述或本次新实验。

## 关键归纳

- 四个交互维度：轮次/全双工、模态、主动性、能力；语音输入输出、视听感知、视听生成及 Agentic 执行作为不同配置，执行可叠加在每种输入输出配置上。级联/Thinker–Talker/统一骨干是架构维度，不等同于半双工/全双工；生成、承诺播放和实际接收分开。
- §3 语音：同长度暂停可能是话内迟疑或 turn end，短 backchannel 不应被误判为中断。训练监督需独立两路音轨、事件与时间；损失可对 speech/text、控制标签和偏好分别处理。§3.3 引用 Lychee-FD：yield 85.3→95.9%、误停 50.5→12.8%；仅分析 cue 到来时 assistant 仍在说话的样本。Sophon-Realtime v2 98.1%→97.6%，首声音中位 5.58→1.22s，但真正口头答案 5.6→12.5s，不能把首声低延迟视作完成速度。
- §4 视听：监听/输出同时运行，音频或视觉都可能触发打断或新响应；时间同步、视觉采样和压缩具有不同漏检风险；模型帧级决策评测与真正连续交互评测不同。
- §5 同步语音/视频生成：音频驱动头像与联合生成可各自全双工；生成、排队、已提交播放、实际播放是不同生命周期。中断需要分别核对旧声音/口型停止和新回答，不要求头像所有反馈停止。听中思考需记录 planning 开始，正确第一句话单独不足证明修订。
- §6 Agent：直接调用／委派／混合，任务身份和版本、调用前旧请求失效检查、回参过期检查、许可确认和结果实际播放回执。初始正确动作不能因未来用户修改而被回溯判负；不可把未来观测或未返回工具结果泄漏给模型。Joi-Bench-Task 5 agents×140 cases，平均问答后恢复49%、暂停后74%；Grok Voice 3.0 新增项20/20报告，全6项仅10/20达标。引用 SALMONN-duo 委派成本下降71.8→62.7%，task success 63→64%，两项安全指标却变差。全双工语音停播不同于任务取消或回滚。
- §7 数据 24 项、评测 75 项（8 组），明确 online/offline/replay/adaptive 及规则、信号、模型、人四种评分手段；真正完成时间与失败、漏报单列。§8–9 开放方向：认知校准、主动性和同步、前后台一致性以及计算资源动态分配。

[项目与仓库核查](../sites/interaction-models-survey.md) · [知识节点](../../wiki/entities/paper-interaction-models-survey.md)
