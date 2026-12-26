# EgoProbe: Benchmarking Long-Range and Exact Memory in Streaming Egocentric Videos

- **类型：** paper
- **原文：** https://arxiv.org/abs/2610.17128v2
- **全文：** https://arxiv.org/html/2610.17128v2
- **项目：** https://egoprobe.github.io/
- **代码：** https://github.com/hkkkpang/EgoProbe
- **数据：** https://huggingface.co/datasets/hkkkpang/EgoProbe
- **作者：** Haokai Pang、Yuqian Fu、Yifei Wang、Yujiao Shen、Tianwen Qian、Mohamed Elhoseiny、Hongbo Fu
- **机构：** HKUST、KAUST、ECNU、NTU
- **核对范围：** v2 HTML §§1–5、附录 A–G、Fig1–13 图注及示例、Table1–16、公式与实验设置全部正文；项目交互文字及官方评测源码核心路径；未逐帧观看原始视频。
- **通读：** 已完成
- **入库日期：** 2026-12-26
- **映射：** [EgoProbe](../../wiki/entities/paper-egoprobe.md)

## 阅读归档

§3 定义 Δt=query−target evidence end（多段取最后结束时刻）。词汇检索实体动作同义词，LLM核验是否独立相关事件及证据支持的不同答案；QaEgo4D搜索目标之后整段视频，EgoLife至原提问时间。延迟范围<3min、3–30min、30min–12h、≥12h；消歧再由不同角色验证，最多两次回写，失败丢弃。单轮四选一；双轮R1共享事件模式，来自任何相关事件的Yes都成立，不证明已定位target；同时间同证据下R2询问原指定细节。构建角色 gemini-3.7-flash，最大16384 tokens。人工2555样本独立双审，第三人仲裁，κ=.831，2366独立QA/3595任务。附录A六例（鞋架、筛子、铅笔、自行车、测量尺、香蕉）说明时间与消歧，C详细指南、截断、全interval检查。

§4、D：17模型不同协议，离线prefix及严格流式分列。128帧专有/general、VideoChat-Flash最多512、SimpleStream 4帧近期窗口、VST2FPS 30秒块、StreamForest 1FPS及800长记忆token等，不能把准确率差直接归于模型记忆架构。双轮R2列为joint/all，未执行及无效输出为0；解析率大多近100%。事件错误随机基线按每题相关错误项数k/4，不是固定25%（固定组成实验才相同）。Appendix E 500负R1采用场景可行物体替换、全过程叙述匹配及人工核验；VST均衡87.7%、EventMemAgent86.6%、StreamingVLM49.7%。始终Yes为50%。

F：同题四种延迟、组别差分、文本盲测（Qwen3.5 Base25.51/Echo24.49无视频）、固定一相关错项300题、相关事件个数623/241/125/67/173、938删除相关事件及991前后对照、905 target-only。七 streaming 模型删除干扰 +5.86–12.37pp、干扰前后 −4.74–13.02pp、直接证据比历史+15.14–22.87pp。不同问题组及操作不做强因果断言。R1正例VST95.28%、两轮33.93%，注意补充负样本不在主公开包。G 视觉仅、缺音频/周月级连续数据。并非闭环机器人控制、几何跟踪等实验；未独立复现论文模型推理。
