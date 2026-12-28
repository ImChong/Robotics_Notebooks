# Skydive Duo：冻结基座的可微潜空间桥接

- **类型：** 论文
- **arXiv：** <https://arxiv.org/abs/2612.27098v2>
- **作者：** Qize Yu、Ziteng Cui、Yue Chen、Hongming Chen 等
- **机构：** 小鹏（XPeng）、北京大学（PKU）、香港大学（HKU）、中国科学院（CAS）、新加坡国立大学（NUS）、香港科技大学（广州）（HKUST(GZ)）、浙江大学（ZJU）
- **项目页：** <https://skywalker-yqz.github.io/SkydiveDuo/>
- **官方仓库核对：** [ee133ae1](https://github.com/Skywalker-yqz/SkydiveDuo/tree/ee133ae16fff157a0892ad4cf00c188271f1fb42)
- **核验日期：** 2026-12-28
- **核对范围：** arXiv v2 26页全文 §1–5、声明、附录 A–C、表1–15；官方项目网页、固定提交 README、BRIDGES.md、extensions/README.md、pyproject.toml、LICENSE 与 duplex.py/gate.py/world_policy.py 相关源码。HF 模型 API 固定 revision b86ef4412d8c0a73a74da309f0271af2b15adfc4，ModelScope 网页 200。44 个 Python 源 AST、原 speaking 函数五项断言、指标算术核对；无 torch/safetensors，不运行完整模型或机器人。
- **通读：** 已完成
- **知识节点：** [Skydive Duo：冻结基座的可微潜空间桥接](../../wiki/entities/paper-skydive-duo.md)

## 方法与实验核对

Stage I：冻结27B或313B MoE（16B active）语言 trunk；因果 AuT 提取声学特征，低秩 CrossLink 将预归一化源状态投影到目标 Q/K/V、recurrent gates 与 FFN，冻结线性层仍传递输入梯度，纯文本关路由残差为0。27B 64层宽5120，speech tower 1536，r64；DuoCodec 5120词表含1024语义/4096声学。Stage II：S1听觉、L1听与思考、L2规划门控、S2发声分别保留因果状态，L1/L2 共用冻结语言权重，S1/S2 共用 speech tower，跨历史 r128。120ms tick内5个24ms音码槽（2语义+3声学）；门控按 tick 首槽判定，0.55开、0.35保持，静音仍推进缓存。代码支持显式 listen/think/tool/barge_in 等模式，不等同完整端到端音频宿主。Stage III：冻结 Wan2.1 1.3B 与 π0.5，4步 detached world rollout 得9 latent frames（33视频帧）、64+144+128=336×512 token；18层约128.8M Buffer S/P 逐层读写动作专家，horizon10、state8、动作7维，10步 Euler、CFG 1.5，对 latent world 注入。

作者报告27B-Fast 12.5Hz 在2-bit 4.30×RT（8-bit 3.01×RT），ASR Mandarin CER 5.97%、英语 WER5.72%，相比 41.7Hz 5.15/3.85%；速度非全会话响应。纯文本在关闭路由的 neutral probe max logit deviation 0。Duo trainable 6.58B→3.63B（−44.8%按四舍五入，文中44.7%），每GPU70.2→53.4GB，平均首响160ms/p50 135ms（用户结束至首PCM RMS>0.003），不是整轮完成或机器人周期。FDB-v3 27B-Fast Online ASR 55%、Audio Hist49%、Direct35%；零文本 bridge on/cut 因果例；带 reference plan 4.04 PPL vs 特定无多轮微调130B对照5.58，Free E2E 5.78，不互换。LIBERO 同一训练 buffer world-muted 0.1068→0.0908 normalized ODE MSE（−14.98%），PSNR 25.68dB；不是闭环成功率，未作真机。已复核计算与5个源码门控断言（开闭阈值、barge_in），44 Python AST 通过。

## 资源状态及边界

开源 CC0 原创代码和 speech bridge 权重（HF 非 gated），三分支约14.26+6.23+5.80GB，仍需独立的 Qwen3.8-27B、部分任务识别器（导出可能受限）、Step-Audio-EditX、DuoCodec vocoder；各上游许可分开。公开 world_policy/vision 仅选定接口和层；冻结视频生成器、动作专家、任务预处理及训练扩展权重不随发行版提供。160ms 作者结果、标准音码槽和机器人控制频率不同；零漂移只限定纯文本关路由与指定精度/基座。无闭环动作验证，不能宣称已完成机器人递归自改进。
