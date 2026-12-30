# RunPod
- **核对范围：** 已核查并读取官方/仓库文档全文（https://www.runpod.io/，11439 字符）。
- **通读：** 已完成


> 来源归档

- **标题：** RunPod — GPU Cloud for AI
- **类型：** site（国外 GPU 云算力平台）
- **来源：** RunPod Inc.
- **链接：** https://www.runpod.io/ 、https://docs.runpod.io/
- **入库日期：** 2026-07-02
- **一句话说明：** 面向 AI/ML 的 GPU 云：Pods（交互式 GPU 容器）、Serverless GPU 与 Secure/Community 双 tier；按秒计费、200+ 模板、无出站流量费。

## 为什么值得保留

- **机器人/ML 社区高频选择**：卡型覆盖 RTX 4090 至 H100/B200，适合 headless RL 与推理服务。
- **双云 tier**：Secure Cloud（SLA）vs Community Cloud（低价、可中断）对应「生产 vs 实验」。
- **Serverless**：突发推理/批处理无需常驻 Pod。

## 平台要点（文档与公开资料 2026-07 归纳）

| 维度 | 要点 |
|------|------|
| **产品** | GPU Pods、Serverless Endpoints、Instant Clusters（单机多卡） |
| **计费** | 按秒；Community 更便宜 |
| **模板** | 200+ 预构建 Docker 模板（PyTorch、SD、LLM 等） |
| **存储** | Network Volume 持久卷 |
| **网络** | 宣称无 egress 费（以官网为准） |
| **API** | REST + GraphQL |

## 对 wiki 的映射

- 实体页：[runpod.md](../../wiki/entities/runpod.md)
- 统一选型：[international-gpu-cloud-platforms.md](../../wiki/comparisons/international-gpu-cloud-platforms.md)

## 2026-12-30 官方资料复核

- [Pods 文档](https://docs.runpod.io/pods/overview)区分 Secure Cloud 数据中心与 Community Cloud 主机。按秒计量和免费数据传输以官方账单文档为依据，模板可用性按实际 GPU 与容器镜像核对。
- [存储](https://docs.runpod.io/pods/storage/types)区分容器盘、随 Pod 租约存在的 Volume disk、独立 Network volume 和 Global volume。停机、删除 Pod 与重启有不同的数据保留和 GPU 可用性边界。
- [账单](https://docs.runpod.io/accounts-billing/billing)列出计算及存储按秒计与活动资源收费。[Instant Clusters](https://docs.runpod.io/instant-clusters)列多节点产品，规模和网络随集群规格选择。
