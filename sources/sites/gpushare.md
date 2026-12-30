# 恒源云（GPUShare）

- **核对范围：** 已核查并读取官方/一手页面全文（https://gpushare.com/docs/，HTTP 200 可读文本 627 字符）。
- **通读：** 已完成

> 来源归档

- **标题：** 恒源云用户文档
- **类型：** site（国内 GPU 云算力平台）
- **来源：** 恒源云
- **链接：** https://gpushare.com/docs/
- **入库日期：** 2026-07-02
- **一句话说明：** 专注 AI 行业的共享算力平台，提供 GPU 云主机与个人数据 OSS；支持包年/包月/包周/按量，实例数据目录 `/hy-tmp`，关机 10 天自动释放。

## 为什么值得保留

- **个人数据 OSS**：自研 `oss` CLI 可在开实例前上传压缩包至个人空间，节省运行中传数费用；实例内 `oss cp` 拉取。
- **竞价/空闲算力生态**：行业横评常将恒源云与 AutoDL 并列为高性价比选项。
- **灵活计费周期**：包周适合中期实验；按量适合短期调试。

## 平台要点（文档 2026-07 摘录）

### 实例与存储

| 路径 | 说明 |
|------|------|
| `/` | 系统盘约 **20GB** |
| `/hy-tmp` | 数据目录；同物理机多实例共享，容量用 `df -hT` 查询 |

### 工作流

1. 注册 → 用 **oss 工具**上传压缩包到个人数据（可不开实例）
2. 云市场选主机 → 创建实例（官方镜像：TF/PyTorch/MXNet/Paddle 等）
3. JupyterLab / SSH → `cd /hy-tmp` → `oss login` → `oss cp` 下载数据
4. 训练结束可 `shutdown` 关机；**停止 10 天**自动释放

### 资源配比

CPU/内存按租用 GPU 数占机器总卡数比例分配（例：8 卡机租 1 卡 → 1/8 CPU 与内存）。

## 对 wiki 的映射

- 实体页：[gpushare.md](../../wiki/entities/gpushare.md)
- 统一选型：[china-gpu-cloud-platforms.md](../../wiki/comparisons/china-gpu-cloud-platforms.md)

## 2026-12-30 官方资料复核

- [中文产品价格](https://www.gpushare.com/docs/product/price/)区分按量与预付费。按量按秒计、每小时结算，预付费有天、周、月、年。
- [中文数据存储文档](https://www.gpushare.com/docs/data/storage/)区分 `/hy-tmp` 与个人数据。按量关机或包周包月到期超过 24 小时会清理本地 `/hy-tmp`，超过 10 天删除实例。`/hy-tmp` 不随实例迁移，个人数据经 OSS 命令工具转存。
- [官网新手指南](https://www.gpushare.com/introduction)另列 `/hy-nas` 跨实例存储，具体机型要检查目录是否可用。费用和保留政策以所用账户、存储类型和地区的官方说明为准。
