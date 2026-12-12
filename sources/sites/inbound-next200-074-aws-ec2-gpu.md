# AWS EC2 GPU｜固定一手资料核对

- **类型：** sites
- **一手原文：** <https://aws.amazon.com/ec2/instance-types/p5/>
- **核对范围：** AWS P5 技术规格、网络配置和托管集群接口，区别实例资源与可用容量。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

AWS 的 p5.4xlarge 为 1 张 H100、80 GB HBM3、100 Gbps EFA，不支持 GPUDirect RDMA；p5.48xlarge 为 8 张 H100、640 GB HBM3、3,200 Gbps EFA，并列出 900 GB/s NVSwitch。

## 工程应用与适用边界

选训练设备前分别验区域配额、GPU 显存、单机 NVSwitch 与跨机 EFA；不要从实例家族名猜资源。

网页列出的峰值不等于模型训练吞吐或实际库存；本次未租用实例，也未验证计费。
