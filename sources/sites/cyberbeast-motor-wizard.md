# CyberBeast Motor Wizard（电机精灵）官方手册入口

> 来源归档

- **标题：** CyberBeast PCB Driver User Manual Rev 1.5，Motor Wizard 小节
- **类型：** site / manual / host-tool
- **飞书手册入口：** https://cyberbeast.feishu.cn/docx/EUvKde8aFomfRhx26PLc6HLCnSc（未登录访问跳转到飞书账号页，未读取正文）
- **官方文档镜像：** https://www.siggear.com/uploads/PCB-Driver-User-Manual.pdf
- **安装包（手册原始链接）：** https://bl.cyberbeast.cn/actuator/motorwizard.exe
- **入库日期：** 2026-11-22
- **核对范围：** 核对 Rev 1.5 手册第 16 页「3.1.2 Starting with the OP → Motor Wizard」与 USB 驱动安装入口。未取得 EXE 文件、未验证 31 MB 大小或安装后功能，未通读手册中与本次主题无关章节。
- **通读：** 已完成
- **一句话说明：** 厂家在电机驱动手册中给出的 Windows Motor Wizard 上位机程序下载入口和 USB 驱动安装说明。

## 已核实事实

- 手册第 16 页明确写出 `motorwizard.exe` URL，要求 Windows 默认安装。
- 在同页，厂家还提示通过 Zadig 为 CyberBeast Motor Driver Device (Interface 2) 配置 USB 驱动；此路径对应手册所述 USB 调试环境，**不能推定所有无 USB 座的出货版本可直接使用**。
- 2026-11-29 仅向原始链接发出 HEAD 请求，服务返回 HTTP 200，声明长度为 33,557,352 字节（约 32.0 MiB），Last-Modified 为 2026-11-27 06:48:36 UTC。这只证明当时的下载响应元数据，不代表版本号、签名、文件完整性或程序功能；未下载或执行。

## 参考资料

- [CyberBeast PCB Driver User Manual Rev 1.5](https://www.siggear.com/uploads/PCB-Driver-User-Manual.pdf)
- [Motor Wizard 安装包（手册链接）](https://bl.cyberbeast.cn/actuator/motorwizard.exe)
