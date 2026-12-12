# Google Colab｜固定一手资料核对

- **类型：** sites
- **一手原文：** <https://research.google.com/colaboratory/faq.html>
- **核对范围：** Google Colab 官方 FAQ 基础服务、使用方式、配额、临时 runtime、GPU/TPU 和付费边界。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

Notebook 可与执行虚拟机分开分享。共享 Notebook 包含保存的代码、文本和输出，但不带上自定义系统文件或已安装依赖；runtime 空闲删除且有生命周期上限。

## 工程应用与适用边界

把依赖声明、种子和 checkpoint 存在可持久访问的位置，开跑先读取实际设备及资源，不能把硬件型号假设写死。

免费或付费档的实际 GPU 型号和限额随资源分配变化，不能保证固定型号或不被终止；本次未启动付费会话。
