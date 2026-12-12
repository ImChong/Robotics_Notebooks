# fourier_dexhand_sdk

> 来源归档（国内具身开源全景）

- **标题：** fourier_dexhand_sdk
- **类型：** repo
- **机构：** 傅利叶智能
- **链接：** https://github.com/FFTAI/fourier_dexhand_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傅利叶智能 开源项目 fourier_dexhand_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-fourier-dexhand-sdk.md`](../../wiki/entities/cn-os-fourier-dexhand-sdk.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-fourier-dexhand-sdk.md](../../wiki/entities/cn-os-fourier-dexhand-sdk.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`e8e831c`](https://github.com/FFTAI/fourier_dexhand_sdk/tree/e8e831c)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`README.md`](https://github.com/FFTAI/fourier_dexhand_sdk/blob/e8e831c/README.md)
- [`example/cpp/fourier_dexhand_sdk_demo.cpp`](https://github.com/FFTAI/fourier_dexhand_sdk/blob/e8e831c/example/cpp/fourier_dexhand_sdk_demo.cpp)
- [`example/cpp/include/dexhand.h`](https://github.com/FFTAI/fourier_dexhand_sdk/blob/e8e831c/example/cpp/include/dexhand.h)
- [`example/python/fourier_dexhand_sdk_demo.py`](https://github.com/FFTAI/fourier_dexhand_sdk/blob/e8e831c/example/python/fourier_dexhand_sdk_demo.py)

- 结论：公开 C++/Python 示例通过厂商客户端接口向灵巧手发送动作；C++ 头文件提供可调用方法，未公开的内部传输与时序不能从声明反推。
- 验证边界：仅核对公开示例和头文件，未验证私有通信格式或硬件执行精度。 本次未启动仿真或连接硬件。
