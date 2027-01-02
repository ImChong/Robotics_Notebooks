# EM Leg Impedance Controller

- **类型：** repo
- **原始代码归档：** [Edmond V1 DOI 10.17617/3.KLAUSG](https://doi.org/10.17617/3.KLAUSG) · [emleg-impedance-controller.zip 文件](https://edmond.mpg.de/file.xhtml?fileId=347629&version=1.0)
- **核验：** 公开下载成功，2026-12-10 发布，MIT；MD5 `dc3afb863ebe55c0f2ec5991f1ccb3fb`、SHA256 `5e37fe51d76e47deabe99d226a7b3b957135a2edf07a23e5205125cd1e17ff1d`。README 引用 GitHub 地址的匿名访问未成功，使用明确的公开 Edmond 归档。
- **核对范围：** README、CITATION、LICENSE、STM32CubeMX .ioc、Core/Src/main.c、APP/app_adc_task.c、APP/app_as5311_task.c、APP/app_ctrl_task.c、Utils/zc_simple.c/h 的主要调用链和触发/超时处理；未编译全部 STM32 工程。
- **通读：** 已完成
- **论文：** [DOI 10.1002/advs.79292](https://doi.org/10.1002/advs.79292)
- **入口：** STM32G474RE / FreeRTOS，CubeIDE 由 .ioc 再生成 HAL 与 IDE 文件；`main()` 初始化外设和任务，TIM8→ADC DMA→`APP_ADC_Task_Handler`→SIG_NEW_FORCE_DATA→`APP_CTRL_Handler`；TIM7→`APP_AS5311_Task` 轮询编码器，源码每五个 tick 执行计算（名义 2 kHz，非 10 kHz 新速度估计）；`ZC_Simple_Update` 判定过零或超时，控制器调用 DAC 和电阻阵列 API。
- **本次测试：** GCC 编译原始 zc_simple.c（-Wall -Wextra -Werror），合成正→负速度过零插值、deadtime、timeout、32 位时间戳回绕和事件只触发一次的断言均通过。纯 CPU 逻辑测试，不是板级时序验证或高压硬件测试。
- **限制：** Edmond V1 只有固件 ZIP，未见公开 CAD/力-位移原始文件；README 称机械资料另行发布，不能将其宣称已开放。论文配套补充 PDF 未取得；未复现实际切换延迟。
- **对应节点：** [电调阻抗仿生腿](../../wiki/entities/paper-bioinspired-leg-electrical-impedance.md)
