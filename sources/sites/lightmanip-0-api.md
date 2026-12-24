# LightManip-0：官方 API、调用示例与机器人接入核查

- **开发文档：** [中文模型概述](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/) · [英文入口](https://platform-docs.lightorigins.cn/en/models/manipulation/)
- **技术报告：** https://www.lightorigins.com/blog/lightmanip-0
- **控制台：** https://platform.lightorigins.cn/
- **复核日期：** 2026-12-24
- **核对范围：** 官方开发者文档的模型概述、[协议](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/schema/)、[控制循环](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/control-loop/)、[完整 Python 调用示例](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/example/)、[MuJoCo 仿真](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/simulation/)、[机器人接入](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/robot/) 六页正文及示例代码；[API Key](https://platform-docs.lightorigins.cn/zh-cn/quickstart/api-key/)、[API 参考](https://platform-docs.lightorigins.cn/zh-cn/api-reference/)、[开发指南](https://platform-docs.lightorigins.cn/zh-cn/developer-guide/) 与 [v1 发布历史](https://platform-docs.lightorigins.cn/zh-cn/releases/) 的相关条款及通用说明；公开控制台初始网页、overview/help/locales 的 LightManip 示例及实际文档链接，核查官方依赖仓的固定提交。未创建账户、密钥或发起推理，不访问用户私有凭据。
- **通读：** 已完成

## API 已公开文档，但需要账户

控制台 HTML 正常返回，网页公开配置将 developer docs 指向上述站点。overview bundle 中存在 LightManip-0 的 cURL/Python/Node 三种一次调用示例，实例从 GET manipulation/config → POST inference → DELETE session，明确使用 Bearer API Key。普通用户注册后账户必须已开通、实名已通过、有额度并创建 API Key（文档称新账户赠 10,000 次调用额度；一次计费用量记录扣一次，非模型 token ）。GET https://api.lightorigins.cn/v1/manipulation/config 无凭据返回 401 unauthorized；证明鉴权入口可达，不能证明授权后推理可成功。未发送计费请求。发布历史页面最新条目仍是 12 月16日鉴权变更，不能据此声称 LightManip 的 12月24日正式开放记录已写入 changelog。

## 实际公开接口版本

POST /v1/inference，model=LightManip-0；请求体含 instruction、step、image_lead、pose_frame="tcp"、state、images，推荐初始 step 附 layout_id。首次 header X-Session-ID=NEW_SESSION，保存响应 header session ID。会话只能有一台机器人、有且仅有一个未返回请求，空闲60秒过期。

| 字段 | 例示配置 |
|---|---|
| 机器人 | 单臂或双臂，每臂一个两指夹爪和腕相机 |
| 单臂 layout | arm_order=["single"]；views=["left"] 或 ["left","top"]（单臂腕相机也叫 left） |
| 双臂 layout | arm_order=["left","right"]；views=["left","right"] 或 ["top","left","right"] |
| 图片 | 每路同一时刻 RGB JPEG/PNG，640×480，Base64 每张≤2000000字符，JSON整体≤8MiB；缺相机选择 layout，不填黑图或重复画面 |
| state | 单臂10数、双臂20数；每臂各自基座坐标实测 TCP 位置m + 旋转矩阵前两列 + 夹爪闭合度实测 |
| relative_actions | 16行，每臂10数：块起点 TCP 坐标下相对位置m、相对旋转矩阵前两列、绝对目标闭合度 |
| fps / chunk_size | 30 / 16；块0.533s，行1/30s |
| block_hz / image_lead | 15 / 4；4/15 s=8行、266.7 ms；采样计时单位不是推理频率 |
| response | request_id、step、relative_actions、moving（每臂 bool）、fps、pose_frame、image_lead、stop |

每臂索引0–2为xyz，3–8为 r11,r21,r31,r12,r22,r32，9 闭合度0全开/1闭合；右臂索引加10。第三列由前两列叉乘。动作中夹爪目标是绝对值，位置与姿态是相对该整段起点，不是上一行增量。TCP 是闭合时指尖前端，x 朝指尖、y 沿开合，z=x×y。法兰与 TCP 必须独立标定。Gallery 展示的是 normalized openness 曲线且为首帧相对位移，这与 API 的 closedness 和块起点坐标不相同。

## 客户端源路径与控制边界

- 官方文档里的 manipulation_client.py 示例源码 SHA256 f90a8a98c3b40da63972108e32bafb5f4b2de07802188fdbcdaa1b08778968d3，完整阅读。Session.__init__ 读取 LIGHT_API_BASE/LIGHT_API_KEY，GET config layouts 后按相机集合选 layout；Session.step 按配置序列化图片/状态和 step，调用 POST，成功加1；Session.call 保留 X-Request-Id，首次保存 session；Session.close DELETE（成功204）。
- Recorded.capture/measure 读离线图片/状态；move_to/hold 空实现，finished False；实际执行必须由机器人适配器提供。place(row,start) 把每臂旋转前两列建立的旋转基作用到相对位移/姿态，闭合度保留，不跨行动作累加。直接提取源码 AST 编译通过，仅执行纯 place() 的合成 CPU 样例（90°旋转的 TCP +X 变基座 +Y，10/20维两例，保留绝对闭合度）；没有执行网络代码、图像采集或真实机器人。
- run 用单后台 worker 让采集到同一时刻的 state/image 发往服务，首响前保持；此刻实测 TCP 为 moving=true 的块起点，false 沿用上一目标避免控制器固定偏差累积。客户端按30Hz执行前8行，立即采集发下一步，边等待边执行后8行，响应晚于约267ms时停最后目标等待。吞吐正常情况下每块约0.53s、一块一次调用，不能把 30Hz 当模型推理请求率、闭环 PD 频率或真机延迟实测。
- 换新指令前完成当前块、停住采样，step 继续增加但 image_lead=0；每句必须一个动作，客户端负责长序列调度。stop=true 意味服务判定动作结束但未必成功，客户端还要独立判定任务是否达成、设步数上限、避免继续发送旧指令。保护停或丢响应结束会话后重新建立；429未执行可原step在重采后有限退避，502/504或未知是否执行不能直接重发同一状态步。
- 官方 Robot 指南：实际控制器须独立工作区/限位/限速、防碰撞、急停及 IK/平滑；未支持灵巧手和边走边操作。人形另需已有 WBC 把双手 TCP 目标变为全身关节目标，支持弯腰/下蹲等但并非 API 输出身体关节；使用外部里程计定义每请求不变的全局坐标参考，闭合度直接控制夹爪。报告中四足/人形真机展示不能外推为公开端点原生全身行走能力。
- 官方仿真指南宣称 Light-O1 仓内 examples/yam、uv extra yam 与 client/tasks/station.py 可用于 YAM 双臂三任务（tray/stack/pair），输出 result.json/run.mp4 和时延证据，模型仍需 API Key；但实际核查 [Light-O1 main commit 948b90d0235a050d9fb224cd9ccbe0c53ee418c2](https://github.com/lightorigins/Light-O1/tree/948b90d0235a050d9fb224cd9ccbe0c53ee418c2) 完整递归目录树 167 条、truncated=false，只有 examples/sonic，没有 examples/yam；三个 raw 文档链接当前404。不能宣传 YAM 示例已公开可跑，需复查后补源码。指南称模型只让指尖发生接触，有别于真机；仿真无关节摩擦、背隙、指令延迟、关节限速，不是完整真机物理模型。

- [技术报告归档](lightmanip-0.md)
- [详情节点](../../wiki/entities/lightmanip-0.md)
