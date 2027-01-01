# 前端体验优化清单 v1 (Frontend Optimization Checklist)

状态：**进行中** (已完成结构重构)
目标：**极简化首页 (Minimalist Homepage)** —— 消除视觉噪音，突出目标入口、学习路线、搜索与知识图谱。

---

## 一、 视觉降噪 (Visual De-cluttering)

- [x] 首页「互链枢纽」新增「机构」「个人」前十名。首页与完整榜单默认按节点数排名，也可切换到连接数。完整榜单可搜索、分段展开，点击名称查看按互链数降序排列的所属节点。合作节点在每家机构、每位具名作者下各计一次，个人榜只统计论文和项目已有的署名。

- [x] 研究发现页新增「评测榜单」（2026-12-30）。23 个入口按综合操作、真机、仿真挑战、灵巧操作、VLA、机器人智能体、人形运动控制、世界模型与导航分组，切换中英文时保留方向。与首页共用顶栏样式、翻译及移动菜单逻辑，核对 320–1440px 下的布局、键盘筛选和手机详情。

- [x] 同步路线筛选（2026-12-28）。主路线图谱筛选覆盖正文链接的 162 个 wiki 节点。状态估计、运动规划、实时系统三条共用路线的阶段读物可从对应筛选进入。

- [x] 移除全站「旧版」按钮与切换逻辑（2026-12-27）。已有旧版偏好的浏览器直接使用当前界面。验证桌面和手机上的明暗切换、首页语言与导航、图谱入口。

- [x] 首页「最新知识节点」显示最近 5 个新增节点。有摘要的节点展示摘要首句。

- [x] 详情页在小图谱下方、「正文」首行集中显示已核实的一手链接。核对论文、仿真器、数据集、硬件和方法五类页面，检查中英文标签、手机换行、跳转及文末来源。无可用入口时不留空行。

- [x] 新版首页 Hero 的六个统计数字在深色主题下统一使用纯白色，浅色主题下使用深色正文色，保证数字在浅底上的可读性。

- [x] 同步路线筛选（2026-12-21）。主路线筛选纳入正文的知识页，纵深筛选补齐本轮核读的先修和案例入口，包括 MDP / POMDP、抓取形封闭、FOCUS 与 Ora。

- [x] 桌面端路线列表联动（2026-12-19）。宽度超过 860 像素时，点击纵深路线、公司或实验室任一展开或收起按钮，两栏同步切换，保留各自的中英文按钮文案。机构标签切换沿用展开状态，筛选独立，清空后恢复当前状态。860 像素及以下可单独操作，回到宽屏时保留已展开的内容。核查快速连点、键盘、减弱动效和两栏底部对齐。

- [x] 首页中英文切换（2026-12-19）。35 条纵深路线的名称和说明随首页语言切换，悬停与键盘聚焦只显示一个浮窗。检查新旧样式、桌面与手机、刷新后恢复语言和中英文交叉检索。公司、实验室、热门主题、社区筛选、搜索状态、健康度提示和图谱预览控件使用当前语言。保留专名、用户输入及独立知识节点的原始标题、摘要和正文。

- [x] 首页知识图谱预览与详情页关联知识图谱统一缩放标注（2026-12-18）。2D 和 3D 共用屏幕坐标排版，按实际字宽避让文字、节点和画布边缘。放大后优先显示完整名称，缩小时保留放得下的名称，优先当前节点。桌面支持滚轮，手机支持双指缩放，2D 初始状态可从空白处单指滚页。回归时检查密集区、长名称和边缘节点，并验证触屏旋转同一帧只绘制一次，松手后恢复完整地形与标注。完整图谱页保持原有标注策略。

- [x] 首页与[刘冲个人主页](https://imchong.github.io/index.html)统一系列风格（2026-12-18，接续 [#4922](https://github.com/ImChong/Robotics_Notebooks/pull/4922)）。沿用本站字体和深浅主题，不新增配色。桌面端按个人主页的 64px 顶栏、7∶5 分栏、编号小标题与细线数据格排版。右栏展示可交互的知识图谱，图上切换 2D 和 3D，图下显示当前节点数、连线数与完整图谱入口。手机按介绍、操作、统计、图谱排序。页脚串联个人主页、论文笔记、Sim2Sim 与动作重定向。后续调整时，在 1440px 和 390px 对照两站首屏，并核查窄屏站名、中英文切换、图谱跳转与页脚链接。

- [x] 首页技术目录与移动端检索（2026-12-18，[#4874](https://github.com/ImChong/Robotics_Notebooks/issues/4874)）。按 taste-skill 审核桌面和手机布局，沿用原有深浅主题、蓝色强调和图谱社区配色。顶栏提供 7 个页内锚点，首屏保留两个主要操作、实时统计与图谱。35 条纵深路线按 5 组筛选，机构按国内和海外分列，公司与实验室各自保留搜索词，年份含团队起步时间和估计值。最新 3 项复用图谱导出的首句摘要，互链榜保留全站、论文和社区切换。核查 320、390、768、1024、1440 像素布局，并在手机和桌面实测 VLA 路线及 PPO 详情跳转。

- [x] 公司与实验室技术路线新增「时间 × 路线 Git 地铁演进图」（2026-12-11）：在 `docs/company-roadmaps.json`（41 家公司 397 节点）与 `docs/lab-roadmaps.json`（7 家实验室 54 节点）全量补齐技术分支 `routes` 与节点级 `node_key` / `route` / `parents` DAG 演进边，并升级 `docs/company-roadmap.js`、`docs/main.js`、`docs/style.css` 在 `company.html` / `lab.html` 面板顶部嵌入可横向拖拽、支持月/季度自动分桶、悬停演进链追踪与站内悬停预览、点击泳道联动筛选、点击节点平滑滚动定位高亮及 `<dialog closedby="any">` 全屏缩放总览的技术路线图；同步补充 `tests/company-subway-roadmap.test.cjs` 及 Python 校验。

- [x] 3D 地形入场取消膨胀动效，改为由正俯视直接转至倾斜视角（2026-12-08）：调整 `docs/graph-perspective.js` 的 `setEnabled(true)` 入场过渡参数（关闭 `forceMotion` 径向收缩/膨胀过冲与球体 `popScale`、固定 `fromHeightScale: 1` 与 `fromDist: targetCam.distance`、对齐 `targetX/Y/Z` 与 `offsetPx` 并缩短为纯俯仰/偏航旋转），并将 `entryAnim.startTime` 锚定在首次 `requestAnimationFrame` 落钟以避免首次建网与 GPU 首帧编译吞掉俯视起始帧；全站 3 处 3D 地形入口（`graph.html`、`index.html`、`detail.html`）均生效，保留 `replayForceBloom()` 兼容接口与 `prefers-reduced-motion` 直达落稳，并补充 `tests/graph-perspective.test.cjs` 逐帧回归测试。

- [x] 首页 Hero 英文大标题精简（2026-12-02）：统一为 Title Case「Humanoid Robotics / From Motion Control to Physical AI」，保留原有中文、换行和强调样式；同步补充 `tests/ui-tech-redesign.test.cjs` 中英标题断言。README 不变。

- [x] 统一搜索摘要提取与展示：优先使用清洗后的独立摘要，跳过结构标题与代码块，路线首屏导读提取真实学习对象与路径；搜索卡片统一最多三行，按真实溢出显示展开按钮，保留详情页 Markdown。新增摘要提取回归测试。

- [x] AI 聊天窗口与 Worker 段落打分增加模糊搜索支持（2026-11-28）：在 `docs/kb-chat.js`、`docs/style.css` 与 `workers/kb-chat/src/index.mjs` 中同步实现零外部依赖、零索引体积膨胀的前后端一致模糊检索能力——扩展中英机器人术语同义词词表至约 45 组，支持 ASCII 分隔符/紧凑形态归一化（`sim 2 real` / `sim to real` / `isaac lab` / `open vla` / `ros 2` / `pi 0` / `π 0`）、有界 Damerau-Levenshtein 编辑距离（英文拼写容错，含相邻字母换位与长度/首字母/4 字母纯换位防误触守卫）以及中文 1 字错别字与跳字有序子序列匹配（含问句/虚词切分、DP 精确词覆盖防误判与 `df` 过滤）；问答卡片头部新增无 `innerHTML` 的 `.kb-chat-fuzzy-note` 模糊匹配提示条（`.kb-chat-fuzzy-chip`，适配瑞士工程风与暗/亮主题，并写入 `localStorage` 历史持久化），对精确提问与无关查询保持零误触发；同时保持云端 Worker `POST /chat` schema、10ms CPU 预算与防刷安全边界不变，并兼容未重新部署的旧版 Worker 自动回退本地模糊检索。

- [x] 顶栏/抽屉「榜单 → 枢纽」命名统一（2026-11-27）：将首页与 `discovery.html` 顶栏 `.main-nav` 及移动端抽屉 `#mobileNavSheet` 中的 2 字导航项由「榜单（Rankings）」统一为「枢纽（Hubs）」，与首页 Hero 及区块 04「核心枢纽（Core Hubs）」保持「修饰词 + 2 字核心词」一致结构（保留正文中「查看完整榜单」「论文跟踪榜单」不动），并同步 `docs/home-i18n.js`、`docs/discovery.js` 与 `tests/discovery-page.test.cjs`。

- [x] 新增 Robotics Discovery 推荐网站导航页「研究发现」（2026-11-27，[#4279](https://github.com/ImChong/Robotics_Notebooks/issues/4279)）：在首页顶栏与移动抽屉补充 2 字入口「发现」（`discovery.html`），并同步将顶栏与抽屉内「完整图谱 / 增长趋势」统一为 2 字「图谱 / 趋势」，Hero 行动区保留 4 字「研究发现」；修复窄屏 `.header-start + .header-spacer` 导致顶栏导航与 `GitHub` 链接重叠问题，移动抽屉移除重复的「旧版样式」按钮并在窄屏保留顶栏 `#uiStyleToggle`；新增静态配置 `docs/discovery-sources.json`（按论文、开源项目、模型、数据集 4 类收录 12 个核验源站，已去掉 DailyArxiv 与每日精选），页面采用紧凑列表渲染并在桌面端支持鼠标悬停 / 键盘聚焦浮窗显示站点简介、适用场景与更新节奏（移动端保留行内「详情」展开），完整适配全站瑞士工程风（`data-ui="tech"`）、旧版回退、暗/亮主题、中英双语与移动端响应式，并补齐回归测试与双端截图核验。

- [x] 首页 Hero 行动区补充「增长趋势」入口（2026-11-26）：在 `#hero .hero-actions.tech-only .hero-social-row` 末尾新增「增长趋势」（`star-history.html`，复用已有 `docs/home-i18n.js` 中 `'增长趋势': 'Trends'` 映射），并同步更新 `tests/ui-tech-redesign.test.cjs` 校验 5 个 Hero 按钮顺序与中英切换。

- [x] 首页 Hero 按钮与 01–04 区块序号文案统一（2026-11-26）：将新版首页 `#hero .hero-actions.tech-only` 四个按钮与主体 01–04 区块 `.band-kicker` 文案统一对齐为「探索入口 / 知识检索 / 最新更新 / 核心枢纽」（`03 / 近期变更` 同步改为 `03 / 最新更新`），补充 `docs/home-i18n.js` 中英映射，并更新 `tests/ui-tech-redesign.test.cjs` 校验 Hero 按钮与 01–04 序号文案及中英切换。

- [x] 首页 Hero 行动区按钮重排（2026-11-26）：将新版 `data-ui="tech"` 首页 `#hero .hero-actions.tech-only` 的四个入口按钮按首页 01–04 区块主阅读序调整为「探索入口（蓝色主按钮 `.btn-primary.hero-cta` → `#home-start`）、搜索知识库（`#wiki-search`，保留聚焦与面板描边）、近期变更（`#home-latest-wiki-section`）、核心枢纽（`#home-hub-section`）」，同步补充 `docs/home-i18n.js` 英文翻译并在 `tests/ui-tech-redesign.test.cjs` 增加按钮顺序与中英切换回归测试。

- [x] 首页与图谱交互/圆角一致性修复（2026-11-24）：（1）去掉首页 `data-ui="tech"` 下「最新知识节点」底部与栏头 `.ledger-link` 重复的「查看全部更新 →」（`renderLatestWikiNode` 为 `.home-latest-more` 标 `.classic-only` 并在新风格中隐藏，仅旧版保留）；（2）首页「俯瞰节点与连接全貌」入口卡描边完成后，除旧版 `#mini-graph-expand` 外同步高亮新版的「打开完整图谱」按钮（`#mini-graph-open-btn` 与 `#mini-graph-telemetry-link`）两次并保持 2D/3D `href` 联动；（3）统一 `graph.html` 各浮窗内按钮/徽章/胶囊控件（参数面板 `.physics-action-btn` / `.perspective-tier-badge` / 关闭钮 / 滑块拇指、筛选面板 `.filter-recency-mode-btn` / `.filter-clear` / `.chip.active` / `.filter-count` / 滚动条与缩放角标、路线导读 `.depth-intro-step-btn` / `.depth-intro-hub-tag`、提示卡与侧栏 `.tt-type` / `.tt-community` / `.sb-related-list li a`、图例行及聊天面板 `.kb-chat-*` 胶囊按钮）为 `2px / 0px` 瑞士工程风直角；（4）首页 3D 预览启用 `softPeakHighlight: true`（方案 Y1：保留明快金黄峰顶，写入 FBO 前保色相软压顶并收敛暗色 Bloom 至 `0.88 / 0.06`，浅色模式与完整图谱页不受影响）。

- [x] 图谱页 2D 平面视图复用 3D 连接度高度场与社区凸包算法，绘制等高线与社区虚线边界。首页预览和节点详情页的 2D 局部图也显示随布局更新的连接度等高线。参数浮窗的「显示地平线」可单独开关等高线。点击、轻触或用键盘激活社区标签可筛选，再次激活取消。图例、筛选计数和 `?community=` 链接同步。

- [x] 图谱页「3D 立体」视图（`docs/graph-3d.js` / `docs/graph-page.js` / `docs/graph.html`）社区漂浮胶囊支持点击、轻触与键盘（`<button type="button">`、`Enter`/`Space`）激活筛选及再次激活取消，同步 `aria-pressed`、图例、筛选计数与 `?community=` 链接；悬停胶囊自动收起节点浮窗并透传滚轮缩放到 WebGL 画布，同步 `#graph-hint-3d` 筛选提示动态显隐。

- [x] 优化完整图谱的 2D 地形开关。等高线、社区虚线和标签复用已绘制的图层。节点位置或筛选集合变化时，Web Worker 按需重算几何并丢弃旧筛选结果。地形 SVG 与节点 SVG 按同一变换缩放，开关地形时只重绘该图层。桌面全图和移动端 Top 500 的等高线与社区边界 SVG 路径均与优化前一致。

- [x] 3D 连接度地形全量视觉与交互升级（2026-11-23）：保留既有暗/亮与瑞士工程双色板及零外部 3D 库依赖，全面升级 `docs/graph-perspective.js`、`docs/graph.html` 与 `docs/mini-graph.js` 的渲染精度、空间层级与交互手感：多极值 $L_4$ 合成高度场、200×200 精细网格与低地 FBM 微地形起伏；`fwidth` 抗锯齿等高线/参考网格、球体接地阴影/溢出光与贴地双重高亮环；超级枢纽高亮发光丝带 Top-K 限流防白屏；贴地平滑社区凸包疆界线与可点击 `◈` 社区胶囊（含按社区筛选联动）；邻接标签碰撞消隐与按缩放距离动态 LOD；35° 窄 FOV 阻尼轨道相机、光标缩放锚点、侧边栏视锥偏移（`setSidebarOffset`）与筛选平滑地形变形（`morph`）；悬浮游标测高准星、周期雷达扫描、节点状态脉冲环、单 Draw Call 氛围粒子与 7 秒无操作缓旋；离屏 FBO 竖向移轴柔焦、高光提取 Bloom 与防色带颗粒后处理（含慢 GPU 自动降级）；`graph.html` 顶栏三态直达切换器、左下角极简地形图例条、侧边栏节点度数进度条与 `?view/focus/community` URL 深链同步；对齐全站 `0a0b0d/f5f4f0` 瑞士双样式系统与 Lambert 球体着光规范。

- [x] 全站 Taste Skill 瑞士工程风视觉升级与「新版 / 旧版」双样式切换（2026-11-23）：借鉴 [`ImChong.github.io`](https://github.com/ImChong/ImChong.github.io) 新设计系统升级全站视觉语言：自托管 `Geist` + `Geist Mono` 可变字体（`docs/fonts/`，SIL OFL 1.1），暗色 Telemetry Blue（`#0a0b0d` / `#0f1115` / `#111317` / `#5ca4ff`）与瑞士亮色 Swiss Light Cobalt（`#f5f4f0` / `#eceae4` / `#ffffff` / `#1947c2`）纯平零磨砂高对比色板、`64px` 实色顶栏与主锚点导航 + 移动端全屏抽屉、`^⇧L` 快捷键提示与 View Transitions 圆形切换；首页扩宽为 `1280px` 12 栏栅格与 **Hero 7+5 1px 线框分栏**（左 7 栏首屏主视觉、CTA 与 `3×2` KPI 网格，右 5 栏直嵌实时 2D 力导图 / WebGL 3D 地形「知识图谱预览」+ 2×2 遥测底栏），入口矩阵与「最新知识节点 / 互链枢纽」重构为 1px 细线工程台账；`detail` / `roadmap` / `hubs` / `change-log` / `company` / `lab` / `star-history` / `graph` / `404` 全量对齐 `2px / 0px` 锐利圆角、无柔和投影及 `graph-3d.js` / `graph-perspective.js` / Mermaid / Plotly 画布配色；所有 10 个有顶栏页面均支持「旧版 / 新版」一键热切换（`#uiStyleToggle` / `localStorage['robotics-notebooks-ui']`，默认 `tech`，`classic` 完整回退原 Notion 视觉系统与布局），新增回归测试 `tests/ui-tech-redesign.test.cjs` 并完成桌面 `1440px` / 移动 `390px` 零误差高分截图核验。

- [x] 全站品牌主 Logo（方案 B）、F2 同源分页 Favicon 与 E3 全量 SVG 图标化（2026-11-22）：将全站顶栏主标由彩色卡通 `🗺️` / `🚀` 升级为原创「拓扑折页地图（Topo Stack Map）」内联矢量 SVG（`docs/assets/icons/brand-logo.svg` + `.site-brand-mark`，随暗/亮主题自动响应 `currentColor` 与 `--accent`）；11 个 HTML 页面统一改用 F2 同源家族 Favicon SVG（`docs/assets/icons/favicon-{home,graph,detail,roadmap,refs}.svg`，主标折页地图 + 语义色路线与角标色点）并补齐本地 `apple-touch-icon.png`（180×180）与 `manifest.json` 本地 PNG（192/512，移除 `icons8.com` 外链）；新增集中式单色线性图标库 `docs/ui-icons.js`（`window.RNIcons`，`1.55px` 描边），将顶栏主题/赞助按钮、图谱工具栏与参数/筛选面板、详情页与列表元信息徽标以及 `docs/depth-filters.js` 全部 31 条纵深路线图标全面替换为矢量 SVG（含开源仓库标记保留精致金色星星 SVG），刷新 `docs/assets/og-cover.png`，并新增回归测试 `tests/brand-and-ui-icons.test.cjs`。

- [x] 知识问答「参考来源」紧凑同页聚合清单 & AI 回复防截断（2026-11-20）：将 `docs/kb-chat.js` 与 `docs/style.css` 的「参考来源」卡片重构为按文档 ID 聚合的高密度紧凑清单（方案 D），同文档多处引用只展示一次标题与社区/路线/更新日期/健康度元信息，命中章节收为直达按钮，长摘录默认收起并支持一键「显示摘录 ▾ / 收起摘录 ▴」切换，大幅压缩对话区参考来源占地面积（760px 同页 3 条引用 `413px → 100px`、-76%）；同步将 Worker `MAX_OUTPUT_TOKENS` 由 `1024` 放宽至 `2048`（硬上限 `2400`、正文与 D1 记录上限 `4000 → 8000` 字符、Worker / 前端超时放宽至 `18s / 22s`），并增加前端流程图边标签 `-->|...|>` 自动容错修正，减少长回答与 Mermaid 图表截断回退。

- [x] 图谱页 `graph.html` 与首页「知识图谱预览」WebGL 3D 连接度地形视图及参数控制（2026-11-19，[#3958](https://github.com/ImChong/Robotics_Notebooks/issues/3958)）：在不修改图谱数据 schema、力布局与交互语义的前提下，于渲染层重构 `docs/graph-perspective.js` 为独立 WebGL 3D 连接度地形引擎（WebGL2 / WebGL1 自适应 + HiDPI 屏幕标签碰撞消隐），`docs/style.css` 统一提供舞台 `.graph-perspective-*` 与暗/亮 `--persp-*` 派生变量；地形高度与闭合等高线（地平线层）由节点连接数（`log1p(degree)`）经平滑极大值与高斯滤波生成、凹凸明显且圆润无棱角，全部节点采用平滑 3D 圆形球体渲染，切换进入 3D 时平滑执行从正俯视到斜视角的镜头俯冲、山体隆起与地平线镜面反光扫掠特效（减弱动效模式自动跳过），边界柔和雾化；`graph.html` 支持「2D 平面 / 3D 地形 / 3D 立体」三态互斥切换（默认保持 2D），紧凑参数浮窗提供开关、山峰高度、等高线层数、俯仰视角、方位偏转滑块及「恢复默认 / 正俯视」按钮，支持左键旋转 / 滚轮缩放 / 右键平移及全屏筛选联动；首页 `index.html`「知识图谱预览」（`mini-graph.js`）的 `3D` 视图同步切换为该 3D 连接度地形视图（保持与 2D 相同尺寸的圆角视野边框、移除 `1.3MB` 第三方 3D 包依赖并保留搜索联动、悬停/触控浮窗、首页竖向滚动防误触与 `graph.html?view=perspective` 联动跳转），按设备能力与 `prefers-reduced-motion` 自动分级（`full` / `lite` / `reduced` / `unsupported`）。

- [x] 详情页「所属路线」双语换行（2026-11-17）：中文名称与带括号的英文分别成组，宽度足够时同行，不足时在英文括号前换行；路线页共用徽标同步适配，并限制徽标宽度以避免窄屏溢出。

- [x] 全站遮罩样式统一（2026-11-17）：赞助弹窗、Mermaid 放大预览、路线图总览、详情页移动侧栏、首页章节导航，以及图谱页图例/筛选遮罩，全部复用 `docs/style.css` 的 `--modal-backdrop-bg` 和 `--modal-backdrop-blur`；亮暗主题分别采用中性灰半透明底色，统一 4px 磨砂模糊；保留原有显隐、点击外侧关闭与层级规则。

- [x] 公司 / 实验室路线统一时间排序（2026-11-16）：首页入口、路线页选择栏 / 默认页 / 前后导航、增长趋势的机构节点数及时间线共用排序规则；优先成立年份，缺失时取最早有效知识节点日期，两者均缺失时置后，同时间保留原顺序（合并视图公司在前）。首页静态时间元数据与路线 JSON 做一致性校验，覆盖乱序、缺失时间和跨机构交错回归。

- [x] 首页公司路线英伟达双语展示修复（2026-11-16）：统一为「英伟达」中文主行与「（NVIDIA）」英文副行，复用 `.route-en` 现有样式；回归校验继续比对 `schema/institutions.json` 的标准名称。

- [x] 增长趋势页机构节点数增加堆叠标签（2026-11-16）：公司、实验室及公司＋实验室三张图均可切换「社区 / 类型 / 开源 / 健康度」；四模式保持机构内去重、跨机构分别计数、原有排序及路线跳转，合并视图保留 ● / ◆ 类别标记，支持 `?view=company-nodes|lab-nodes|org-nodes&stack=...` 深链。

- [x] 增长趋势页四类节点分布增加堆叠标签（2026-11-16）：社区、类型、开源、健康度节点数均可切换「社区 / 类型 / 开源 / 健康度」；每张图保持自身分类行及每行总数，按所选维度交叉堆叠，沿用图谱配色、社区榜单跳转与 `?view=...&stack=...` 深链。

- [x] 增长趋势页合并「纵深节点数 / 纵深路线健康度」（2026-11-16）：统一按各路线知识地图的 `related_items` 现存节点去重统计；单张「路线收录节点数」横向图可切换社区、类型、开源、健康度，四模式逐路线合计一致，沿用 31 条路线的历史顺序、健康度均分与路线跳转；兼容旧 `?view=route-health` 深链（默认健康度）及 `?view=depth-nodes&stack=...`。

- [x] 纵深路线知识地图「全局总览」横向滚动条去掉底框（2026-11-13）：参考路线目录的细滑块与透明轨道样式，保留左右滚动与拖动查看全图。

- [x] 节点时间趋势增加堆叠依据切换（2026-11-11）：累计图与每日图支持社区、类型、开源和健康度，共用当前图谱元数据与既有分类配色。各模式保留独立图例选择，切换时保留缩放范围；深链用 `stack=type|opensource|health`。四种统计按日期汇总后总量一致。完整时间范围贴齐累计图的首末日期或每日图的首末柱边缘。

- [x] 增长趋势页按社区展示节点时间趋势（2026-11-11，[#3628](https://github.com/ImChong/Robotics_Notebooks/issues/3628)）：累计视图用阶梯堆叠面积，每日视图用堆叠柱。两图按当前图谱的主社区回溯归类，复用图谱配色与图例开关，悬停或轻点日期可查看社区明细与全站合计。回归测试覆盖补零、重复路径、未分类和逐日总量核对。

- [x] 增长趋势页「纵深路线健康度」历史排序（2026-11-08）：复用 `docs/depth-filters.js` 的 `DEPTH_ORDER`（主路线置顶、30 条纵深按起点里程碑年份排列），取代按平均健康度排序；保留分数组成、平均值、链接，并增加乱序输入回归测试。

- [x] 路线 roadmap 节点闪烁（2026-10-21）：取消路线连线动画（含导出 route_order 与 3D 投影接口），改为选中非「全量」路线时对应 roadmap 节点光晕与外发光脉动闪烁；减少动态效果设置下保持静态高亮。

- [x] 实验室成立时间排序（2026-10-21）：首页按 `data-founded-year` 自动升序排列后确定前 4 个默认入口；实验室路线页按 `founded_year` 升序生成选择栏、默认实验室和前后导航。首页年份与路线数据校验一致，未核实的成立年份保留现有依据说明。

- [x] 实验室路线扩展（2026-10-21）：新增香港大学 OpenDriveLab 与 MMLab，复用已有知识节点并注明机构交叉及日期依据；实验室增至 6 个后拆成独立卡片，默认展示前 4 个并可展开，「更多路线」改为通栏，Hero 与深链定位到独立实验室卡片。
- [x] 实验室路线展开按钮横跳修复（2026-10-21）：路线列表禁止 flex 压缩，由外层卡片裁切完成高度动画；新增按钮只淡入，不向下位移越过滚动边界，避免短列表在动画中临时出现滚动条、列宽先缩小再恢复。去掉列表自动上外边距，收起时原有按钮也保持位置；覆盖公司、实验室与纵深路线共用样式。

- [x] 增长趋势页「公司节点数」（2026-10-06）：按公司技术路线收录的现存知识节点统计，公司内按 ID 去重，跨公司分别计数；公司顺序与首页一致。复用纵深节点数的横向条形图、社区堆叠配色、图例、条末总数与窄屏布局；公司数据按需加载并缓存，支持 `star-history.html?view=company-nodes` 直达。
- [x] 增长趋势页「公司时间线」（2026-10-08）：公司路线甘特图，每家公司一行（顺序同首页），横线连起首末已注明日期的节点，同月节点合并为一个点（悬停列出标题与方向），未注明日期的节点不绘制；PC 端公司名在纵轴，窄屏把公司名放到各自横线上方让时间轴占满整宽；支持 `star-history.html?view=company-timeline` 直达；公司技术路线页（`company.html`）标题旁加「📅 全部公司时间线 →」入口。
- [x] 首页「实验室路线」与实验室时间线（2026-10-13）：首页公司卡加「公司路线 / 实验室路线」切换按钮，两者同卡（实验室多了再拆成独立卡片、「更多路线」改通栏）；新增 `lab.html` / `lab-roadmaps.json`（ETH RSL、RAI，RAI 由公司路线移入）。增长趋势页新增「实验室时间线」与「公司 + 实验室时间线」：后者按成立年份交错排列，公司蓝色圆点、实验室橙色菱形并附图例（色板已校验深浅两种底色），点击节点或名称跳回对应的 `company.html` / `lab.html`；甘特图按行数定高，不再被 460px 最小高度撑出空白；支持 `?view=lab-timeline` / `?view=org-timeline` 直达，实验室页标题旁加「📅 全部实验室时间线 →」。
- [x] 时间线左右滑动（2026-10-13）：甘特图每月宽度不足 8px（节点直径 9–15px，会互相压住）时启用时间窗——默认近 3 年（合并视图 95% 节点在 2024 年后），底部 Plotly 范围滑条左右平移、拖两端缩放，图上方一行「近 2 年 / 近 3 年 / 近 5 年 / 全部」快捷按钮；手动拖滑条后取消按钮高亮。桌面公司时间线跨度短不触发，窄屏三个时间线都会触发；触屏仍不开画布拖拽，避免吞掉页面滚动。带滑条时绘图区不低于 72px，避免 Plotly 压缩边距把滑条挤出图底。
- [x] 首页公司 / 实验室切换修复（2026-10-13）：按钮与链接的 `transition: all` 连 visibility 一起过渡，切换时旧面板按钮拖到 0.3s 末才隐藏、新面板首帧不可见，表现为停在公司路线再闪到实验室；面板内只过渡悬停用到的 background-color / color / opacity，逐帧采样确认每帧只显示一个面板。公司列表展开时切到实验室（按钮、Hero 数字或 `#home-lab-routes`）会自动收起，卡片随同一次高度动画回到折叠高度。
- [x] 增长趋势页「实验室节点数」「公司 + 实验室节点数」（2026-10-13）：与公司节点数同口径（机构内按知识节点 ID 去重、按主社区堆叠着色）；合并视图与合并时间线同序（按成立年份交错），名称前 ● 公司 / ◆ 实验室（标记着色，同时间线配色）。公司 / 实验室 / 合并节点数点击条形或名称跳到对应 `company.html` / `lab.html`，纵深节点数跳到对应 `roadmap.html?id=roadmap-depth-*`（主路线跳 `roadmap-motion-control`）；条形图按行数定高，行少时不留空白；支持 `?view=lab-nodes` / `?view=org-nodes` 直达。
- [x] 互链榜单页「社区」榜单（2026-10-13）：`hubs.html` 在全站 / 论文之外加「社区」标签，下方一行社区胶囊（名称 + 节点数，按规模降序）选具体社区，榜单按 `community_label` 从全站榜单筛出、沿用互链度降序与「再展开 30 个 / 展开全部」；`hub-rankings.json` 新增 `communities`（id / label / size，不含空的 other）。地址栏同步 `?community=<id>` / `?tab=paper`，未知 id 回落到最大社区；增长趋势页「社区节点数」点击条形或名称跳到对应社区榜单。
- [x] 首页「互链枢纽 · Top 10」社区标签（2026-10-13）：全站 / 论文之外加「社区」，标签下一行下拉选具体社区（首页不放 20 个胶囊，避免把 Top 10 挤到第二屏；完整胶囊在 hubs.html）；社区列表去掉逐行社区标签，窄屏每条少一行。数据为 `home-stats.json.top_community_hubs`（20 社区 × 前 10，gzip 后约 +7.6KB），旧缓存缺该字段时不显示社区标签。「查看完整榜单」跟随当前标签跳 `hubs.html` / `?tab=paper` / `?community=<id>`；窄屏标签与标题成组、与副标题拉开 12px。

- [x] **重构英雄区 (Hero Section)**：
    - [x] 压缩文字：将目前的 4 段文字（Kicker, Title, Subtitle, Desc）精简为 1 行核心标语 + 1 行副标题。
    - [x] 移除右侧侧边栏 (Hero Panel)：将“你现在更适合从哪进？”的逻辑融入目标导航卡片。
    - [x] 整合 Stats Bar：将 3 个统计卡片改为一行半透明的微型数据条。
- [x] **合并冗余区块**：
    - [x] 将“两条成长路线”、“当前技术栈主干”、“关系页”、“论文导航”这四个大区块（约 16 个卡片）合并为一个 **“探索入口 (The Gateway)”** 网格，仅保留 4-6 个最具代表性的入口。
    - [x] 移除“这个项目是做什么的”区块：其内容已在 Hero 区和 README 中体现，首页不再重复平铺。

## 二、 交互增强 (Interaction First)

- [ ] [路线发布核验](https://github.com/ImChong/Robotics_Notebooks/issues/5005)　按四种设备条件从首页进入主线，在中英文首页搜索纵深正式名称。从主线知识地图进入纵深并按“带回主线”返回对应模块。确认摘要只展示原版逐级讲解，播放器直接可见，24 章可跳播，旧书签仍可定位。合并后在 Pages 复核，再勾选本项。

- [x] 路线「全局总览」连线对齐（2026-12-08）：将节点边框换算到 SVG 坐标，确保弹窗入场动画与画布缩放时，阶段内箭头和跨阶段虚线仍接在节点边缘。总览节点高亮时保持原位。
- [x] 纵深路线「全局总览」独立浮窗（2026-11-14）：`roadmap.html` 知识地图「全局总览」由内联展开块改为全屏模态浮窗 `#roadmap-ltree-map`（`role="dialog"`、`aria-modal="true"`），默认按视口自动缩放全貌，支持「放大阅读 / 缩小看全貌」、工具栏 `+`/`−`/`0` 复位、鼠标拖动画布平移（带防误触）、滚轮与 `Ctrl/⌘ + 滚轮` 缩放、方向键/Esc 键盘控制与焦点锁定；触屏支持单指惯性平移、双指捏合锚点缩放，点按节点高亮树链与相邻跨阶段互链并弹出 `.tt-pinned` 详情浮窗（兼顾混合触摸屏），点阶段标题直接关闭浮窗并切到对应阶段。
- [x] 首页「项目查询」跳转与描边扫描冲突（2026-10-26）：入口卡 / `#wiki-search` 深链跳转聚焦搜索框时，搜索栏的 `:focus-within` 焦点环与 `playCardBorderTrace` 描边扫描叠在同一边框上。改为跳转聚焦时给 `.search-bar-wrap` 加 `.is-jump-focus`、不显示焦点环，只播描边扫描；焦点离开搜索栏后恢复，手动点击 / Tab 聚焦仍显示焦点环。
- [x] 更新记录「回到顶部」（2026-10-23）：底部按钮从标题 `scrollIntoView` 改为文档 `scrollTo({ top: 0 })`，并尊重减少动态效果偏好。WebKit 本地页面 + 合成活动数据验证：320/390/768px 旧落点 `scrollY=12`、1440px 旧落点 `26`；修复后均为 `0`，无横向溢出。线上桌面旧落点同样为 `26`。原生 iPhone 手势与浏览器地址栏显隐尚未实机验证。


- [x] **搜索框置顶 (Search-Centric Design)**：
    - [x] 保留搜索框的核心地位，并在目标入口与学习路线之后提供明确的知识检索入口。
    - [x] 增加搜索框的视觉权重（更大、带有毛玻璃效果、更明显的聚焦反馈）。
- [x] **图谱深度集成 (Graph Integration)**：
    - [x] 将 `mini-graph` 移至英雄区背景或作为右侧核心视觉元素。
    - [x] 实现图谱节点与搜索框的联动：在搜索时，背景图谱自动高亮相关节点。`mini-graph.js` 暴露 `window.RNMiniGraph.highlight(ids, query)/clear()`；首页 `main.js` 搜索命中后按结果 id + 标签词命中高亮相关节点、其余淡出（`.mini-node-dim`/`.mini-node-hit`），命中为空则不淡出避免整图变暗；清空/Esc 复原。验证脚本 `scripts/screenshot_home_search_graph_link.cjs`（`slam` → 命中 2 / 淡出 48 / 共 50）。
- [x] **全局导航精简**：
    - [x] Header 仅保留：Logo、搜索图标（移动端）、图谱入口、GitHub。
    - [x] **约束**：保留当前 `site-header` 的基础视觉设计（毛玻璃效果与布局），仅精简文字。

## 三、 风格对齐 (Aesthetic Refinement)

- [x] 按 [redesign-skill](https://github.com/elayadesign/redesign-skill) 审核并升级（2026-10-25）：保留品牌值（`#191919` / Notion 配色 / 960px 主栏 / 系统字体栈），只套审核规则。
    - 交互状态：全站 `:focus-visible` 焦点环（`:where()` 零特异性），搜索栏 `:focus-within` 环，按钮 / tab / chip 按压 `scale(0.98)`，各页「跳到正文」链接，补全 `prefers-reduced-motion`（平滑滚动、悬停上浮、按压、抽屉）。
    - 表面：去掉 `.card` 与 `.section-alt` 的背景渐变（点阵纹理保留）；阴影改为 `--shadow-tint` 着色并补亮色版；修 `.card:hover` 两种主题都用亮色 accent、未定义的 `--border-color`。
    - 动效：统一 `--ease: cubic-bezier(0.32, 0.72, 0, 1)`，`--transition` 改用它；短于 200ms 的过渡统一到 0.2s，去掉 `transition: all`；修 `var(--transition,.2s) ease` 展开后无效的两处；移动端 TOC 抽屉由 `left` 改 `transform`；入场动画 0.8s（`REVEAL_MS` 同步）。
    - 排版：`font-weight: 820` → 700，标题 `text-wrap: balance`、正文 `pretty`，`.kpi-value` 等宽数字，字体栈去掉 Roboto / Helvetica / Arial。
    - 完整度：新增 `404.html`（`<base>` 固定相对路径、`noindex`）；详情 / 路线页「未找到」时注入 `robots noindex`；读者可见的开发者术语改为自然文案；`graph.html` 的 `window.alert` 改页内 `role="status"` 提示；各页补 `og:image`（`assets/og-cover.png`）、`og:site_name`、`twitter:card`，无 `?id=` 参数的页面补 `og:url` 与 `canonical`。
    - 未采纳：首页 Hero 左上角柔光（按需求保留）、skill 的 Design Values（Geist、`#181818`、Hero 渐变标题、悬浮岛导航、1200px+ 容器）、字号全量吸附 Tailwind 阶梯、accent 饱和度、入场动画 64px + blur、`graph.html` 内联样式整体动效 / 配色。

- [ ] **引入 Technical Blueprint 风格**：
    - [x] 背景：暗色主题底色改为 `#0d1117`（与 `graph-3d.js` 画布同色，2D/3D 切换无色差），配套调深 `--bg-alt`/`--surface-strong` `#161b22`、`--border` `#30363d`、`--border-strong` `#6e7681`、`--text` `#e6edf3`、`--text-muted` `#9ba4b0`，`theme-color` / `manifest.theme_color` 同步 `#0d1117`；全站叠加细密点阵（`--grid-size: 22px` + `--grid-dot`，`body` 背景图与 `.hero-backdrop::before` 共用同一尺寸、同为文档原点且随内容滚动，叠加不产生摩尔纹；亮色主题 `--grid-dot: transparent` 保持纯净底不变）。对比度实测（暗色）：正文 16.0:1 / 次要文字 7.5:1 / 链接 6.9:1，均高于改动前（6.2:1）。
    - [ ] 字体：标题切换为工程感更强的 `DM Mono`，正文优化衬线比例。
- [x] **响应式体验优化**：
    - [x] 确保极简后的首页在手机端首屏就能看到搜索框和图谱入口。
    - [x] 图谱页 `graph.html`：「按社区着色」图例全端（PC + 移动）改为左下角 FAB，默认折叠；点击后自左侧滑出抽屉，点击空白/遮罩或 Esc 收起，避免遮挡画布。PC 端展开尺寸约为视口宽 1/4、高 1/3。
    - [x] 图谱页 `graph.html`：移动端 Chrome 下滑隐藏底栏后，画布壳层按 `visualViewport` / `dvh` 同步高度，避免 graph view 下方留白。
    - [x] 录制验证视频 `graph-mobile-viewport-fix.mp4`；同步刷新 README `media/graph-demo.gif`（1776 节点）。
    - [x] README 演示 GIF 升级为全站演示 `media/site-demo.gif`（替换并删除旧 `media/graph-demo.gif`）：首页入口卡 → 全库即时搜索（MPC）→ 图谱预览 → 完整图谱悬停 / 缩放 / 节点详情侧栏 / 3D 切换，带分步字幕；由 `scripts/record_readme_demo.cjs` 生成（1799 节点）。

---

## 执行节奏 (Implementation Phases)

### Phase 1: 结构手术 (Structure) - [x] *已完成*
- [x] 修改 `index.html`：删除冗余 Section，保留搜索和核心 Entry。
- [x] 将搜索框上移，Stats Bar 缩小。

### Phase 2: 视觉焕新 (Aesthetics) - [x] *已完成*
- [x] 更新 `style.css`：引入网格背景、新字体和组件阴影优化。
- [x] 重构 Hero 区布局，引入 D3 动态背景。

### Phase 3: 体验打磨 (UX)
- [x] 搜索结果列表优化：支持卡片式快速预览。首页搜索结果卡片摘要默认按 2 行 `-webkit-line-clamp` 收起（仅摘要长度 > 120 字符时），卡片内提供「预览全文 / 收起」就地展开开关（`.result-preview-toggle`，`aria-expanded` 同步），无需跳转详情页即可快速预览完整摘要；短摘要卡片不显示开关。验证脚本 `scripts/verify_search_preview.cjs`（`slam` → 10 张卡片 / 4 个预览开关；收起态 clientH 45 < scrollH 89、展开后全显 89）。
- [x] 详情页浮窗联动：正文里指向站内知识页的内链（`detail.html?id=` / `roadmap.html?id=`）标记为 `.detail-inline-link`，悬停弹出与图谱同款 hover 卡片（类型徽标 + 标题 + 摘要 + 「打开详情页 →」）；徽标优先取 `link-graph.json` 的细类型（concept / task / paper…）与社区色，与迷你图浮窗同口径。双向联动：悬停正文内链 → 「关联知识图谱」迷你图同一节点点亮（`.mini-node-linked`）；悬停迷你图节点 → 正文中指向它的内链点亮（`.detail-inline-link-linked`）。触屏（`hover: none`）不绑定，点击仍直接跳转。验证脚本 `scripts/verify_detail_inline_link_preview.cjs`（`wiki-concepts-sim2real` → 内链 Locomotion 浮窗可见 / 迷你图点亮 1 个节点；反向悬停迷你图节点 → 正文点亮 1 条内链）。
- [x] 技术路线页 `roadmap.html` 本库超链接同样悬停浮窗：正文、知识地图叶子、阶段速览相关项中的 `detail.html?id=` / `roadmap.html?id=` 复用同一套 hover 卡片；无迷你图时类型徽标回退 `roadmapKmapNodeType`（path 前缀）。桌面端绑浮窗时去掉原生 `title`，避免与浏览器 tooltip 重叠。验证脚本 `scripts/verify_roadmap_inline_link_preview.cjs`。
- [x] 全站节点超链接悬停浮窗统一：在 `docs/main.js` 中通过 `document` 级事件委托与按需懒加载 `site-catalog-v1.json`（`ensureGlobalNodeLinkPreview`），将同款节点浮窗扩展至全站所有 `detail.html?id=` / `roadmap.html?id=` 超链接，包括主页（最新知识节点、搜索结果、纵深路线按钮等）、详情页正文外区块（关联项、相关推荐、近期相关内容、来源链接、最近访问等）、更新记录页 `change-log.html`、互链枢纽榜单页 `hubs.html`、公司/实验室路线页 `company.html` / `lab.html` 等（并为这些页面补齐 `graph-tooltip.js` 引入）；同时修复 `setupGraphHoverTooltip` 首次显示时先移除 `.hidden` 再定位的时序问题，确保异步加载后浮窗定位准确。
- [x] 图谱页移动端动态视口：Chrome 底栏显隐时 `#graph-wrap` 用 `--app-vh`（`visualViewport.height`）撑满，消除下方空白条。
- [x] 详情页 Markdown 渲染修复：正文独立 `---` 行渲染为分隔线，并按整行分隔符剥离 YAML frontmatter。
- [x] 首页搜索索引修复：将 `tech-map/`、roadmap 与 references 纳入 `search-index.json`，支持搜索 `tech-map`。
- [x] 技术路线页 `roadmap.html`：基于导出阶段数据渲染可折叠阶段树（垂直 `<details>` 列表）；已移除折叠 Mermaid 线框总图与路线页内 Mermaid CDN。
- [x] 技术路线页 `roadmap.html`：favicon、顶栏统一为 🚀（与首页「技术路线指南」CTA 一致）；主题切换仍为 ☀️/🌙。
- [x] 技术路线页侧栏 TOC（桌面 ≥1632px）：卡片封顶 `min(76vh, 680px)`，列表区内滚动；移动端抽屉保持原样全高滚动。
- [x] 详情页「关联知识图谱」迷你图：1-hop 邻居按全图度数（节点大小）优先；≤16 全显示、超出取 Top-16；弹簧距离/强度随邻居大小变化（近=重要）；完整邻居仍走 `graph.html?focus=`。
- [x] 首页知识图谱预览：Top-N 诱导子图剔除孤立点并按度数回填可连通候选，避免「全局度数高但邻居不在预览集」的孤儿节点漂浮。
- [x] 详情页 Mermaid：正文 14px / 移动端 12px，增大节点 `padding` 与 `wrappingWidth`，减轻大字贴边与单行裁切；灯箱仍按 1.75× 离屏高清重绘。
- [x] 详情、路线和问答共用 Mermaid 布局。过宽的横向长流程先试排为纵向，仅在宽度减小时采用。放大预览沿用所选方向，原始源码保持不变。用 PMM 闭环、VLA 路线和 SONIC 多分支图核验。
- [x] Mermaid 13 放大预览。字体加载完成后，详情、路线和问答将页面实际字体同时用于 Canvas 测量和 SVG 绘制，换行宽度随字号等比变化。纵向试排识别新版 SVG，容器的间距和边框只作用于外层。用楼梯与障碍任务页检查桌面滚轮缩放和手机双指缩放，确认标签留在节点框内、宽图能缩回全图、横竖屏切换后重新居中。
- [x] 长标签沿用 Mermaid 计算的节点框和箭头位置，`foreignObject` 通过 `overflow: visible` 避免文字裁切。限制宽图缩小比例，窄屏可在图内横滑。时序图的消息和循环标题用底色描边隔开生命线。
- [x] PC 和移动端 Mermaid 公式排版（2026-11-29）。节点和连线标签支持 `$...$`、`$$...$$`、`\(...\)` 和 `\[...\]`。由 Mermaid 内置 KaTeX 生成 MathML，正文图和放大预览共用渲染逻辑，触屏显示轻触放大提示。用 ContactMimic 详情页核验桌面 Chromium、Android 视口和 iPhone WebKit 视口。
- [x] Mermaid 正文与放大预览中的标签沿用图表布局计算时的字体和换行规则，并允许文字完整绘制到测量框边缘。核验 ContactMimic 子图标题和带显式换行的标签。
- [x] Mermaid 时序图暗色对比度：共享样式降低 `rect` / `box` 背景在暗色主题下的填充不透明度，消息及箭头保持可读。自动编号与激活条边框采用主题配色；详情、路线、问答和已打开的放大预览随主题刷新，共用渲染队列以避免配色或字号串用。
- [x] 纵深路线「路线一览」Mermaid：节点标签 `**Stage N**` 改为 `<b>Stage N</b>`（与已有 `<br/>`/`<em>` 对齐）；`main.js` 渲染前将残留 Markdown `**…**` 规范为 `<b>`，避免星号原样显示。
- [x] Markdown 嵌套列表：`renderMarkdownContent` 保留缩进层级，路线页「其它纵深路径 / 关联知识页」等不再被拍平为同级 bullet。
- [x] 首页「更多路线」六按钮排版：`home-entry-route-links` 最小列宽 132px → 118px，861–940px 窗口宽度下不再出现 5+1 孤行；≤860px 移动端保持 2×3 网格。
- [x] 首页「更多路线」按钮按方向起点里程碑的历史顺序排列：传统控制（ZMP 1972）→ 安全控制（CLF 1983）→ 接触操作（阻抗控制 1985）→ 模仿学习（行为克隆 1988）→ 强化学习（Q-learning 1989）→ 感知越障（2020s）。
- [x] 首页「更多路线」扩为十按钮并保持历史序：新增导航（概率 SLAM 1986）、移动操作（移动操作臂协调 1994）、BFM（DeepMimic 2018）；原 VLA·BFM 合并按钮拆为独立 BFM 与 VLA（RT-2 2023）两个入口。
- [x] 首页「更多路线」扩为十三按钮并保持历史序：新增 WAM（World Action Models 综述形式化，2026）；默认展示最新 4 条（感知越障 / 动作生成 / VLA / WAM），BFM 并入折叠区；展开文案同步为 13 条。
- [x] 首页「更多路线」扩为十八按钮并保持历史序：新增人形群控展演（央视春晚 540 台 Alpha 1S 群舞，2016；插在动作重定向与 Sim2Real 之间）；展开文案与 `main.js` 同步为 18 条。
- [x] 修复合并冲突冲掉的「人形群控展演」首页按钮：`docs/index.html` 补回入口，默认折叠态文案「17 → 18」。
- [x] 修复移动端折叠态 WAM 通栏：末行居中规则改为仅 `.is-expanded` 时生效，避免 hidden 节点被 `:nth-child` 计入导致第 13 项误判孤行。
- [x] 更新记录页 `change-log.html`：超量日先预览 10 条；提供「再展开 10 项 / 展开全部 N 项 / 收起至前 10 项」，视觉沿用箭头+文案样式（PR#1245）。
- [x] 站点活动改由 git 驱动：首页「最新知识节点」/ 更新记录热力图 / 图谱 `activity` 取 `wiki/` `roadmap/` 提交（`A`=新增）；`log.md` 降为叙事层。浅克隆回退日志。
- [x] 修复首页「最新知识节点」回填方向：`wiki-activity.days` 为升序，回填须自新到旧；并为回填项补齐 `recency`（避免空白日期）；社区短标签与 `community_short_label` 对齐（去掉英文括注）。
- [x] 更新记录页热力图计数与筛选同步：默认按 `added_count` 着色/提示「个新增节点」；点击「显示维护节点」后按 `count`（新增+维护总量）重绘色阶与 tip，再切回仅新增。
- [x] 更新记录页说明文案精简：副标题 / 筛选提示 / 时间线 intro 缩短；筛选提示加 `word-break: keep-all`，避免中途突然断行。
- [x] 修复更新记录页移动端大段空白：`.updates-filter-hint` 的 `flex: 1 1 12rem` 在 column 布局下被当成高度；改为仅 ≥641px 横排时启用，移动端 `flex: 0 1 auto`。
- [x] 详情页标题：有 `sources/repos/` 源码关联的节点在 `#detailTitle` 末尾显示 ⭐️（与首页「最新知识节点」/更新记录/互链榜同口径；`site-data` 写出 `has_repo`，前端 `detailPageHasRepo` 另有正文回退检测）。
- [x] 详情页 Mermaid 灯箱：加载态文案 + `stage-pending` 在 `fit` 完成前隐藏，消除「空面板 / 先大后缩」闪烁。
  - [x] 图谱页 `graph.html`：参数面板新增「显示节点名称」开关（默认关闭）；2D SVG 标签与 3D HTML 叠加层共享同一状态，开启后两端同时显示。
  - [x] 图谱页 `graph.html`：参数浮窗去掉「显示节点名称」勾选项；`showNodeLabels` / `setShowNodeLabels` / 2D·3D 标签同步逻辑源码保留（默认仍关闭，无 UI 入口）。
  - [x] 图谱页 `graph.html`：参数面板新增「更新明度渐变」开关（默认关闭）；节点时间口径对齐「更新记录」页（`link-graph.json` 节点级 `activity` 字段，取 git 最近触达日；浅克隆回退 log.md），开启后最新节点全亮、越旧越暗（下限 0.2 保持可见），无更新日期的节点按最暗显示；2D SVG 与 3D 视图共享同一开关。
  - [x] 图谱页 `graph.html`：「更新明度渐变」明暗分级由线性改为指数曲线 `f(t)=(e^{k t}-1)/(e^k-1)`（`k=3`）：归一化时间 t∈[0,1]（0=最旧，1=最新），越新越亮、近期对比更陡；2D / 3D 仍共享同一开关与下限 0.2。
  - [x] 图谱页 `graph.html`：参数面板「显示社区标签」勾选框（**默认开启**，用户可在参数浮窗自行关闭）；开启时社区名称以**胶囊卡片**（社区色圆角底 + 亮度自适应文字）漂浮显示在各聚类中心点（2D SVG 图层 + 3D HTML overlay 双端实现，3D 按 3D 质心投影），并随筛选/聚焦只统计可见节点；仅「按社区」筛选/着色时可勾选，按类型/健康度筛选时置灰不可选。
  - [x] 图谱页 `graph.html`：修复 3D 社区标签在力引擎收敛后冻结的问题——标签重投影原仅由 `onEngineTick` 驱动（alpha 收敛即停发），现同时挂 `controls` 的 `change` 事件，相机旋转/缩放/飞行动画期间持续跟随（3D 节点名称标签同因并修）；2D 标签在 `gRoot` 组变换内天然跟随，实证无此问题。
  - [x] 图谱页「3D 立体」在首个 3D 模拟步后，以可见节点的质心取景，避免从 2D 切入时节点群偏到左下角。布局初步稳定后再适配一次，之后切回 3D 时保留相机视角。
  - [x] 图谱页 `graph-3d.js`：修复 3D 社区标签旋转/平移卡顿——相机 `change` 路径改为 rAF 合并 + 缓存世界坐标质心后只做屏幕重投影（避免每帧 O(N) 重算）；定位由 `left/top` 改为 `translate3d`（`will-change: transform`），减少 layout thrash。
  - [x] 图谱页社区漂浮标签：字号随社区节点数缩放（√n 插值）；**2D / 3D 分开**——2D **8–28px**，3D **8–16px**（3D 另有相机 scale，字号收窄）；胶囊内边距等比跟随。
  - [x] 图谱页社区漂浮标签：兜底桶 `community-other`（「其他（Other） 社区」）不漂浮显示；图例与筛选仍保留；字号区间亦排除该桶。
  - [x] 图谱社区上限：`PRIMARY_COMMUNITY_CAP` / `MAX_COMMUNITIES` **21**（命名席位；含「其他」时图例总数目标约 **20**）。
  - [x] 图谱页 3D 社区漂浮标签：随相机距离（滚轮缩放）与节点一起放大缩小（`translate3d` + `scale`，相对首次适配基线距离；zoom 钳制随画布短边约 **0.4–1.75** / 窄屏 **0.55–1.25**）；2D 标签在 `gRoot` 变换内天然跟随。
  - [x] 图谱页 3D 社区漂浮标签：按画布短边相对 ~800px 参考值 **连续缩放**字号（√ 比例，钳制约 **0.78–1.28**，绝对字号约 **7–22px**），取代旧的「移动端字号×0.55 + zoom×0.55」二元收紧，避免手机/平板有效字号落到 ~3–5px、大屏却完全不放大；验证脚本 `scripts/verify_graph_community_labels_3d_responsive.cjs`。
  - [x] 图谱页 3D 社区漂浮标签：点「适配屏幕」飞行动画期间锁定胶囊 scale 为落稳尺寸，并提前写入目标距离基线，避免中途 `|cam−lookAt|` 偏离导致标签大小闪一下。
  - [x] 图谱页 `graph.html`：筛选浮窗保留顶部「按类型 / 按社区 / 按开源 / 按健康度」按钮四选一；当前维度的勾选项改为与「路线视图 / 研究机构」一致的可折叠 `<details>`，折叠标题在有选中时显示数量（如 `3 个社区`）。
  - [x] 图谱页 `graph.html`：筛选浮窗在「按健康度」前新增「按开源」着色/筛选——已开源节点 `#2dd4bf`（teal，关联 `sources/repos/`，与详情页 ⭐️ / `has_repo` 同口径），未开源节点 `#fb7185`（rose）；图例可点选聚焦，筛选勾选项带数量；2D / 3D 共享着色；验证脚本 `scripts/verify_graph_opensource_filter.cjs`。
  - [x] 图谱页 `graph.html`：筛选浮窗内「按社区（当前维度）/ 路线视图 / 研究机构」三区改为手风琴——同时仅展开一个，默认展开「按社区」；展开区吃满中间剩余高度，收起项靠在上方或下方；验证脚本 `scripts/verify_graph_filter_accordion.cjs`。
  - [x] 图谱页 `graph.html`：路线视图 chip 保持紧凑换行，不随筛选浮窗手风琴吃满剩余高度；「按社区 / 研究机构」仍吃满；收起的「研究机构」仍钉在容器底。
  - [x] 图谱页 `graph.html`：筛选浮窗在「连接数 Top N」下方新增「更新时间 Top N」滑块——左=最新子集、右=全部（默认全部）；排序口径对齐 `activity` / 更新明度；与连接数 Top N 同时生效时取交集；清除筛选一并复位；验证脚本 `scripts/verify_graph_recency_topn.cjs`。
  - [x] 图谱页 `graph.html`：筛选浮窗「连接数 Top N / 更新时间 Top N」改为与下方手风琴同款可折叠 `<details>`（默认收起；折叠标题显示当前值如「全部」/`N`；两区互斥二选一，可全部收起；不进三区互斥）；验证脚本 `scripts/verify_graph_topn_collapse.cjs`。
  - [x] 图谱页 `graph.html`：更新时间 Top N 增加「按节点 / 按日期」切换——默认仍按最新 N 个节点；按日期则整日保留（滑块改为最近 N 个活跃日，同一天节点一并留下）；从节点子集首次切到日期时按该子集覆盖的日期展开；两种口径各自记住滑块；清除筛选复位为按节点+全部；验证脚本 `scripts/verify_graph_recency_date_mode.cjs`。
  - [x] 图谱页 `graph.html`：更新时间 Top N 默认仅计 **新增**（git 首次加入日 `added`）；「显示维护更新」打开后改用最近触达日（`activity`，含维护）；与按节点/按日期正交；清除筛选复位为仅新增；`link-graph.json` 节点写出 `added` 字段。
  - [x] 图谱页 `graph.html`：筛选浮窗「当前按…着色与筛选」文案上移到标题栏正下方（模式 tab 之上）。
  - [x] 图谱页 2D 力模拟：略欠阻尼、**最多一次回弹**（验收以「刷新布局」为准，不用时序动画）——`velocityDecay=0.54`、极短 warmup 20 tick 后 `alpha=0.9` 开场、度数加权弹簧；3D 力参数保持对话前原状。
  - [x] 图谱页 2D 时序动画：退出时清零 `alpha`/`alphaTarget` 并停模拟（不再走 pause 路径把加热目标钉在 0.3）；`closeSidebar` 仅在侧栏确实打开时才 viewport sync / relayout restart，避免「退出后点空白 → 力模拟自振抖动」；验证脚本 `scripts/verify_graph_timeline_exit_settle.cjs`。
  - [x] 图谱页时序动画播放方向：按 git 首次加入日 `added` **从最老到最新**显现（缺日期置末）；不再用会塌成同一天的 frontmatter/mtime `recency`（否则退化成路径字母序，新页面先出现、老任务页最后才出现）。「显示维护更新」打开后改用 `activity`。验证：`tests/graph-timeline-order.test.cjs`、`scripts/verify_graph_timeline_order.cjs`。
  - [x] 图谱页时序动画按钮交互：进入后立刻退出、拖到 0 / 回到起点再退出、连点切换、播放中「刷新布局」、播完再播、2D↔3D 切换、3D 时序退出，均恢复可见全图；拆除时打断 pop-in transition 并在恢复力模拟成员后同步 DOM。验证：`scripts/verify_graph_timeline_buttons.cjs`。
- [x] 首页「互链枢纽 · Top 10」底部入口改为「查看完整榜单 →」，新增 `docs/hubs.html` 全量互链榜单页（数据源 `exports/hub-rankings.json`，全站 / 论文双 tab）。
- [x] 首页 Hero 盘点条新增「主路线」（数字 1，位于「互链关系」与「纵深路线」之间）；四项数字可点：知识节点 / 互链关系 → `graph.html`，主路线 → 锚到「从零开始」卡并顺时针描边一圈，纵深路线 → 锚到「更多路线」卡描边一圈（不展开）后短时高亮「展开全部…」文案。
- [x] 首页入口卡边框描边多分辨率对齐：SVG 改为按 border-box 像素定位（计入 border 宽度与亚像素 `getBoundingClientRect`），去掉 padding-box `inset`/`%` 尺寸冲突；圆角跟随 computed `border-radius`；动画期间 ResizeObserver 跟随卡片尺寸。
- [x] 首页 Hero 顶栏下方留白收紧：桌面 `.hero` padding `68px 0 44px` → `32px 0 28px`，移动端 `38px 0 30px` → `24px 0 22px`，减少「持续更新的机器人技术栈地图」徽章上方空档，入口卡更易落在首屏。
- [x] 首页 Hero 规模数字（知识节点 / 互链关系 / 主路线 / 纵深路线）每次进入/刷新 count-up 翻滚；内联脚本首屏前归零避免终值闪跳；立刻用 `data-fallback` 开播（不等 fetch、不重播）；翻滚中保持终值文字色（不变强调色）；去掉位移动画；重 DOM 延后以减轻卡顿；`prefers-reduced-motion` 时直接显示终值。验证脚本 `scripts/verify_hero_stats_countup.cjs`。
- [x] 首页 Hero 徽章「持续更新…」前蓝点改为慢呼吸灯（`hero-badge-dot-breathe`，3.6s 正弦感曲线，透明度 0.68↔1 + 峰谷短暂停留 + 外环微强弱，避免闪烁）；`prefers-reduced-motion` 下保持静态圆点。
- [x] 详情/模块/路线「未找到」与长正文切换抖动：根因是经典滚动条有无导致居中主栏横移（宽仍同为 912px），以及空态 `.section` 在 JS 隐藏前吃掉 88px 顶底留白；修复为 `html { scrollbar-gutter: stable }`、空态 section 默认 `hidden` + `padding: 0`，并把空态卡片放进与正文相同的 `detail-content-layout` / `detail-content-main`。验证脚本 `scripts/verify_detail_empty_column_stable.cjs`。
- [x] 详情页英雄区简介：`#detailSummary` 走与正文相同的 `renderMathBlocks` + `renderDetailMath`，避免 `$O(n)$` 泄漏为 `\(...\)`；`.detail-summary .math-inline` 沿用正文公式高亮。
---

### Phase 4: 信息架构优化 (Information Architecture) - [x] *已完成*
- [x] 首页调整为：目标入口 → 搜索 → 最新内容 → 知识图谱 → 互链榜单。
- [x] 新增目标入口：从零开始、项目查询两张卡，强化学习 / 传统控制并入「更多路线」通栏卡。
- [x] 移除 Hero 区与目标入口、知识图谱预览重复的两个 CTA 按钮。
- [x] 详情页移除“通用详情页”“正文同步内容”“消费 JSON”等面向实现的措辞，统一为读者语言。
- [x] 去重收敛：删除独立「学习路线」区块，纵深路线（强化学习 / 传统控制 / 模仿学习 / 安全控制 / 接触操作）统一并入目标入口区的「更多路线」卡。
- [x] 「项目查询」入口卡点击后直接聚焦搜索输入框（`data-focus-search`），减少锚点跳转后的二次寻找。
- [x] 「项目查询 / 知识图谱」入口卡：滚到对应区块（`#wiki-search` / `#mini-graph-section`）**窗口顶端**（`scrollIntoView({ block: 'start' })`，与旧锚点一致），再对模块（`#wiki-search-panel` / `#mini-graph-wrap`）顺时针描边一圈；项目查询仍额外聚焦搜索框；深链同效。Hero「主路线 / 纵深路线」仍居中。
- [x] 「项目查询」点击卡顿优化：点击后立刻 `focus`（不再等 scrollend）；滚动接近落点即开描边（rAF 轮询，fallback 420ms）；空查询 focus 静默预取搜索索引（不写「加载中…」）；`pointerdown`/`mouseenter`/idle 预取 `search-index.json`；描边 SVG 推迟到下一帧挂载；去掉描边 `drop-shadow` 滤镜以免动画期掉帧。
- [x] 删除搜索区副标题（与输入框 placeholder 重复），Hero 副标题改为面向读者的引导语。
- [x] 删除目标入口区标题「选择你的入口」与副标题「按当前目标进入最短路径…」：与 Hero「先选一个入口」重复，入口卡本身已自解释。
- [x] 同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，1933 节点；首页帧已无入口区标题/副标题）。
- [x] 再次同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，2031 节点 / 17987 边；70 frames / 3.21 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，2058 节点 / 18475 边；70 frames / 3.12 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`：录制脚本真实点击「项目查询 / 知识图谱」入口卡并纳入顺时针描框特效（`scripts/record_readme_demo.cjs`，2060 节点 / 18500 边；88 frames / 3.48 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，3000 节点 / 26062 边；78 frames / 2.86 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`：首页主标题已为「从运动控制到 Physical AI」、主路线入口卡为「一条主线打通具身智能全栈」（`scripts/record_readme_demo.cjs`，5420 节点 / 47779 边；82 frames / 1.78 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`：首页主标题已为「从运动控制到物理智能」（`scripts/record_readme_demo.cjs`，5423 节点 / 47876 边；67 frames / 1.39 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，5947 节点 / 51954 边；82 frames / 1.99 MB）。
- [x] 再次同步刷新 README `media/site-demo.gif`（`scripts/record_readme_demo.cjs`，7400 节点 / 61087 边；88 frames / 1.45 MB）。录制脚本选悬停 / 点击节点时不再设固定直径门槛（7400 节点适配全屏后最大节点约 5px，原 7 / 8px 门槛让「悬停看简介」「点击开侧栏」两步被跳过），并只悬停视口偏上的节点，免得浮窗翻到上方被工具栏遮住。
- [x] 全站 footer 作者名「Chong Liu」可点击跳转个人主页 `https://imchong.github.io/index.html`（新标签打开）；`.footer a` 继承次要文字色、悬停强调色。
- [x] 全站 sticky footer：`body:has(> .footer)` 用 flex 列布局 + `main { flex: 1 }`，短内容页把 `.footer` 推到视口最底部；无 footer 的页面（`graph.html` / `references.html`）不启用。

---

## 验收标准 (DoD)
- [x] 首页滚动条长度缩减 50% 以上。
- [x] 首页首屏 (Above the fold) 必须包含：核心定位、规模统计，并紧接按目标选择的入口。
- [ ] Lighthouse 性能/可访问性评分目标 90+：历史勾选缺少可复用的当前测量记录；2026-09-07 复核未运行 Lighthouse，须按工程计划 #35 补测后确认。

## 2026-09-06 工程可靠性专项

完整顺序与验收见 [根目录工程计划](../../plan.md)（PR #1820），每个改进项独立提交。

- [x] 缓存隔离（编号 10）：只清理本项目旧缓存；请求限定项目路径；缓存读取不跨项目。新增 3 项 Node 行为测试，并接入 Tests 工作流和 `make ci-test`。
- [x] 搜索失败恢复（编号 13、16 搜索端）：失败后可重试，索引与社区请求设 30 秒超时；错误提示提供重试和图谱入口。新增 4 项行为测试。
- [x] 过期搜索保护（编号 14）：覆盖清空后的成功/失败回填、快速换词、Esc 和社区筛选切换，共 5 项新行为测试。
- [x] WebGL 失败恢复（编号 15）：6 项行为测试覆盖库缺失、创建/show/清理异常、正常往返、自动恢复已存 3D 偏好失败。测试模拟渲染器边界；正常 GPU 性能与真机浏览器待后续实测。


## 2026-09-06 正文按页加载

- [x] 正文拆分为目录与内容哈希文件；详情和路线只加载当前页正文，模块与预览只用元数据，保留旧导出兼容现有工具。
- [x] 内链预览、Markdown 深链、实体旧 ID 与路线重定向行为回归；失败可重试、返回搜索并打开原文；正文 404 自动刷新目录一次。
- [x] SW 移除两份正文全集的默认预缓存；目录网络优先，已缓存哈希正文直接复用；其余大数据缓存优化仍待推进。
- [x] 精确导出契约门禁与 15 项新前端行为测试、9 项 Python 导出测试；同内容目录 5.70 MB，对比全集 29.04 MB，正文中位数 4.92 KB。
- [ ] 真实浏览器验收与截图：本轮本地预览被云浏览器拦截；行为测试不等同 E2E。交付与最终 CI 见 [工程计划](../../plan.md)。

## 2026-09-07 性能计划复核

本节同步 [工程计划的近期执行顺序](../../plan.md#下一批执行顺序按投入收益比)，仅更新计划；下面的性能改动尚未实施。基线为 `4b0320bf`，线上资源体积与 Node 微基准的测量边界统一以工程计划为准。

- [x] 核对正文按页加载 PR #1852 已进入 main、四项 PR CI 通过；#16 详情错误重试与原文入口已实现，真实浏览器验收仍待补。
- [x] 更新性能基线：搜索索引 68.65 MB / 线上 gzip 16.82 MB，侧栏索引 29.31 MB / gzip 7.76 MB；本轮前端行为测试 33/33 通过。
- [x] 第 1 批，#4/#12（2026-09-09）：SW 预缓存拆为必要外壳（`/`、`index.html`、`style.css`、`theme-init.js`、`main.js`，整批安装）与可选资源（逐个缓存，失败不阻断安装）；`search-index.json`、`link-graph.json`、`wiki-activity.json`、`hub-rankings.json` 退出安装期预取，同内容本地合计 83.58 MB 原始 / 19.09 MB gzip 不再于安装时下载。首页删除无条件 idle/1.2s 预取，搜索索引改由 hover/pointerdown、`focus`、`#wiki-search` 深链与实际查询触发；加载提示与失败重试不变。6 项新行为测试（前端 39/39）。**未做**真实浏览器安装/升级/离线与首次搜索延迟验收。上文 Phase 4 的 idle 预取是历史实现记录，后续策略以本项为准。
- [x] 第 1 批，#8（2026-09-09）：`ensureLinkGraphData()` 让详情页社区/路线/机构徽标、局部图谱与近期关联更新共用一次 `link-graph.json` 请求与解析（原 5–6 处各自 fetch + parse）；失败清空 Promise 可重试，局部图谱仍用自建副本喂 d3，不写共享对象。同内容本地 Node 单次解析 14–29 ms、连续 5 次 111 ms（5,903,592 字节 / 3,891 节点 / 34,594 边）。3 项新行为测试（前端 42/42）。搜索块社区索引（自带超时/取消）与首页迷你图请求属 #5，未合并。
- [x] 第 1 批，#3（2026-09-09）：图谱侧栏由 `index-v1.json`（29,827,800 字节 / gzip 7,854,231）改读无正文的 `site-catalog-v1.json`（5,911,738 / gzip 1,245,990，−80.2% / −84.1%）；导出端把论文笔记链接（含正文行内链接）写进目录条目，侧栏删掉正文正则扫描，3,925 页逐页比对渲染结果一致。`index-v1.json` 继续生成供旧客户端。2 项 Python 契约测试 + 4 项前端行为测试（前端 58/58，导出质量 13/13）。
- [x] 第 1 批，#36（2026-09-09）：首页紧凑列表只用 `home-stats.json` 的 `latest_wiki_nodes` 取前 5 条新增，`Promise.all` 不再等 `wiki-activity.json`（3,822,794 字节 / gzip 529,232 / Node 解析 17 ms）；凑不满 5 条才按需回填并重渲染一次；`change-log.html` 完整时间线与热力图仍先取活动全集。3 项新行为测试（前端 45/45）。浏览器端 LCP/INP 未测。
- [ ] 第 2 批，#5：导出首页 Top-50 子图及独立社区映射，首页预览与筛选不请求全图。
- [x] 第 2 批，#9（2026-09-09）：`detail.html` / `roadmap.html` 各去掉 6 行 KaTeX + Mermaid 静态外链（实测合计 1,082,125 响应字节 / 3,648,639 原始字节），改由 `ensureKatexLoaded()` / `ensureMermaidLoaded()` 按正文是否含定界符或 `.mermaid` 节点注入，`integrity`/`crossorigin` 不变，失败静默降级可重试。3,925 页中 2,184 页（55.6%）两者都不需要。5 项新行为测试（前端 50/50）。图谱页同步去掉 `vendor/3d-force-graph.min.js` 静态引入（1,313,897 字节 / gzip 346,310），改由 `ensureGraph3DLibrary()` 在进入 3D 时注入，加载期按钮忙、失败仍走既有 2D 恢复路径（4 项新测试，图谱相关 10/10）。G1 推迟的「仅初始化当前视图」仍属图谱专项；首页 3D 懒加载与 WebGL 失败恢复不变。
- [ ] 第 2 批，#1/#7：索引精简、倒排候选集和 Worker 内加载/解析；先降低冷启动与全量扫描成本，再优化 Top-K。
- [ ] 后续，#37：单页元数据与局部邻接数据减少全站目录/图谱依赖，保留深链、预览和路线。
- [ ] 图谱专项，#6：按下节 G0–G6 推进；先测量与减负，再做真实子图，Canvas/Worker/3D 批绘制由瓶颈决定。G0/G1/G2/G3 已落地（2026-09-09），剩余首批为 G4。
- [ ] 并行门禁，#35/#11/#23/#24：每项记录同内容冷/热缓存、首次搜索和详情切换指标；版本兼容、数据契约、浏览器交互随变更验收，真机/GPU缺失明确留空。每完成一项独立提交并推送。

- [x] 本地真实浏览器验收（2026-09-09，headless Chromium + 本地静态站）：首页 0 次 `search-index.json` / `wiki-activity.json` 且「最近新增」5 行正常，聚焦搜索框后才拉索引；SW 激活后缓存 16 条、四份大数据均不在其中（安装下载 19,007,133 → 286,421 gzip 字节）；无公式无图表详情页 0 次组件请求，含公式图表页按序注入并渲染出 15 个 `.katex` 与 1 个 Mermaid SVG，CDN 不可达时静默降级；图谱页 2D 不取 3D 库与 `index-v1.json`，点 3D 后注入 1 次并成功进入 3D。**未测**手机 / Safari / 弱网 / 真机 GPU / LCP / INP；沙箱浏览器直连 jsdelivr 受阻，成功路径用同一份官方文件本地兜底（SHA-384 与 `integrity` 一致）。


## 2026-09-08 图谱动态渲染性能计划

完整依据、估时、设计约束与验收见 [工程计划图谱专项](../../plan.md#2026-09-08-图谱动态渲染性能专项)。G0 已于 2026-09-08 完成并改写了 G4/G5 的先后判断；G1（部分）、G2（部分）、G3 已于 2026-09-09 完成，实测见 [G2/G3 前后对比](graph-perf-g2-g3.md)；G4–G6 实现与真机性能验收仍未完成。原 #6 拆为 G1–G6，关联 #9/#24/#35，其他全站任务状态不变。

- [x] G0 / #35：已完成 —— `scripts/measure_graph_perf.cjs` + [基线报告](graph-perf-baseline-g0.md)。固定数据 SHA `224d420972e9b4c2`（3,867 节点 / 34,409 边）；力 tick p50 45.6 ms、DOM 写入 p50 89.3 ms（社区标签仅 1.2 ms）、`applyFilters()` 132.2 ms；刷新布局 4 s 内 14–16 个长任务、最长 1.33 s；3D 每帧 38,272 draw calls / 1,660,608 三角形。正常 GPU、手机与 Safari **未测**（headless 软件光栅）。
- [x] G1 / #6/#9：**部分完成** —— warmup 按 16ms 时间预算分片 + `warmupToken` 取消旧任务、刷新布局改走分片路径；刷新种子由固定 80px 改为 `max(80, √N × 8)`；三个滑块按帧合并。实测：刷新布局最长长任务 1,141–1,307 → 284–305 ms，帧耗时 p50 252–284 → 52–58 ms，滑块输入主线程占用 1,130 → 0.3 ms（[前后对比](graph-perf-baseline-g0.md#g1-前后对比2026-09-08)）。社区标签按变化更新**不做**（实测 1.2ms 非瓶颈）；只初始化当前视图与 2D 降级**推迟**并入 #9。
- [x] G2 / #6：**部分完成** —— 3D 节点标签按需创建、不可见时不写逐节点样式、先判可见再投影；悬停刷新改走 `__threeObj` 不再遍历整棵场景树。实测：悬停刷新 403.1 → 18.0–22.5 ms（约 19 倍），`syncLabels()` 346.0 → 12.7–14.5 ms（约 24 倍），标签关闭时标签 DOM 3,868 → 0（[前后对比](graph-perf-g2-g3.md)）。**普通边细线经实测否定不做**：`linkWidth→0` 后本库为每条边各建一个 `THREE.Line`，draw calls 38,288 → 38,287 无合批，几何体数反由 2 涨到 34,421 且高亮加粗失效 —— 修正 G0 第 7.4 条，合批只能走 G6。拖拽重新加热已按手势去重，非瓶颈，不改。
- [x] G3 / #6：**已完成** —— `syncFilterSimulation()` 把力模拟成员换成筛选子图，`syncGraphDomFromSimulation` 按 `simulation.nodes()` / `forceLink.links()` 直写坐标；被筛掉的节点速度清零就地冻结，取消筛选原地恢复；节点 ID、DOM 身份与邻接信息不动。实测（Top 300）：`simulation.nodes()` 3,868 → 300、`forceLink.links()` 34,420 → 3,435，力 tick 69.2 → 4.2 ms、DOM 同步 191.2 → 14.1 ms，**每 tick 合计 ≈ 260 → ≈ 19 ms**，首次接近 16.7 ms 帧预算。全图态每 tick 仍 ≈ 203–230 ms，未达标，剩余属 G4。
- [x] G4 / #6（边层部分）：**2D 边改 Canvas 批绘制**（节点/标签/交互仍在 SVG，键盘、搜索与详情导航未动），见 [G4 前后对比](graph-perf-g4.md)。同机同数据（SHA `47e04a996f7c4354`，3,968 节点 / 35,490 边）实测：SVG 元素 51,429 → 15,938、每 tick 坐标属性写入 145,928 → 3,968、渲染同步 p50 143.6 → 19.7 ms、每 tick 合计 ≈217 → ≈96 ms、`applyFilters()` 115.3 → 56.1 ms、首屏就绪中位数 5,214 → 4,749 ms。功能门禁 `scripts/verify_graph_edge_canvas.cjs` 16 项全通过。真机 GPU、手机、Safari 与高 DPR 屏上的像素比上限 **未测**。
- [ ] G5 / #6（**G4 后门槛成立，下一批**）：Worker 力模拟、最新坐标快照、有界传输、拖拽命令与版本取消；保持 2D/3D 数据独立，失败可回退；3D 接入单独评估。
- [ ] G6 / #6（按测量决定）：3D 节点实例化、连线批绘制、按设备控制像素比，验证透明度、高亮、拾取与 GPU 资源释放。
- [ ] #24/#35：固定全图/Top 300/单社区，覆盖展开、刷新、拖拽回弹、悬停、缩放旋转、筛选恢复、2D/3D 切换、标签与时序退出；报告 P50/P95 帧耗时和长任务，不只报平均 FPS。桌面接近 60 FPS/移动端稳定 30 FPS 为待验证目标。
- [ ] 交付：每完成一项独立提交并推送，附同内容前后对比与功能回归；保留全图动态入口，不以缩短动画或仅降低透明度宣称完成优化。


## 2026-09-28 纵深路线入口补齐

- [x] 首页「更多路线」补齐扩散与流匹配策略入口，保留默认四条与展开/收起行为。
- [x] 统一路线标题、仓库 README、路线索引和 VLA 互链名称，保留原路径与页面 ID。
- [x] 展开按钮根据实际入口数量显示，避免新增路线后仍显示旧数量。

## 2026-09-29 首页固定文案双语

- [x] 首页支持中文 / English 切换，默认中文，记住选择；存储不可用时仍可切换。
- [x] 仅切换首页固定界面文案与操作提示；路线、公司、知识节点名称、摘要、社区和统计数字仍由原数据提供。
- [x] 保留当前页面、搜索词及路线展开状态；浮动章节导航随标题切换；异步 UI 局部更新，不触碰图谱节点。
- [x] 首页语言脚本纳入离线外壳缓存。



## 2026-10-06 公司路线成立时间排序

- [x] 公司路线数据补充成立年份、核查来源与口径说明，按年份从早到晚排列；同年条目顺序不代表精确月份先后。
- [x] 首页入口与公司子页切换栏、上一家 / 下一家共用相同顺序；折叠态仍展示前四家。
- [x] DeepMind / 1X 沿用前身创立年份，蚂蚁灵波采用公司主体注册年份；亮源新创采用官方 2024 年底口径。
- [x] 定向校验覆盖成立年份升序、来源字段、首页数据同序、折叠数量与既有技术节点日期顺序。
- [ ] 全库本地 preflight：当前环境无法通过 Git 克隆完整仓库，源文件验证副本缺少导出脚本；完整门禁以本 PR 的 GitHub Actions 为准。

## 2026-11-14 首页路线卡片扩容（#3488）

- [x] 「更多路线」与「公司 / 实验室路线」上下通栏排列；桌面按钮四列、平板与手机两列，长中文名与英文副标题允许换行。
- [x] 桌面预览 8 个、窄屏（≤860px）保持 4 个：纵深路线展示最新里程碑，公司 / 实验室展示成立年份最早的条目；不足预览数量时全部展示并隐藏展开按钮。跨断点同步数量并保留展开状态。
- [x] 公司 / 实验室切换按钮沿用原有尺寸、内边距与样式。
- [x] 保留展开态限高与内部滚动，收起时重置列表滚动位置；标签切换沿用卡片高度动画并保留各面板展开状态，支持方向键及 Home / End 切换。
- [x] 实验室展开 / 收起提示同步支持中文与 English；自动回归覆盖预览、排序、短列表、超过 8 个实验室、标签切换和语言切换。
- [x] Chrome DevTools MCP + Chromium 检查桌面 / 窄屏、深浅主题及中英文；验证 8 / 4 个预览、长名称不溢出、展开后末项可达、收起后预览完整。

## 2026-11-17 公司路线与浮窗知识标签

- [x] 公司 / 实验室技术节点卡片复用图谱健康度和主、次社区标签。
- [x] 全站知识链接预览按路径查共享图谱元数据；浮窗使用与详情页相同的所属路线命中规则，支持多条路线。
- [x] 元数据加载失败保留路线时间线与原文入口；异步浮窗刷新仅作用于仍在悬停的链接。

- [x] 浮窗中的社区 / 路线标签仅显示中文，去除中英文括号中的英文名称；保留社区和路线跳转。

## 2026-11-17 浮窗与机构路线更新时间

- [x] 全站知识节点浮窗增加更新时间标签，与详情页共用 frontmatter updated / 路线页 Git 最近提交日口径；缺失日期不编造。
- [x] 所有公司 / 实验室技术节点卡片显示更新时间与全部匹配的所属路线，标签仅显示中文并保留图谱跳转。
- [x] 图谱导出携带 updated，首页与详情迷你图通过共享索引获取，无需重复下载目录。

## 2026-11-18 移动端筛选计数徽章

- [x] 筛选按钮改为显式 Flex 排版并移除原生按钮外观与 `&nbsp;` 间隔；计数徽章保持完整尺寸，不随按钮压缩，超出按钮边界的绘制被裁切。
- [x] 零计数统一通过 `hidden` 隐藏并清空文字，避免蓝色徽章背景或旧计数残留。
- [x] Chrome DevTools MCP 检查图谱页与控制台；Chromium / WebKit 验证 320、375、393、430、590、768、1280px，覆盖深浅主题、筛选开关、筛选计数与反复搜索 / 清空，截图保存于 `.cursor-artifacts/screenshots/`。WebKit 为 Linux 测试引擎，未做 iPhone 真机复测。

## 2026-11-19 右下角只读 AI 知识库问答（Issue #3908）

- [x] 方案设计与官方文档复核：完成 [`docs/plans/2026-11-19-readonly-ai-chat-plan.md`](../plans/2026-11-19-readonly-ai-chat-plan.md)，核对 Cloudflare Workers Free 10 ms CPU / 10,000 Neurons/日硬停止、2026-11-20 模型弃用清单及 Phase 2 WebGPU 端侧模型评估。
- [x] 右下角统一浮动控件栈：重构 `docs/main.js` 与 `docs/style.css` 为 `.fab-stack-right`（复用 `--fab-lift` 页脚避让与装订线补偿）：页顶单按钮直接打开问答；滚动后合并为带阅读进度环的单按钮 `#fabMainToggle`，点击直接向左展开为「左 `#backToTop` + 右 `#kbChatToggle`」两枚横向排布按钮（点空白处或 Esc 收拢，问答展开时面板置于按钮行上方）；`graph.html` 与 `references.html` 保持不注入，未展开前零额外脚本/索引请求。
- [x] 读者向轻量前端问答与安全渲染：新增按需加载的 `docs/kb-chat.js`，精简读者向标题与提示文案（如「知识问答 / 站内检索 / 基于站内文档回答」），支持中英双语、本地 `search-index-lite.json` + `exports/page-content/<sha256>.json` 段落检索摘要、`detail.html?id=...` / `roadmap.html?id=...` 跳转溯源，以及云端不可用/限额时自动无缝降级；全程 `createElement` + `textContent` 防 XSS 并为带页脚页面补充兼容 CSP `<meta>`。
- [x] Workers Free 网关与回归验证：新增零密钥 `workers/kb-chat/`（Burst/Minute 边缘限速 + Isolate 并发锁 + Turnstile `siteverify` + 公共缓存 + 无工具 `env.AI.run`）及 `tests/kb-chat-worker.test.cjs`、`tests/kb-chat-ui.test.cjs`、`scripts/verify_kb_chat_limits.py`。
- [ ] 线上 Cloudflare 部署与超额实测：合入后需站长本机运行 `wrangler secret put TURNSTILE_SECRET_KEY` 与 `wrangler deploy`，回填公开 Worker URL / Turnstile Site Key，并使用 `scripts/verify_kb_chat_limits.py` 完成线上 429 与日额度硬停止实测。

## 2026-11-21 全站首屏与交互性能优化（移动端 + PC 端）

- [x] 构建与导出管线瘦身：新增预裁剪首页子图 `exports/mini-graph.json`（50 节点 / 258 边，约 9.53 KB gz）、在 `home-stats.json` 下发完整 `communities` 列表供首页社区下拉直接使用、`precompute_graph_layout.cjs` 内置零分配二维空间哈希去重叠并标记 `layout_resolved: true`；`docs/sw.js` 将 `exports/mini-graph.json` 纳入 `OPTIONAL_ASSETS`（不改版本号）。
- [x] `index.html` 与共用数据链路优化：`docs/mini-graph.js` 优先消费 `exports/mini-graph.json`；`RNLinkGraph.ensure()` 仅拉取 `link-graph.json` 拓扑，摘要改为按需 `ensureSummaries()`；`requestPageJson` 恢复默认 HTTP 缓存并仅在目录刷新时 `no-cache`；`company-roadmap.js` 并行拉取并在元数据到达前先渲染时间线正文、`kb-chat.js` 复用 `RNSearchIndexLite` 并缓存预处理文档；`change-log.html` 长日列表按需增量插入 DOM、`roadmap.html` 阶段树懒挂载阶段面板并延迟构造总览模态内容。
- [x] 图谱页与 3D 地形响应优化：`graph.html` 命中 `layout_resolved` 时跳过首屏力模拟预热与去重叠；用模板 `cloneNode` + `DocumentFragment` + 事件委托替代 8,272 节点逐个绑定；2D 节点 `<text>` 按可见节点单节点懒挂载；聚焦/悬停采用 O(deg) CSS 类与 `incidentEdges2D` 邻接边索引，侧栏改用 GPU `transform` 位移，缓存 `--app-vh` / 壳层尺寸与 rAF 节流 `moveTooltip`、防抖搜索（避开 IME 组字）；`graph-perspective.js` 采用零分配 3D 空间哈希去重叠、材质颜色缓存、O(deg) 悬停拾取与边绘制、rAF 合并拾取与缓存容器 `getBoundingClientRect()`。
- [x] 首屏渲染与 CSS 合成：`star-history.html` 将 4.56 MB `vendor/plotly.min.js` 移出阻塞 `<head>` 改为 `preload` + `ensurePlotly()` 按需加载，`wiki-activity.json` 延迟至切到节点视图时获取；全站 HTML 首屏关键 JSON 补齐 `preload` 且 `#sponsor-js` 统一 `defer`；`style.css` 收敛呼吸圆点为纯 `opacity` 动画、移动端降低 `.site-header` `backdrop-filter` 模糊半径、对离线重列表容器启用 `content-visibility: auto`。
- [x] 实测（headless Chrome，gzip 本地服务，冷缓存上下文；移动端为 390×844 触屏 + 4× CPU 节流）：
  - `index.html`：传输 1,750.5 → 345.2 KB gz（-80.3%）；首屏就绪 PC 3,719 → 2,287 ms、移动 4,455 → 2,746 ms（另一轮 2,063 ms），首页不请求 `link-graph.json`。
  - `graph.html`：首屏就绪 PC 6,689 → 2,488 ms（2.69×）、移动 19,013 → 10,714 ms（8,203 ms 批次），DOM 36,880 → 28,606；简化聚焦选择器后高连接度节点（`sim2real`）点击至侧栏首帧实测 313.8 ms（rAF 327.4 ms）。
  - `star-history.html`：FCP PC 1,856 → 220 ms（8.4×）、移动 5,904 → 680 ms（8.7×）；默认星标视图传输 2,237.8 → 1,500.7 KB gz（零 `wiki-activity.json` 请求）。
  - `change-log.html`：初始 DOM 23,704 → 4,360（-81.6%）；`company.html` / `hubs.html` / `detail.html` / `roadmap.html` 均同步提速，全 16 组测例控制台零报错、零未命中预加载警告。

## 2026-11-22 增长趋势「每日节点数」维护口径切换

- [x] `docs/star-history.html` 在 `view=nodes-daily` 视图下参考 `change-log.html` 增加「新增节点 / 显示维护节点」切换按钮（`#trend-activity`）及 `默认仅计新增 · 切换后含维护总量` 提示；默认保持仅新增口径（与 `节点数趋势` 共用首次加入日去重缓存），切至「显示维护节点」后按日去重汇总 `added + maintained` 并同步更新 URL（`&maintained=1`）、状态栏、纵轴标题与统一悬停提示（不重复请求 `wiki-activity.json`）。
- [x] 在 `tests/trend-community-nodes.test.cjs` 补充单日去重统计、`nodes` 累计视图隔离、按钮点击切换与 `?view=nodes-daily&maintained=1` 深链启动回归测试。

## 2026-11-22 页面元信息类型徽章

- [x] 详情页「页面信息」与学习路线页「路线元信息」在「更新时间」之后、「所属社区」之前显示双语页面类型徽章，沿用图谱节点类型配色。
- [x] 复用站点目录中的路径和类型字段识别知识页细分类、参考页及技术节点。图谱数据加载失败时仍可显示页面类型。
- [x] 前端回归测试覆盖各类详情页、路线页、旧目录数据和找不到页面的情况。

## 2026-11-22 详情页关联知识图谱交互

- [x] 关联图谱高度从 180px 调整为 280–360px。2D 下可拖动节点并实时避让相邻节点，触屏从空白处滑动仍可滚动页面。
- [x] 添加 2D / 3D 切换。首次打开 3D 时加载站内地形渲染器，支持旋转和拖动节点。切回 2D 时保留节点位置并重新处理重叠。
- [x] 详情页和首页预览共用 3D 地形高度，常规模式为 32、轻量模式为 29、减弱动效模式为 28。
- [x] 回归测试覆盖 3D 按需加载、加载失败后重试，以及切回 2D 的节点避让。

## 2026-11-22 3D 浮窗左上角闪现与详情页关联图谱 2D 拖拽回弹修复

- [x] 修复图谱页 `graph.html`（3D 地形 / 3D 立体 / 2D）、首页 `mini-graph.js` 与全站 `main.js` `setupGraphHoverTooltip` 悬停浮窗先移除 `.hidden` 或清空 `left`/`top` 再在下一帧定位导致的左上角闪现问题：统一在写入合法 `left`/`top`（且无坐标不显隐、同节点移动不清空重建）之后再取消隐藏；同步修正 `graph-3d.js` `lastPointer` 初值 `(0, 0)` 兜底与 `graph-perspective.js` 冗余空悬停及拖拽视角时清除悬停态。
- [x] 修复 `detail.html`「关联知识图谱」2D 模式节点拖拽后静止不回弹问题（`docs/main.js` `renderDetailMiniMap`）：接入对齐 `graph.html` 2D 的粘滞阻尼与向心回复力（`velocityDecay(0.54)` / `alphaDecay(0.04)` / `alphaMin(0.005)` / `forceX`/`forceY`），拖拽时以 `sim.alphaTarget(0.2).restart()` 联动牵引，松手释放 `fx`/`fy` 平滑回弹。
- [x] 新增前端回归测试 `tests/tooltip-position-and-detail-rebound.test.cjs`，并通过 headless Chrome 实测验证零左上角闪现与 2D 拖拽回弹。

## 2026-11-28 Modern Web Guidance Tier S 落地（Issue #4311）

- [x] 对照 [`GoogleChrome/modern-web-guidance`](https://github.com/GoogleChrome/modern-web-guidance)（全量 206 篇指南 + `legacy-scan`）输出按 ROI 排序的全站可优化项清单，已归档至 [`modern-web-guidance-optimization-v1.md`](modern-web-guidance-optimization-v1.md)（Issue [#4311](https://github.com/ImChong/Robotics_Notebooks/issues/4311)）。
- [x] 落地全部 **Tier S（#1–#7）**：IME 组字回车防误提交/误跳转（`kb-chat.js` / `main.js`）、`sponsor.js` 改为 `async fetchpriority="low"` 防阻塞 `defer` 队列、非图谱页底部静态脚本 `defer` 与 `fetchpriority`/`priority: 'low'` 调度、MPA Speculation Rules 悬停预取、屏下重区块 `content-visibility: auto`、Mermaid/Plotly CDN SRI + 全站 `Referrer-Policy`、`.kb-chat-input` `field-sizing: content` 自动增高，以及与主题切换圆形动画隔离的 `@view-transition` 跨文档视图过渡。

## 2026-11-30 赞助弹窗旧缓存样式错配首屏误弹修复

- [x] 修复 PR #4392（`#10` 原生 `<dialog>` 迁移）上线后，回访用户在 Service Worker 命中旧缓存 `style.css` + 网络拉取最新 `sponsor.js` 时首屏左上角弹出无二维码赞助窗的问题：`docs/sponsor.js` 改为点击 `#sponsorToggle` 时懒挂载 `<dialog>`、显隐同步 `dialog.hidden`（含 `getAnimations()` 离场过渡完成再隐藏）、`!('closedBy' in dialog)` 使用 `pointerdown`/`pointerup` 矩形边界判定、并在挂载后派发 `rn:i18n-refresh` 通知 `docs/home-i18n.js` 翻译；同步加固 `docs/main.js` 中 `#mermaidLightbox` 与 `#roadmap-ltree-map` 的 `hidden` 状态同步；将 `docs/sw.js` 中 `sponsor.js` 与 `style.css` 对齐为 stale-while-revalidate 缓存策略（保留 `CACHE_NAME` 不变）；新增 `tests/sponsor-dialog-startup.test.cjs` 与更新 `tests/cache-isolation.test.cjs`，并通过 headless Chrome（含旧 `style.css` 错配复现）验证。

## 2026-12-01 图谱页移动端 2D 社区标签布局与首屏取景优化

- [x] 修复移动端 `docs/graph.html` 2D 视图下社区胶囊标签仅沿纵轴无界堆叠导致挤成一条长竖列、飘出点云并遮挡底部提示条的问题：`docs/graph-page.js` 新增 `layoutCommunityLabels2D(items, opts)`，结合视口紧凑度按社区规模保留字号层级、以椭圆多环外扩搜索双向避让（含长宽比惩罚防止纵向拉长）、将总览阶段标签约束在点云包络与视口内并随缩放自动释放次级社区标签（选中社区始终保留）；同步在 `runStabilizedLayout2D` 触屏默认连接数 Top N 首屏及窄屏缩放/滑块回调中优先调用 `fitToVisibleNodes`，并在视口尺寸变化时重算 2D 社区标签位置。新增 `tests/graph-2d-community-labels.test.cjs`，并通过 headless Chrome 验证 390×844 / 375×667 移动端深浅色（默认 Top-500 17/20 标签、全图 11/20、放大 20/20，零重叠、零溢出）与 1440×900 桌面端（20/20 标签、零重叠）。

## 2026-12-02 英文版顶栏窄屏防重叠修复

- [x] 修复英文版（`html[lang="en"]`）默认 Tech 样式顶栏在窄桌面视口（`1321px–1400px`）下 `.main-nav` 末项 `Discovery` 与 `.header-right` 首个 `GitHub` 链接重叠（原实测 `1321px` 重叠 `-75px`、`1360px` 重叠 `-36px`、`1390px` 重叠 `-6px`）及放大根字号场景下固定断点无法保护的问题：
  - 统一精简英文主导航首项为 `Gateways`（`docs/home-i18n.js` 与 `docs/discovery.js`），与 `01 / GATEWAYS`、`Explore Gateways` 及中文版两字导航对齐；
  - `docs/style.css` 新增 `@media (max-width: 1420px)` 英文紧凑档（隐藏 `.kbd-hint`、收紧 `.header-start` 与 `.main-nav a` 间距及字号），并在 `@media (max-width: 1320px)` 补齐 `.site-title` 省略号截断，同时支持 `.site-header.is-nav-collapsed` / `.is-nav-measuring` 与抽屉联动；
  - `docs/main.js` 的 `setupMobileNavSheet()` 接入基于 `ResizeObserver(.header-inner)` 与 `MutationObserver`（`lang`/`data-ui`/异步 `#sponsorToggle`/导航文本）的内联行溢出与碰撞兜底守卫（`MIN_NAV_GAP = 12`），在窄宽或放大字号（如 `18px`）导致导航无法容纳时自动折叠为汉堡菜单并在回宽后关闭已开抽屉；
  - 新增 `tests/en-header-narrow-layout.test.cjs` 并同步 `tests/discovery-page.test.cjs`；通过 `npm run lint:js`、`npm run test:frontend`（301/301）及 headless Chrome 覆盖 `360px–1500px`（`index.html` 与 `discovery.html` 中英双语 × Tech/Classic 零重叠、`Discovery`→`GitHub` 间距 `58px–168px`）及 `18px` 根字号自动折叠验证。

## 2026-12-05 路线章节收起留白（WebKit `<details>` + `content-visibility: auto`）修复与全站折叠排查

- [x] **根因定位（WebKit 2.50.4 / Safari 26 同代引擎实测复现）**：`docs/style.css` 原在 `.roadmap-major-section:not([open])` 上设置 `content-visibility: auto; contain-intrinsic-size: auto 56px;`。原生 `<details>` 的折叠内容（`::details-content`）在关闭态已由浏览器 UA 默认以 `content-visibility: hidden` 跳过绘制；再对 `<details>` 自身在 `:not([open])` 切换 `content-visibility: auto`，在 WebKit 引擎下会导致章节展开后（如「这条路径怎么用」`1754px`）再次收起时，内容不再绘制但 `<details>` 盒子高度仍停留在展开前高度（`1754px` 而非 `47px`），在界面上表现为大块空黑占位并把后续阶段挤出视口，同时使「↑ 收起本章」滚动定位偏移。
- [x] **修复与全站排查**：
  - 移除 `docs/style.css` 中 `.roadmap-major-section:not([open])` 的 `content-visibility: auto` 与 `contain-intrinsic-size` 规则；
  - 全局排查全站 12 个页面全部 `content-visibility`、`contain-intrinsic-size`、`<details>` 与自定义折叠组件：将 `.home-hub-row`（`<=860px`）、`.updates-day-list`、`.co-node-card` 3 处双值 `contain-intrinsic-size: auto <height>` 统一为 `auto none auto <height>`，避免离线状态约束行内宽度；
  - 修复 `docs/main.js` 目录与 hash 跳转：`scrollToDetailHashTarget` 改用 `expandAncestorDetails(target)` 以覆盖嵌套 `<details>`（如 `selftest-answers`），`bindDetailTocEntryNavigation` 为 `.toc-entry[data-href]` 与同 hash `<a href="#...">` 再次点击补充祖先 `<details>` 展开与平滑定位；
  - 新增 `tests/roadmap-collapse-layout.test.cjs`（禁止 `<details>` 及其派生物使用 `content-visibility: auto`、约束全站 `contain-intrinsic-size` 格式、JSDOM 验证目录/hash 展开与同 hash 重击），并更新 `docs/checklists/modern-web-guidance-optimization-v1.md`。
- [x] **验证**：WebKit 2.50.4 实测 `roadmap.html` 章节点击 `<summary>` 与「↑ 收起本章」均可立即回缩至 `47px`（`1900px -> 47px` / `1849px -> 47px`），全站 `change-log.html`、`graph.html`、`index.html`、`hubs.html`、`discovery.html` 与 `detail.html` 折叠/展开在 WebKit 2.50.4 与 headless Chrome 均表现正常；通过 `npm run lint:js`、`npm run test:frontend`、`pytest` 与 `make ci-preflight`。




## 2026-12-10 详情页表格列错位

- [x] 共享 Markdown 表格解析区分货币与闭合公式，保留公式/代码/转义竖线，不吞掉后续列。
- [x] 校对全库带首尾竖线的表格行，修复手写列数、转义和换行；保留已记录的数据与链接。
- [x] 增加两张实际技术地图及价格、公式和不完整分隔符回归测试。

## 2026-12-11 公司与实验室技术路线页顶部搜索框

- [x] 在 `docs/company-roadmap.js` 顶部切换栏加入 `<search class="co-search">`（配 `.visually-hidden` 的 `<label for="coOrgSearch">` 与 `#coOrgSearchEmpty[role="status"]`），在 `company.html` 与 `lab.html` 均支持按机构名、英文 `key`、节点 `title` / `track` 进行多词 AND 实时过滤，并与阅读视角按钮（`.co-lens-filter`）联动；支持 `Escape` 清空及防 IME 误触发的 `Enter`（拦截 `event.isComposing || event.keyCode === 229`）直达首个匹配机构，加载完成后移除根容器 `aria-live`。
- [x] 复用并扩展 `docs/style.css` 的 `.home-card-search` 控件体系与 `.co-controls` / `.co-search` 布局规则（含移动端与粗指针设备 `1rem` 防缩放字号、高对比度 `:focus-visible` 轮廓）。
- [x] 新增 `tests/company-roadmap-search.test.cjs` 覆盖 `companyRoadmapPage` 与 `labRoadmapPage` 的语义标记、实时多词筛选、视角协同、IME 安全回车与 `Escape` 重置。

## 2026-12-11 公司与实验室地铁演进图固定标签列层叠修复

- [x] 修复 `docs/style.css` 中横向滚动并悬停/聚焦触发血缘追踪（`.co-subway-wrap.is-tracing .co-subway-node.is-path` 原 `z-index: 4` 与左侧固定标签列 `.co-subway-lane-head` 同级且文档序靠后）导致高亮节点压住标签列的问题：将 `.co-subway-node.is-path` 调整为 `z-index: 3`，严格保持 `edges (1) < node (2) < is-path (3) < lane-head (4) < corner (5)`；为 `.co-subway-wrap` 补充 `isolation: isolate`，`.co-subway-corner` / `.co-subway-lane-head` 改用逻辑属性 `inset-inline-start: 0`，`.co-subway-scroll` 补充 `scroll-padding-inline-start: var(--co-lane-w, 154px)` 避让键盘焦点滚入。
- [x] 在 `tests/company-subway-roadmap.test.cjs` 增加 CSS 层叠顺序与粘性布局回归测试。

## 2026-12-13 移动端纵深路线图节点点击浮窗修复

- [x] **根因定位（`docs/main.js`）**：
  - `renderRoadmapLearningTree` 对 Stage 1..N（及主路线后续阶段）与全局总览 `<dialog id="roadmap-ltree-map">` 节点采用按需懒挂载，节点未带 `.detail-inline-link` / `data-wiki-id`，而 `bindKnowledgeMapTapPreview` 仅绑定了首屏 `a.detail-inline-link`；
  - `embedDepthRoadmapStageNodes` 与 `embedRoadmapStagesIntoMarkdownBody` 在 `#roadmapContent` 中生成的 `.roadmap-stage-kmap` 阶段小树未纳入 `bindKnowledgeMapTapPreview` 监听；
  - `openMap()` 将 `#detail-inline-link-tooltip` 迁入 `#roadmap-ltree-map` 后，`mapEl` 点击监听未排除浮窗内部点击导致误关；
  - `setupGraphHoverTooltip` 仅在初始化时静态读取 `(hover: none) and (pointer: coarse)`，缺少对 `(hover: none)` / `(pointer: coarse)` 单条件设备与 `touchstart` 的兜底，也未支持 `Escape` 关闭与切阶段关闭旧浮窗。
- [x] **修复与回归测试**：
  - `docs/main.js`：`roadmapLtreeNodeHtml` 直接输出 `data-wiki-id`；`bindKnowledgeMapTapPreview` 覆盖 `#roadmapKnowledgeMapTree`、`#roadmap-ltree-map` 与 `#roadmapContent` 内的 `a.roadmap-ltree-node`（正文普通链接保持直接跳转），支持 `resolveInlineLinkPage` 解析与 `ensureLinkGraphData` 异步补全徽标；`renderRoadmapLearningTree` 与 `renderRoadmapStageTrees` 在触屏点按时点亮树链并在浮窗收起（`rn-inline-tooltip-dismissed`）/ 切换阶段时同步清除高亮，`mapEl` 忽略浮窗内部点击；`setupGraphHoverTooltip` 动态判断触屏/粗指针、支持 `Escape` 关闭并补充底部安全区适配；
  - `docs/style.css`：将全局总览触屏提示媒体查询放宽至 `@media (hover: none), (pointer: coarse)`，并将 `.graph-hover-tooltip` 最大宽度设为 `min(280px, calc(100vw - 32px))`；
  - 新增 `tests/roadmap-mobile-node-tooltip.test.cjs` 覆盖 `coarse+no-hover`、`coarse-only`、混合触屏与桌面端鼠标/键盘交互。
- [x] **验证**：`npx eslint docs/main.js tests/roadmap-mobile-node-tooltip.test.cjs`（0 error / 0 warning）、`npm run test:frontend`（328/328 通过）、`python3 -m unittest tests/test_roadmap_page.py`（11/11 通过），并通过 headless Chrome（`390×844` 触屏模拟）实测 `roadmap.html?id=roadmap-depth-vla`（Stage 0、懒挂载 Stage 1、全局总览弹窗、正文内嵌 Stage 1 小树、`.tt-link` 二次点击跳转）与 `roadmap-motion-control` 末尾懒挂载阶段均稳定弹出浮窗、不直接跳转。
