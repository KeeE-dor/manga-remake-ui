# Manga Remake Desktop UI Design System (`v1.1.0` Parity)

> 本设计规范为 `manga-remake-py`（PyQt6 桌面端）的权威视觉与交互契约，严格对标原 Rust 版 `manga-remake-ui v1.1.0`（`manga-remake-rs/crates/manga-gui`）。

---

## 1. Atmosphere & Identity

- **定位**：安静、克制、高密度的漫画精校工作台（Quiet, restrained, high-density manga proofreading & remake workbench）。
- **视觉哲学**：画面本身（底图、汉化顶图、重嵌成图与蒙版叠加）是唯一的高饱和视觉主角；UI 壳层保持低干扰、低对比度噪声，避免装饰性渐变、玻璃拟态或高饱和霓虹色污染审图判断。
- **色彩层级**：纯中性灰阶表面层级（Dark `#0f0f10` → `#171719` → `#222225`；Light `#f5f5f7` → `#ffffff` → `#efeff1`）+ 单一强调蓝 `#3b82f6`（支持 `blue`/`iris`/`sky`/`jade` 预设）+ 低饱和语义状态胶囊（`heat_high` / `heat_mid` / `heat_low`）。
- **信息密度**：面向桌面端批量审图与逐像素蒙版精修，单屏同时承载 176px 导航栏、双栏缩略图比对流、实时画笔参数条与 256px 页面队列，所有可变数值槽位使用等宽字体与固定宽度，杜绝操作抖动。

---

## 2. Color

### 2.1 Theme Tokens（Dark / Light）

精确对应 `manga-remake-rs/crates/manga-gui/src/ui/theme.rs` 及桌面浮层语义补充：

| Token | Role | Dark | Light |
| :--- | :--- | :--- | :--- |
| `bg_chrome` | 侧栏、底栏、工具栏、滚动条轨道底色 | `#0f0f10` | `#f5f5f7` |
| `bg_app` | 主内容工作区背景 | `#0f0f10` | `#f5f5f7` |
| `bg_panel` | 一级面板、表头、表单输入底色 | `#171719` | `#ffffff` |
| `bg_card` | 卡片、抽屉、设置分组容器底色 | `#171719` | `#ffffff` |
| `bg_hover` | 悬浮态、选中态、次级按钮、关闭态开关底 | `#222225` | `#efeff1` |
| `bg_input` | 缩略图槽位、输入框底色 | `#222225` | `#efeff1` |
| `border` | 卡片、分割线、边框基准线（1px） | `#242428` | `#e5e7eb` |
| `border_row` | 列表行内分割线（1px） | `#242428` | `#e5e7eb` |
| `checkbox_bg` | 多选框未选中填充 | `#222228` | `#f4f4f6` |
| `checkbox_border` | 多选框/快捷键框默认描边 | `#71717a` | `#6b7280` |
| `checkbox_border_hover` | 多选框/快捷键框悬浮描边 | `#a1a1aa` | `#374151` |
| `text_main` | 主标题、正文、激活输入文字 | `#fafafa` | `#111827` |
| `text_muted` | 副标题、控件说明、未激活导航 | `#a1a1aa` | `#4b5563` |
| `text_subtle` | 序号、占位符、次级辅助提示、禁用文字 | `#71717a` | `#8e95a2` |
| `accent` | 激活开关、滑块填充、选中指示 | `#3b82f6` | `#3b82f6` |
| `accent_hover` | 主操作按钮悬浮/按压态 | `#2563eb` | `#2563eb` |
| `accent_text` | `accent` 实心按钮/胶囊上文字 | `#ffffff` | `#ffffff` |
| `accent_text_fg` | 透明底激活态前景文字（侧栏当前项、状态标签） | `#60a5fa` | `#2563eb` |
| `danger` | 终止/暂停/危险确认实心按钮 | `#dc2626` | `#dc2626` |
| `danger_hover` | 危险按钮悬浮/按压态 | `#b91c1c` | `#b91c1c` |
| `danger_text` | 危险按钮文字 | `#ffffff` | `#ffffff` |
| `heat_high_bg` | 高相似度 / 已锁定 / 已保存 / 成功胶囊底 | `#162922` | `#dcfce7` |
| `heat_high_text` | 高相似度 / 已锁定 / 已保存 / 成功胶囊字 | `#6ee7b7` | `#146c36` |
| `heat_mid_bg` | 需复核 / 未保存 / 排队中 / 重嵌中胶囊底 | `#2b2316` | `#fef3c7` |
| `heat_mid_text` | 需复核 / 未保存 / 排队中 / 重嵌中胶囊字 | `#fcd34d` | `#9a4508` |
| `heat_low_bg` | 低相似度 / 未匹配 / 失败 / 已排除胶囊底 | `#2c1a1d` | `#fee2e2` |
| `heat_low_text` | 低相似度 / 未匹配 / 失败 / 已排除胶囊字 | `#fda4af` | `#b91c1c` |
| `mask_overlay` | 画布红色蒙版半透明叠加层 | `rgba(239,68,68,115)` | `rgba(239,68,68,115)` |
| `tooltip_bg` | 悬浮 Tooltip 背景（全主题固定深色高对比） | `#18181b` | `#18181b` |
| `tooltip_border` | 悬浮 Tooltip 描边 | `#3f3f46` | `#3f3f46` |
| `tooltip_text` | 悬浮 Tooltip 文字 | `#f4f4f5` | `#f4f4f5` |

### 2.2 Accent Presets

在保持白字 `#ffffff` 可读性的前提下，支持 4 组强调色预设：

| Preset | Dark `(accent, accent_hover, accent_text_fg)` | Light `(accent, accent_hover, accent_text_fg)` |
| :--- | :--- | :--- |
| `blue`（默认） | `(#3b82f6, #2563eb, #60a5fa)` | `(#3b82f6, #2563eb, #2563eb)` |
| `iris` | `(#8b5cf6, #6d28d9, #a78bfa)` | `(#7c3aed, #6d28d9, #6d28d9)` |
| `sky` | `(#0284c7, #0369a1, #38bdf8)` | `(#0284c7, #0369a1, #0369a1)` |
| `jade` | `(#059669, #047857, #34d399)` | `(#059669, #047857, #047857)` |

---

## 3. Typography

### 3.1 Font Stacks

- `UI_FONT`: `'Microsoft YaHei UI', 'PingFang SC', 'Noto Sans CJK SC', sans-serif`
- `MONO_FONT`: `'Consolas', 'Menlo', 'DejaVu Sans Mono', monospace`

### 3.2 Type Scale & Zoom Scaling

以 `zoom`（默认 `1.0`，支持 `1.0` / `1.25` / `1.5` / `1.75` / `2.0`）按比例缩放并设置最小可读下限：

- `f_xl = max(18, round(20 * zoom))` — `20px` Bold：视图主标题（如「重嵌」）。
- `f_sm = max(13, round(14 * zoom))` — `14px` Semibold / Medium：设置子标签（`SubTabBar`）、弹窗标题、设置项标题（`SettingRow`）、编辑工具栏文件名与尺寸标题。
- `f_xs = max(11, round(12 * zoom))` — `12px` Regular / Semibold：正文、按钮、状态胶囊（`StatusPill`）、表头、底栏状态文本、等宽数值读数（`MONO_FONT`）。

---

## 4. Spacing & Layout

### 4.1 Spacing Grid & Core Dimensions

- **基础网格**：`4px` 步进（`4, 8, 12, 16, 20, 24px`）。
- **AppShell 尺寸**：
  - 左侧导航栏（Sidebar）：固定宽度 `176px`，内边距 `16px`，导航项高度 `36px`，项间距 `8px`（步距 `44px`）。
  - 底部状态栏（StatusBar）：固定高度 `32px`，水平内边距 `16px`，包含细进度条（高 `4px`、圆角 `2px`）与紧凑状态文本。
- **RemakeView 尺寸**：
  - 外层边距 `16px`，主表格区与右侧候选抽屉间距 `16px`。
  - 工具栏（ToolsBar）固定高 `40px`，表头（TableHeader）固定高 `36px`。
  - 行缩略图高度：标准 `160px` / 大图 `280px`（行总高 `thumb_h + 54px`）。
  - 居中状态列宽 `136px`，序号+勾选框列宽 `64px`，操作列宽 `112px`。
  - 右侧候选抽屉（CandidateDrawer）：展开时固定宽 `320px`，卡片高 `160px`（缩略图框高 `108px`）。
- **EditorView 尺寸**：
  - 外层内边距 `12px`，容器圆角 `12px` + `1px` `border`。
  - 右侧页面队列（EditorQueue）：固定宽 `256px`，队列项高 `88px`，内嵌缩略图 `56x74px`。
- **SettingsView 尺寸**：
  - 外层内边距 `20px`，标签栏与滚动体间距 `18px`。
  - 子标签宽 `88px`、间距 `12px`、底部留白 `10px`。
  - 分组卡片间距 `20px`，卡片内行距 `18px x 12px`。

### 4.2 Exact Layout Declarations & Scroll Ownership

1. **AppShell**
   `Layout: VBox [ HBox( Sidebar(176px fixed) | MainStack(flex-1, overflow:hidden) ) | StatusBar(32px fixed) ]`
   - 滚动所有权：壳层本身禁止全局滚动；仅子视图内指定列表/表单容器拥有垂直滚动权。
2. **RemakeView**
   `Layout: HBox(p-16px, gap-16px) [ VBox(flex-1, gap-12px)[ HeaderRow | TableCard(flex-1, rounded-14px)[ ToolsBar(40px) | TableHeader(36px) | MatchList(flex-1, owns vertical scroll) ] ] | CandidateDrawer(320px fixed when open, rounded-14px, CandidateList owns vertical scroll) ]`
   - 滚动所有权：`MatchList` 独占左表纵向滚动；`CandidateDrawer` 内部列表独占候选纵向滚动，Header/ToolsBar/TableHeader 固定吸顶。
3. **EditorView**
   `Layout: VBox(rounded-12px, border-1) [ EditorToolbar(top fixed, 2 rows) | HBox(flex-1, overflow:hidden)[ CanvasStage(flex-1, pan/zoom viewport, no scrollbars) | EditorQueue(256px fixed, QueueList owns vertical scroll) ] ]`
   - 滚动所有权：`CanvasStage` 通过平移/缩放交互而不出现原生滚动条；`QueueList` 独占右侧页面队列纵向滚动。
4. **SettingsView**
   `Layout: VBox(p-20px, gap-18px) [ SubTabBar(top fixed) | ScrollBody(flex-1, owns vertical scroll)[ SettingGroup(gap-8px) -> SettingCard(rounded-12px) -> SettingRow(18x12px) ] ]`
   - 滚动所有权：`SubTabBar` 固定吸顶；`ScrollBody` 独占设置页纵向滚动，底部留 `96px` 呼吸缓冲。

---

## 5. Components

所有基础原语实现 `apply_palette(palette: Palette)` 接口，支持运行时无重启深浅色与强调色切换：

| Component | Geometry & Anatomy | States |
| :--- | :--- | :--- |
| **`ToggleSwitch`** | `40x22px` 胶囊轨道（圆角 `11px`），内嵌 `18x18px` 纯白圆钮（`2px` 内距） | Unchecked（`bg_hover` + `1px border` 轨道，左对齐）/ Checked（`accent` 轨道，右对齐）/ Hover（边框高亮）/ Disabled（降低透明度） |
| **`StepperControl`** | 圆角 `8px` `bg_panel` + `1px border` 外框；可选左侧 `text_muted` 标签 + `−` 按钮 + 等宽数字区 + `+` 按钮 | Default / Hover（按钮 `bg_hover`）/ Focus（`border: accent`）/ Disabled（`text_subtle`，禁止点击） |
| **`BrushSlider`** | 标签 + `−` 按钮 + 自绘 `SliderTrack`（`6px` 轨、左 `accent` 填充、右 `bg_hover`、`12x12` 白钮 + `2px accent` 边） + `+` 按钮 + 固定宽 `MONO_FONT` 读数 | Enabled / Hover / Dragging / Disabled（整体不透明度 `0.45`，如非成图层禁用不透明度滑块） |
| **`StatusPill`** | 圆角 `6px`（小标签 `4px`），内边距 `2px 8px`，`12px` Semibold（数值型使用 `MONO_FONT`） | `high`（绿）/ `mid`（琥珀）/ `low`（红）/ `accent`（蓝）/ `neutral`（中性面板灰） |
| **`FolderCard`** | 侧栏底部卡片，圆角 `8px`，`bg_hover` 底色，`8px` 内边距，支持文件夹拖放 | Empty（`选底图` / `选汉化`）/ Bound（`底图: <dir>`，`ElideRight` 截断，Tooltip 显示完整路径）/ Hover / DragOver |
| **`NavButton`** | 侧栏导航项，高 `36px`，圆角 `8px`，左内边距 `16px` | Default（透明底，`text_muted`）/ Hover（微弱 `bg_hover` 提示）/ Checked（`bg_hover` 底 + 左侧 `3x16px` `accent` 圆角竖条 + `accent_text_fg` 加粗） |
| **`SettingCard` & `SettingRow`** | `SettingCard` 为 `12px` 圆角 `bg_card` + `1px border` 容器；`SettingRow` 为 `18x12px` 水平分布行，行间自动插入 `1px border` 分割线 | Default / Title Hover（弹出标准 `tooltip_bg` 说明） |
| **`SubTabBar`** | 顶部横向标签栏，固定宽标签居中对齐，底部全局 `1px border` 基准线 | Default（`text_muted` Regular）/ Hover（`text_main`）/ Active（`text_main` Semibold + 底部居中 `28x2.5px` `accent` 圆角下划线） |
| **`MatchRowDelegate`** | 整行高 `160/280 + 54px`，含 `16x16` 多选框 + 序号、双侧缩略图槽位、居中语义徽章与状态文字、右侧操作按钮栈 | Unselected / Hover / Selected & Multi-selected（`bg_hover` + `accent` 边框）/ Locked / Excluded / Failed |
| **`CandidateCardDelegate`** | 抽屉内单卡高 `160px`，圆角 `12px`，内含 `108px` 缩略图槽（圆角 `4px`）与单行 `评分 · 用途 · 文件名` | Default（`1px border`）/ Selected or Current（`1px accent` 边框）/ Occupied（顶部提示复用或交换操作条） |
| **`EditorQueueDelegate`** | 队列行高 `88px`，`56x74px` 缩略图（圆角 `5px`）+ `#N 文件名` + 语义状态 `StatusPill` | Current（`bg_hover` + `当前` 蓝徽章）/ Saved（`已保存`）/ Dirty（`未保存`）/ Loading / Remaking / Queued / Saving / SaveFailed |

---

## 6. Motion & Interaction

- **`ToggleSwitch` 过渡**：使用 `QVariantAnimation` 实现 `120ms`（`OutCubic`）滑块位置与轨道颜色过渡；在 `offscreen` 平台或未触发事件循环时立即对齐目标态，保证单元测试确定性。
- **即时微交互**：所有按钮、导航项、复选框、下拉项在 Hover / Press 态即时切换背景或边框色，无粘滞延迟。
- **防布局抖动（Zero Layout Shift）**：
  - `BrushSlider` 读数标签固定宽度（`34px`–`42px`），`StepperControl` 数值区使用 `MONO_FONT` 与固定最小宽度（`44px`）。
  - `MatchRowDelegate` 居中区固定 `136px`，两侧缩略图容器预设固定高度（`160px`/`280px`），图片异步加载前后不改变行高。
  - `NavButton` 左侧 `3px` 指示条槽位始终保留，选中/切换不引起文字水平位移。

---

## 7. Depth & Surface

- **阴影策略**：**Borders-only + Tonal-shift**。常规卡片、侧栏、队列、工具栏不使用 `QGraphicsDropShadowEffect` 投影，也不用半透明模糊玻璃效果；层级通过 `bg_chrome`（`#0f0f10`/`#f5f5f7`）→ `bg_panel`/`bg_card`（`#171719`/`#ffffff`）→ `bg_hover`（`#222225`/`#efeff1`）与 `1px solid border` 区分。
- **圆角规范**：
  - `14px`：主列表卡片 `TableCard`、右侧候选抽屉 `CandidateDrawer`。
  - `12px`：设置分组卡片 `SettingCard`、候选单卡 `CandidateCard`、编辑器外框。
  - `8px`：标准按钮 `QPushButton`、导航按钮 `NavButton`、目录卡片 `FolderCard`、步进器外框 `StepperControl`、下拉菜单 `QMenu`、对话框。
  - `6px`：紧凑按钮 `variant="compact"`、输入框 `QLineEdit`/`QComboBox`、列表缩略图槽、语义胶囊 `StatusPill`、Tooltip。
  - `5px`：编辑器工具栏小按钮、编辑器队列缩略图。
  - `4px`：多选框、步进器内侧 `−`/`+` 按钮、进度条/细徽章。

---

## 8. Accessibility Constraints & Accepted Debt

- **对比度（WCAG 2.2 AA）**：
  - 主文本对比度：`#fafafa` on `#0f0f10`（~19.1:1）、`#111827` on `#ffffff`（~17.7:1），远超 4.5:1。
  - 次级文本：`#a1a1aa` on `#171719`（~7.2:1）、`#4b5563` on `#ffffff`（~7.5:1），满足 AA。
  - 语义胶囊：`heat_high`/`heat_mid`/`heat_low` 均采用低饱和深/浅底配高明度/高对比文字，避免荧光刺眼。
  - 实心主按钮和强调徽章使用白字。蓝、紫、天青、翡翠的 `primary` 底色依次为 `#2563eb`、`#7c3aed`、`#0369a1`、`#047857`。高亮条保留 `accent`。`test_palette_contrast_and_assets` 检查 8 种组合的关键文字对比度 ≥ 4.5:1、强调色和复选框边线与背景对比度 ≥ 3:1。此项只覆盖指定颜色组合。
- **键盘可达性与焦点**：
  - 支持全局与视图级快捷键（`Space` 预览、`Ctrl+S` 导出/保存、`Ctrl+M` 配对、`Ctrl+Z`/`Ctrl+Y` 撤销重做、`Esc` 取消录制或关闭浮层）。
  - 所有交互控件保留合理 `FocusPolicy` 与 Tab 序，输入框/快捷键录制框在焦点态显示 `1px solid accent` 边框。
- **已知可接受债务（Accepted Debt）**：
  - 高密度桌面工作台采用 `12px` 基准字号以同屏展示更多漫画页与参数；内置 `zoom`（`100%`–`200%`）放大页面文字和表单。固定状态栏保留 `12px`，密集工具栏文字上限为 `13px`，编辑标题上限为 `16px`。系统 DPI 继续缩放整个界面。
  - 目录与文件选择保留系统原生 `QFileDialog`，以兼容 Windows 长路径与快捷访问栏。

---

## 9. Ideal State & Gap Ledger

### 窄窗口与交互验收

- 以 `1440×900` 为标准布局。在 `690×540` 下，候选抽屉占用列表区域，关闭后恢复原列表和选中页。编辑参数换至第三行，滑块隐藏微调按钮，队列缩至 `168px`。目录路径省略显示，悬停可看全文。设置页操作移至标签下方。
- 默认轻按空格可在成图、底图、顶图间切换，按住空格拖动画布只执行平移。对照图与主画布共享缩放和平移，透明度和红色叠加只影响预览。保存快捷键后立即更新绑定。方向键与 Esc 保留固定用途。
- 编辑页通过队列或方向键切换时，自动保存开启会写恢复副本，关闭时先询问。导出和恢复副本独立。测试应在后台保存完成后检查未保存与保存中徽章。
- `test_narrow_window_controls_stay_accessible` 覆盖候选关闭按钮、编辑工具栏与四个设置标签。`test_int_enum_labels_do_not_alias_each_other` 校验不同设置中相同整数对应各自的中文文案。
- 真实图集的前后对比仅在本机保存。基线来自重构前的 Python 版本，正式验收使用模型匹配及实际重嵌图层。用 `tools/verify.py --phase P8 --profile full` 复测原生窗口、三档 DPI、导出一致性、笔画时延和恢复。

### 差距与验证方式

对比旧 Python PyQt6 UI（`window.py`、`controls.py`、`table.py`、`editor.py`）与 Rust `manga-remake-ui v1.1.0` 的 8 项核心视觉及架构差距，以及重构闭环验证方式：

| # | Legacy Python UI Gap | Rust `v1.1.0` Target State | Verification / Closure Proof |
| :--- | :--- | :--- | :--- |
| 1 | 硬编码 `#14181f` 蓝灰单主题与低对比度荧光 `accent`，无浅色模式 | 纯中性 Dark/Light 双主题精确 Token 表 + 4 组可读性校验 `ACCENT_PRESETS` | `test_palette_contrast_and_assets` 校验深浅色与 4 组预设的关键色对和 QSS |
| 2 | 简陋 `QSplitter` 导航 + `QLineEdit` 目录输入框挤占主页顶部空间 | `176px` 固定侧栏（`NavButton` + `FolderCard` 拖放目录卡）+ `32px` 底部状态栏 | 组件实例化检查 `FolderCard` 路径截断与拖放事件、`NavButton` 选中绘制 |
| 3 | `QGroupBox` + `QFormLayout` 堆叠表单，改主题/缩放需重启生效 | `SubTabBar` 4 分类页签 + `SettingCard`/`SettingRow` + `ToggleSwitch`，支持热换肤 | `widgets.py` 全原语 `apply_palette(DARK)` / `apply_palette(LIGHT)` 无报错切换 |
| 4 | 通用 `QTableView`（`78px` 矮行、`68x68` 图标、纯文本状态） | `160px`/`280px` 缩略图比对行、语义 `StatusPill`、行内 `16x16` 复选框、上下文操作栈 | `StatusPill` 5 种语义 tone 样式与 `MatchRowDelegate` 尺寸规范对照检查 |
| 5 | 原生 `QDockWidget` + 朴素 `QListView` 候选列表 | `320px` 圆角 `14px` 候选抽屉、`160px` 卡片（`108px` 预览）、冲突复用/转移操作栏 | 抽屉尺寸、卡片圆角与选中态边框规范验收 |
| 6 | 编辑器仅单行 `QComboBox`/`QSpinBox`，无页面队列与画笔滑块 | 双行 `EditorToolbar`（`BrushSlider` 大小/硬度/不透明度 + 状态胶囊）+ `256px` `EditorQueue` | `BrushSlider` 值域、步进按钮、禁用态（0.45 降对比）与读数同步验证 |
| 7 | Windows 默认浅色原生标题栏、粗糙原生滚动条与上下微调箭头 | `DwmSetWindowAttribute` 沉浸深浅标题栏、`14px` 极简滚动条、`StepperControl` | `apply_native_titlebar` 跨平台安全调用；QSS 隐藏滚动条箭头与 `StepperControl` 兼容 `test_ui.py` |
| 8 | 控件直接散落拼接，缺统一设计语言与窗口图标资产 | 共享 `DESIGN.md`、`app-icon.ico`/`png` 打包配置与统一原语库 `ui/theme.py` + `ui/widgets.py` | `QT_QPA_PLATFORM=offscreen` 下完整导入、实例化、主题切换与 `app_icon()` 加载验证 |
