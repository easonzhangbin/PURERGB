# PURE RGB

PURE RGB 基于 [NegPy](https://github.com/marcinz606/NegPy) 开发，感谢 marcinz606 与上游贡献者。

**PURE RGB** 是 StudioPURE 为 Apple 芯片 Mac 开发的胶片数字化工作台，专为 RGB 分色翻拍设计。它将同一格底片在红、绿、蓝光下分别拍摄的三张 RAW 对齐并合成为彩色正像。从片基测量、平场校正和负片转换，到调色、除尘审核、整卷选片和带 ICC 色彩配置的 16 位 TIFF 导出，都可以在同一套工作流中完成。基于 NegPy 的印相引擎利用负片密度保留高光层次，调整印相曝光时也能保持原有色彩。

**PURE RGB** is a film digitization workbench from StudioPURE for Macs with Apple silicon, designed for trichrome camera scanning. It aligns three RAW captures of the same negative frame, one under each of red, green, and blue light, and combines them into a color positive. The workflow covers film base measurement, flat-field correction, negative conversion, color grading, dust removal and review, selection across an entire roll, and 16-bit TIFF export with an embedded ICC profile. The NegPy-based print engine uses negative density to preserve highlight detail and lets you adjust print exposure while keeping the original color balance.

[下载 0.2.15 / Download](https://github.com/easonzhangbin/PURERGB/releases/latest) · [中文使用指南](docs/OPERATING_MANUAL.zh-CN.md) · [本版改进 / Release notes](docs/releases/0.2.15.md) · [捐赠 StudioPURE 项目](SUPPORT.md)

![PURE RGB 转换调色工作台。中央的 3 倍放大镜显示石雕纹理，左侧调节参数，右侧查看输出波形。](docs/images/color-workbench.png)

## 0.2.15 · 安装修复与单色平场 / Startup fix and monochrome flat fields

若安装 0.2.13 或 0.2.14 后无法启动，请退出应用并直接安装 [0.2.15](https://github.com/easonzhangbin/PURERGB/releases/tag/v0.2.15)。无需删除项目或重置设置。单色 RGB 工作流现在可直接选择同机位拍摄的单通道 DNG 平场。

If the previous installer left the app unable to launch, install 0.2.15 over it. Keep your projects and settings. Monochrome RGB now accepts a single-channel DNG as a flat-field reference.

## 0.2.14 · 除尘与点位审核 / Dust detection and spot review

在「修整审核」中选择灰尘方向、识别项目和灵敏度。点按蒙版可撤销或恢复单处修复，画笔与点位共用撤销历史。片边保护可直接预览。使用 FibreNet 与 Film Dust v8 需另行安装 [PURE Neg 0.4.11](https://github.com/easonzhangbin/PURENeg/releases/tag/v0.4.11)。

Choose dust polarity, detection types and sensitivity. Click a masked spot to undo or restore the repair. Preview film-edge protection without rerunning detection. Install PURE Neg separately for software dust removal. [中英文更新说明 / Release notes](docs/releases/0.2.14.md)

## 0.2.13 · 三色 RAW 加速与印相更新 / Faster RAW decoding and updated prints

成像引擎升级至 **NegPy 0.72.0**。支持的三色 RAW 可加速全分辨率解码。首次调色先显示快速预览，再完成适屏画面。切回照片后可复用有效测量结果。「印相」移到「胶片配置」旁。新版 Kodak RA-4 与 Ilford Multigrade FB Classic 曲线可能改变重新印相的色调。升级后首次重建缓存时，请接好原始素材盘。

**NegPy 0.72.0** accelerates full-resolution decoding for supported RAW captures. A quick preview precedes the full Fit view, and returning to a photo reuses compatible metering data. Print options now sit beside the film settings. Updated Kodak RA-4 and Ilford Multigrade FB Classic curves can change the tone of new renders. Keep the originals connected for the first cache rebuild. [更新说明 / Release notes](docs/releases/0.2.13.md)

## 0.2.12 · 平场高清实时预览、全阶段裁切、除尘提速与液态玻璃 / Flat-field HD live preview, anytime crop, faster dust review & Liquid Glass

平场亮度与色彩强度现支持独立调节至 **400%**，并新增**左右／上下方向补强**与**四边片基残差拉平**，拖动滑块自动实时刷新，松手后自动从 `decoded-cache` 零拷贝渲染约 `1600 px` 高清预览（24MP 约 `0.44 s`，96MP 约 `0.58 s`），同步支持 NegPy 原生、Nikon CMS 与 FlexColor 三路色彩引擎。工具栏「裁切」现可在任意阶段直接开关，切图与切回色彩引擎不再丢失预览。PURE Neg 除尘审核默认关闭检测圈，在 77.8MP（1,176 处尘点）实图上开启检测圈绘制从 **78.8 ms 降至 8.1 ms/帧**（默认关闭约 **3.4 ms/帧**），稀疏蒙版流式校验与增量 ICC 刷新从 **2,057 ms 降至 539 ms** 且与全图转换逐像素一致。全面升级 macOS 原生液态玻璃层级、滑块与导出 Metal 动效。

Flat-field luminance and color strength now adjust independently up to **400%**, adding **directional horizontal/vertical edge boost** and **4-side film-base residual flattening** across NegPy Native, Nikon CMS, and FlexColor, with automatic ~1600 px non-blocking HD settle previews (~0.44 s on 24MP, ~0.58 s on 96MP). Toolbar cropping works directly from any stage, and switching engines or frames retains verified previews. Dust review now keeps inspection rings off by default and accelerates 77.8MP (1,176 regions) marker painting from **78.8 to 8.1 ms/frame** (3.4 ms/frame default) and sparse masked ICC refresh from **2,057 to 539 ms** with zero differing pixels. Native macOS Liquid Glass controls and Metal export transitions have been refined throughout. [中英文实测与更新说明 / Measurements and release notes](docs/releases/0.2.12.md)

## 0.2.11 · 高光预览、引擎切换与除尘 / Highlight previews, engine switching and dust repair

在 NegPy 原生模式调整高光时，「适应」画面先跟随滑杆变化，松手后按当前预览尺寸计算自动锐化。同一组三色 RAW 上，松手到画面稳定从 **11.54 秒降到 0.51 秒**。放大到 **100%** 可按原像素检查布纹、颗粒和锐度。回到已看过的色彩引擎、裁切或密度测量框，软件也会核对设置并恢复已验证的画面。首次进入除尘审核的冷启动从 **28.74 秒降到 24.77 秒**；可复用同配方完整正像时为 **19.53 秒**。

In NegPy Native, the Fit view follows the highlight slider, then applies automatic sharpening at preview size when you release it. On one RAW triplet, time from release to a settled Fit preview fell from **11.54 s to 0.51 s**. Zoom to **100%** to judge fabric texture, grain and sharpness at native resolution. Returning to a previous engine, crop or metering region can also restore its verified preview. Starting dust review from a cold render took **24.77 s**, down from **28.74 s**, or **19.53 s** with a verified full render of the same recipe. [中英文实测与修复说明 / Measurements and fixes](docs/releases/0.2.11.md)

## 0.2.10 · RAW 离线调色 / Grading with RAW files offline

断开素材盘后，如果项目保有已校验的三色 RAW 线性缓存，仍可在 **NegPy · 原生** 中继续调色。点 **100%** 即可查看当前区域的原像素细节。**生成新的完整成片仍需接回三张原始 RAW**，此前保存的成片可直接使用。

If you disconnect the drive containing your RAW files, a verified linear cache of all three captures lets you keep grading in **NegPy Native**. Select **100%** to inspect the visible area at native resolution. **Reconnect all three original RAW files to render a new full-resolution image.** Previously saved renders remain available. [Build 84 更新说明 / Release notes](docs/releases/0.2.10.md)

## 0.2.9 · 预览、亮部与整卷导出 / Preview, highlights and roll export

同一组三色 RAW 在 M1 Max 上拖动印相曝光、松手到画面稳定的中位时间，从本轮开发基线的 **196 ms 降到 81 ms**。有已确认除尘的照片从 **307 ms 降到 223 ms**。这版还可在主面板分别调节亮部曝光与原生 ISO-R 高光反差，整卷查看配准质量，并为每张彩色负片选择一个或多个引擎批量导出。

On the same RAW triplet, median time from releasing Print Exposure to a settled preview fell from **196 to 81 ms**, or **307 to 223 ms** with confirmed dust repairs, on an M1 Max. The workbench also brings highlight exposure and split ISO-R contrast into the main panel, adds roll-wide alignment review, and lets you export several engine versions of each frame in one batch. [实测条件与实拍对照 / Measurements and film comparison](docs/releases/0.2.9.md)

## 0.2.8 新增智能分区密度测量 / Smart zonal density metering in 0.2.8

在「画幅与测量」中选择「智能分区测量」，可以逐格查看负片密度，先试算一起排除候选区域会怎样改变亮部和暗部的密度端点，再决定是否采用。保留完整矩形时使用 NegPy 原生端点。在睁眼猫的三张 RAW 上，旧分区将成片亮度中位数推至 20.00%，智能分区与原生测量均为 8.93%。

Choose **Smart zonal density metering** to inspect local densities and see how excluding the group of proposed regions would shift the dense and thin ends of the negative. With the full measurement rectangle selected, the mode uses NegPy’s original endpoints. On the cat frame below, median output luminance was 20.00% with the legacy grid and 8.93% with both smart and original metering.

![同一组 RAW 的旧分区、智能分区与 NegPy 原生输出。Three renders of the same cat frame, from legacy zonal, smart zonal and original metering.](docs/images/smart-zonal-density-cat.jpg)

0.2.8 的 macOS 安装包已包含智能分区测量。Smart zonal metering is included in the 0.2.8 macOS installer. [算法、修复与验证 / Algorithm, fixes and validation](docs/releases/smart-zonal-metering.md)

## RGB 分色翻拍图解 / Illustrated trichrome guide

九张图展示同一格负片的三路 RAW、片基配平、原始 RAW 曝光余量和正像转换。用实拍说明**橙框决定调哪一路灯，蓝框决定三路要不要一起改快门**。图解附有柯达原厂手册和 DIASTOR 研究的原文链接。

Follow one negative from three separate RAW exposures to a finished positive. The nine illustrated cards explain how the orange box guides individual lamp changes and the blue box guides a shared exposure change.

[中文九图指南](docs/RGB_TRICHROME_GUIDE.zh-CN.md) · [English illustrated guide](docs/RGB_TRICHROME_GUIDE.en.md)

## 配平技术论文 / RGB light balancing research

《科学的RGB灯光配平和负片翻拍流程的研究》公开了片基的线性 RAW 测量、三路偏差计算、PWM 调节与复拍验收。文中列出柯达和 FADGI 的原文依据、实测数据以及可复现的数值核心。

The paper describes linear RAW film-base measurement, per-channel error calculation, PWM adjustment, and repeat-capture validation. It links the Kodak and FADGI sources, measured results, and reproducible numerical implementation.

[中文论文](docs/research/rgb-film-balance/PAPER.md) · [English paper](docs/research/rgb-film-balance/PAPER.en.md) · [配平源码与数据 / Source and data](https://github.com/easonzhangbin/rgb-trichrome-film-digitization/tree/v1.0.1) · [中英文 PDF / Chinese and English PDFs](https://github.com/easonzhangbin/rgb-trichrome-film-digitization/releases/tag/v1.0.1)

## 工作台与观片台

- **六步工作流。** 顶部依次为「导入归组」「画幅与测量」「转换调色」「修整审核」「观片台」「导出」。半透明磨砂玻璃面板透出底色，明亮的橙红色标示当前步骤和主要操作。照片、调节参数和输出示波器可同时查看。
- **检查照片细节。** 点「100%」旁的放大镜，再点照片定位。镜片默认 3×、直径 288 点，拖动可沿画面检查颗粒与锐度。蓝点调整镜片大小，绿点或滚轮调整倍率，最高 8×。
- **精调参数。** 曝光、色温和高光强度等工作台参数采用 Scrubber 滑块。点选刻度、沿轨道拖动或用方向键逐格调整，当前值随操作显示。
- **单张观片与整卷挑片。** 第五步打开独立原生观片台，可以点亮灯板、拖动放大镜，也能挑选整卷并将结果带回导出列表。支持直接打开已有的 TIFF、JPEG、PNG 或 HEIF。
- **XDR 与全屏。** 从 Mac 内建 XDR 屏打开观片台时默认全屏，按 Esc 回到窗口。外接 SDR 屏以窗口打开。跨屏移动会更新 HDR 提示。完整 HDR 观片体验需要 XDR 屏、合适的显示模式及 macOS 26 或更新版本。

| 分区密度测量（可选实验） | 独立观片台 |
| --- | --- |
| [![建筑样片的分区密度网格与实测数值](docs/images/zonal-density.png)](docs/images/zonal-density.png) | [![独立观片台的灯板、胶片与显示器提示](docs/images/light-table.png)](docs/images/light-table.png) |
| 切换到实验方式后，可逐格查看密度，点击排除或恢复该区域。 | 将转换后的正像放在灯板上，检查细节或挑选整卷。 |

## 0.2.7 的主要改进 / Highlights from 0.2.7

- **调色响应。** 再次打开已导入的照片时，支持的 NegPy 原生调节可以从小尺寸线性代理先显示变化。同组约 9600 万像素 RAW 的测试中，Nikon CMS 固定强度滑杆一秒内从 13 帧升至 25–26 帧，Flex 适应窗口精化从 9.05 秒缩至 4.75 秒。
- **PURE RGB · NegPy 模式独有的高光找回。** PURE RGB 根据相纸印相前的负片密度保留亮部纹理，在印相阶段以同一增益调整三个 RGB 通道。本版新增覆盖拖动、松手和 16 位 TIFF 的颜色回归检查。
- **密度选区。** 误画过小选区时会立即提示并保留上一次选择。受影响的旧项目重开后可恢复有效量区。

Supported Native edits can now draw from a saved linear capture proxy. In a same-RAW comparison, Nikon CMS painted 25–26 distinct frames per one-second fixed-strength drag, up from 13. Flex fit-view refinement took 4.75 seconds, down from 9.05. PURE RGB’s own highlight recovery for its NegPy mode uses pre-paper negative density to retain bright texture. New tests check highlight detail and colour through preview and export. Reopening an affected project recovers its metering region.

[![同一底片的床单高光与中间调。Four prints of the same negative, with the sunlit fabric enlarged.](docs/images/v0.2.7-negpy-highlight-comparison.png)](docs/releases/0.2.7.md)

[![PURE RGB · NegPy 模式独有的高光找回。Exclusive highlight recovery developed by PURE RGB for its NegPy mode, shown at 0%, 50% and 100%.](docs/images/v0.2.7-highlight-color-sweep.png)](docs/releases/0.2.7.md)

[图文更新说明与测试条件 / Illustrated release notes and test conditions](docs/releases/0.2.7.md)

## 0.2.6 的主要改进

- 拖动滑杆时先更新小预览，松手后再补精细画面与已确认的除尘。下一次拖动可打断已过时的预览除尘。
- 切回色彩引擎或从 100% 回到适应窗口时复用兼容的精确预览。符合尺寸条件的 Retina 视口直接传递 RGB16。
- 重开已核验的三色 RAW、计算示波器、片基配平和批量交付 TIFF 更快。修复拉直后密度与高光选区定位问题。

Slider edits show a small preview first, then refine and replay approved dust repairs after release. Compatible Fit previews are reused after switching engines or zooming out. This release also accelerates RAW reopening and Retina detail previews, and corrects region placement after straightening.

[完整发行说明 / Full release notes](docs/releases/0.2.6.md)

## 0.2.5 的主要改进

- 旋转、翻转、裁切和拉直可复用已测密度和现有预览，保留确认过的除尘。
- Nikon CMS 和 FlexColor 切换先显示所选引擎的预览，再刷新细节。
- 100% 查看优先处理可见区域。关闭 A/B 时只处理当前画面，并修复拉直后 A/B 与除尘坐标不一致的问题。

Orientation and crop edits reuse compatible metering and preview data. Engine switches show an initial preview from the selected engine, then refine it. At 100%, the workbench prioritizes the visible region and loads comparison data on demand.

[完整发行说明 / Full release notes](docs/releases/0.2.5.md)

## 0.2.4 的主要改进

- NegPy 原生彩色模式的「高光找回」从负片密度保留亮部纹理与过渡，支持 0–100% 强度。
- 「印相曝光（EV）」根据负片密度计算亮度，保留原有颜色比例。降低曝光可展开 RAW 已记录的亮部层次。
- 滑杆拖动先更新轻量预览，松手后再刷新细节。切换色彩引擎、裁切和 100% 查看可复用已准备的源与测量。
- 初始密度默认测量有效画幅中心约 80% 的面积。灯光配平可建议片间空隙，并由用户调整和确认。

[完整发行说明](docs/releases/0.2.4.md)

## 0.2.3 的主要改进

- 在「导入归组」开放可选的 RGB 灯光配平，分别检查片基配平和保留画幅内的 RAW 曝光。
- 支持手动载入平场 RAW、选用已保存的平场，以及保存灯具设置和按参考计算调节量。
- 随应用提供配平指南和柯达资料的中英对照解读，并保留原文链接。[配平中英文说明](docs/RGB_LIGHT_BALANCE_BILINGUAL.md)

## 0.2.2 的主要改进

- 新增图片库，以及三色翻拍、片基与平场的图文介绍。
- 加入自动镜头色差矫正，支持从本机匹配 Adobe LCP。兼容平场可按画幅匹配同型号相机的不同分辨率。
- 加快 NegPy 原生、Nikon CMS 和 FlexColor 预览及高光找回。单击工具栏「裁切」可直接进入画布裁切。
- 暂时撤下 RGB 灯光配平入口和演示，待调灯与复测流程完善。

## 0.2.1 工作流程改进

- **自动批量导入。** 选择素材文件夹或多选 RAW 后自动归组、排队处理，每组显示缩略图，无需逐张点击「核对并导入」。彩色批量导入无法可靠识别片框时，先用完整源的中心区域测量，保留整张输出，之后可手动调整范围。
- **完整 NegPy 测量为默认。** 分区测量保留为可选实验方案。白点、黑点及亮度／颜色截断使用原生参数规则，实际自动印相密度和 ISO-R 反差显示在更新后的画面左上角。测量高级参数移到区域操作下方，默认展开。
- **整卷沿用平场。** 兼容的照片及后续导入组共用已选平场和强度，无需逐张重复应用；更换拍摄条件后应重新选择匹配参考。
- **除尘数据随照片保留。** 已确认修复作为隐藏数据保存，后续调色、常规裁切、拉直、90° 旋转和翻转后自动映射到新画幅，用于预览与完整导出。原审核记录不改写；画笔半径也会记住上次设置。
- **单选、多选与全选。** 导出按所选照片生成完整 RGB16 TIFF；在选中的照片上右键卸载，可一次从列表移除全部所选。原始 RAW、调整、除尘记录和保存版本保留，重新导入相同素材可恢复。
- **保留可靠的裁切操作。** 移除「保留片基文字」「仅有效图像」两个自动裁切入口，保留手动裁切、拉直、旋转及已有裁切参数。
- **提示与稳定性。** 提示浮层、错误、确认、更新及除尘提示统一居中，修正长中文换行；修复批量照片列表崩溃及临时 TIFF 元数据变化引起的除尘误报。[完整发行说明](docs/releases/0.2.1.md)

## 色彩引擎与输入

| 引擎 | 实现范围 |
| --- | --- |
| NegPy · 原生 | 使用 NegPy 的密度分析、反相和数码印相处理。 |
| Nikon CMS · 仅 CMS | 将中性 RGB16 正像送入 CML4 研究链，可选固定曲线。需要本机自备且有权使用的匹配研究资源。 |
| FlexColor · 演算 | 默认以共享密度窗口与公开重建的曲线算法做中性演算。经过验证的本机资源配方可启用原曲线与六色校正。 |

三种引擎的彩色工作流使用同一底片的三次分光拍摄，输入可选择「拜耳 RGB · 三张 RAW」或「单色 RGB · 三张 RAW」，并核对 R、G、B 通道顺序。单色流程直接读取传感器样本，使用文件记录的黑白位归一化。单张彩色翻拍的 Bayer RAW 使用不同的采集域，本版没有对应转换入口。单张黑白负片可走 NegPy 原生流程。Nikon 与 FlexColor 路线用于比较逆向研究所得的处理阶段，色彩输出以相机采集与当前的工作域假设为基础。

## 安装与启动

**Apple 芯片 Mac 下载，要求 macOS 14 或更新版本**。打开 PKG 后按 macOS 安装助手指引安装到「应用程序」。安装包包含运行环境。PKG 没有 Developer ID Installer 签名，应用使用本机临时签名，尚未通过 Apple 公证。若首次打开时 macOS 提示无法验证开发者，先核对发布页上的 SHA-256。如确定来自本项目，可在「系统设置 → 隐私与安全性」中选择「仍要打开」，按当时的系统提示确认。 [下载 PKG 安装助手](https://github.com/easonzhangbin/PURERGB/releases/download/v0.2.15/PURE-RGB-0.2.15-macos-arm64.pkg) · [Apple 官方说明](https://support.apple.com/zh-cn/102445)

### 从源码运行

需要 Git、[uv](https://docs.astral.sh/uv/getting-started/installation/)、稳定版 [Rust 工具链](https://rust-lang.org/tools/install/) 和 Apple 命令行开发者工具。可用 `xcode-select --install` 安装 Apple 工具。准备好这些工具后，再执行以下命令。安装脚本使用 Python 3.13 和固定依赖，首次编译可能需要数分钟。下面的命令取得 0.2.15 正式版源码。

```bash
git clone --branch v0.2.15 https://github.com/easonzhangbin/PURERGB.git
cd PURERGB
python3 bootstrap.py
./PURE\ RGB.command
```

要在 Finder 里启动，可在本机完成上述安装后构建应用。该应用仍使用构建时的源码目录和虚拟环境。

```bash
vendor/negpy/.venv/bin/python tools/build_local_test_app.py "$HOME/Applications/PURE RGB 0.2.15.app"
```

应用在启动后及持续运行期间每 24 小时查询 GitHub 正式发布通道。点击「查看更新」阅读说明并下载安装，也可以在 macOS 的 PURE RGB 菜单中主动检查。

### 可选 Nikon 资源

仅在拥有可使用的匹配资源时，把 CML4 资源、ICC、固定曲线和验证文件放入本机的 `vendor/cool-colors/assets/nikon_cml4/`。安装脚本只取得参考源码。运行以下探针可核对所需名称和哈希。

```bash
vendor/negpy/.venv/bin/python -m pure_rgb.nikon_resource_probe
```

缺少资源时可使用 NegPy 和 FlexColor 路线。Nikon 的预扫描原始特性数据、扫描仪厂商配置与实验捕获数据保留在其各自的权利范围内。

## 后续计划

本版的整卷挑选使用当前项目的照片列表。

## 捐赠 StudioPURE 项目

感谢捐助者 **nothing老庄、J3RRYK33PF1T、熊小默、基岩、一笑而过**。欢迎使用支付宝扫描项目收款码，自愿支持后续开发。

<img src="docs/images/SupportAlipay.jpg" alt="StudioPURE 项目支付宝捐赠收款码" width="240">

应用内也可在「PURE RGB → 捐赠 StudioPURE 项目」查看同一张二维码。[捐赠说明](SUPPORT.md)

## 许可与致谢

**上游项目：[marcinz606/NegPy](https://github.com/marcinz606/NegPy)。** PURE RGB 是基于 NegPy 的派生开发版本，感谢原作者 marcinz606 及 NegPy 贡献者；保留原项目署名与 GPL-3.0 许可。当前采用的 NegPy 基线为 0.72.0（[`ef0ef7c`](https://github.com/marcinz606/NegPy/tree/ef0ef7c270fed3e3ecb025c18f101e794003a631)）。

软件源码采用 [GPL-3.0](LICENSE)。项目由 NegPy 的开源工作发展而来，并参考 cool-colors、flexcolor-tool 与 nkscan。品牌图标和字标保留各自权利。详见 [第三方来源与许可](THIRD_PARTY_NOTICES.md)。

宣传截图使用 Milad Fakurian 的桌面壁纸。 [Unsplash 原作](https://unsplash.com/photos/red-and-black-horizontal-striped-abstract-background-WlFOb5WgWvY) · [许可](https://unsplash.com/license)
