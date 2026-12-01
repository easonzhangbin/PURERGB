# 智能分区密度测量 / Smart zonal density metering

在彩色三色 RAW 工作流中，打开「画幅与测量 → 密度测量算法 → 智能分区测量」。这是 `main` 分支在 0.2.7 之后新增的可选模式。新照片默认使用 NegPy 原生测量，已保存的旧分区配方继续使用原算法。[English](#english)

## 为什么床单和猫眼容易过亮

旧分区先计算每个子块的通道中位数，再用这些数值估计整张负片的密度端点。窄小的猫眼反光、床单上一条亮褶，可能在各个子块里都只占少数。即使它们跨过好几个格子，子块中位数也很难反映这些细节。睁眼猫这一帧没有自动排除区域，旧算法仍收窄了负片厚端，对应的正片亮部被抬高。

![同一组三张 RAW 采用相同平场、测量框、相纸和印相曝光的对照。](../images/smart-zonal-density-cat.jpg)

取同一组 `_1193181–3183.RW2`，沿用保存的 200% 平场、测量框、裁切、方向、Digital 相纸和 0 EV，分别生成 4671 × 3683 的 RGB16 TIFF。下表从每四行、每四列取一个输出像素，计算线性相对亮度 Y。全尺寸像素一致性另行逐像素核对。

| 密度测量方式 | 成片亮度中位数 | 成片亮度第 95 百分位 |
| --- | ---: | ---: |
| 旧分区 | 20.00% | 67.55% |
| 智能分区，完整测量框 | 8.93% | 36.73% |
| NegPy 原生 | 8.93% | 36.73% |

## 算法与修复

- **网格负责定位，细采样决定端点。** 完整矩形沿用 NegPy 原生测量。手动排除后，完整细格保留原生块中位数，横跨排除边缘的细格逐像素采样，按实际保留面积加权。这样可以保留紧贴选区边界的细线。改变显示网格的行列只会更新分区读数。
- **先看排除的影响。** 软件标出候选并联合试算，显示三通道厚端、薄端各自的最大变化，单位为光密度 D。厚端对应正片亮部，薄端对应暗部。候选在用户确认前继续参与测量。玩具底片 `_1193172–3174.RW2` 有六段相邻候选，全部确认后，六个端点的实际变化均与试算一致，最大变化为 0.0038 D。用户也可以用「减去不良区域」手动圈定范围。
- **预览跟随当前选区。** 修正了桌面预览请求可能漏传新选区、切换选区后仍复用上一份测量的问题。测量缓存现在核对来源、测量框、当前掩膜及处理参数。只改变网格显示或返回原来的选择时可以复用结果。睁眼猫样片依次切换床单、地面和原床单选区，回到第一个选区后复现了相同的 RGB16 输出。十次精细及 100% 视口对照与相应 TIFF 的采样值逐码一致。

此次修正针对负片密度的六个端点。自动印相使用的曝光锚点、纹理反差和中性轴仍由 NegPy 在测量矩形内计算。在睁眼猫样片上，分别使用 Native、Nikon CMS 和 Flex 导出，完整选区的智能测量与原生测量在每条引擎内得到相同的 17,203,293 个 RGB16 像素和相同的内嵌 ICC。

## English

Available from source on `main` after 0.2.7, smart zonal metering is an optional mode for color RAW triplets in **Framing and Measurement**. Original NegPy metering remains the default, and saved legacy zonal recipes retain their original interpretation.

The old estimator summarized each subdivision with channel medians. A narrow fold in a sunlit sheet or the glint in a cat’s eye can occupy a minority of pixels in every subdivision it crosses. In the cat frame above, those medians narrowed the dense end of the measured negative and lifted the positive highlights, even though the detector had excluded no regions. Using the same RAW triplet, 200% flat-field correction, measurement rectangle, crop, Digital paper and 0 EV print exposure, median linear output luminance was **20.00% with the legacy grid and 8.93% with both smart and original metering**. The corresponding 95th percentiles were 67.55% and 36.73%. These luminance statistics sample every fourth row and column.

- **Measurement.** A full rectangular selection uses the original NegPy endpoints. With a user-confirmed exclusion, complete fine cells retain NegPy’s block medians. Cells crossing the mask boundary contribute their retained source pixels individually, with weights proportional to retained area. Grid resolution controls the local readouts independently of the six endpoints.
- **Exclusion decisions.** The preview shows where the detector found candidates and estimates the largest change at each end of the negative if the whole group is excluded. Optical density D is used for both readouts. The dense end maps to positive highlights and the thin end to shadows. Candidates contribute to the current measurement until confirmed. On the toy frame, six candidate rectangles together shifted the endpoints by at most **0.0038 D**. All six predicted shifts matched the confirmed measurement.
- **Preview consistency.** Fixed a preview request that could omit the new mask and allow an earlier selection’s measurement to be reused. The measurement cache now checks the source, rectangle, mask and process settings. Returning to an earlier selection reproduces its RGB16 result. On the cat frame, all ten refined and 100% viewport comparisons matched the corresponding sampled pixels of their full-resolution TIFFs.

The mask controls the density endpoints. NegPy still reads the rectangular region for the automatic print exposure anchor, textural contrast and neutral axis. For the cat triplet, each of the Native, Nikon CMS and Flex engines produced identical embedded ICC profiles and identical values for all 17,203,293 RGB16 pixels when comparing smart full-rectangle metering with original metering **within that engine**.
