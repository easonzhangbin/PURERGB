# Scientific RGB Light Balancing and Color Negative Digitization

Eason Zhang · Technical paper v1.0 · December 2026

## Abstract

The minimum-density region of a color negative transmits red, green, and blue light differently. In sequential capture with a camera and an adjustable RGB light, equal lamp duty cycles can produce different RAW signals because of the film base, illumination spectra, and sensor response. This paper describes and retrospectively evaluates the balancing method used by S1H Native Tether with PURE RGB. At fixed ISO, aperture, and shutter speed, the system captures the same film frame in three colors. It derives a target from linear color filter array (CFA) photosite medians in a user-selected clear film-base region, adjusts pulse-width modulation (PWM) within defined limits, and verifies the result with fresh captures. In one hardware session, three verification triplets at the same PWM values had maximum relative deviations of 0.7740%, 0.6159%, and 0.3070%. In a separate comparison at fixed PWM values, fast RGB reduced the median triplet time from 14.0175 s to 6.5910 s. One of its three triplets met the 1% criterion. Offline replay showed that clipping outside the selected region could trigger an earlier full-frame exposure guard even when the measurements inside the region were valid. The method, numerical source code, and anonymized round-level results are available for reproducing the calculations and examining accuracy, repeatability, and speed.

**Keywords** color negative, sequential RGB capture, D-min, linear RAW, PWM, repeatability

## 1  Measurement basis and research question

An unexposed area from the same roll and processing run approximates the minimum density, or D-min, of the negative. Kodak H-740 relates the minimum density of color film to its support and the residual coloration after processing. Here, “clear film base” refers to the processed material in that area. The sample should avoid perforations, image content, edge markings, light leaks, and dust. It provides a common reference for all three exposures and retains the actual base color of the roll.[^kodak-dmin]

Kodak's Cineon system provides a historical precedent for balancing scanner illumination on the film's D-min. Its illumination and filters were also designed around the effective spectral response of print film. The principle adopted here is **using minimum density to set an acquisition reference**. The conventional 10-bit Cineon encoding places D-min at code value 95. Kodak's VISION3 guidance explains that a step of 0.002 D per code value can represent 1.856 D above this point. Extended dynamic range also depends on the density range the scanner can measure.[^cineon][^kodak-range]

Kodak H-387 specifies a Digital LAD reference for digital film recording and printing control. The reference patch has code values of 445/445/445. For example, for a 5/2242 negative the patch gives a printing-density increment of 0.890 D in each channel, while the Status M increments are 0.828, 0.860, and 0.943 D. The same reference patch therefore has different values under the two measurement systems. SMPTE defines a separate spectral weighting for Academy Printing Density (APD). The S1H readings depend on its lens, illumination, and CFA. Conversion to APD requires spectral or target calibration for the specific film and equipment.[^kodak-lad][^apd]

Section 3.11 of FADGI's third edition covers negatives from 35 mm through 4 × 5 inches that can be digitized without stitching. It lists digital cameras among the capture devices and recommends transmissive capture with highlight and shadow clipping controlled and an uninverted archival master retained. Its provisional criteria address grayscale response, neutral-patch color, and lightness uniformity, alongside measures for spatial resolution, scale accuracy, and channel registration. We apply the same principles of measurement, documentation, and verification to acquisition. Table 1 compares the quantities evaluated here.[^fadgi]

| Metric or reference | Definition | Application |
| --- | --- | --- |
| Kodak Cineon D-min | Minimum-density scan reference. Conventional 10-bit encoding places it at CV 95. | Film-base reference and printing-density encoding. |
| FADGI §3.11 grayscale response and neutrality | Tone error and `ΔE(a*b*)` are evaluated on gray patches. The provisional four-star limit is 1.5 for each. | Evaluate output against an independent reference. |
| FADGI §3.11 lightness uniformity and registration | The provisional four-star uniformity limit is SD/mean ≤1%. The four-star RGB misregistration limit is ≤0.33 px. | Evaluate spatial brightness variation and channel displacement, respectively. |
| This study's ≤1% criterion | Largest percentage deviation of the three linear RAW medians in the selected film-base region from their common median. | Validate an exposure-safe film-base measurement once, or three consecutive times at fixed PWM values. |

Table 1. Quantities and applications. FADGI lightness uniformity is measured across spatial locations. The percentage used here is measured across color exposures. The 8-bit highlight and shadow guidance in FADGI's negatives section also has its own image scale, distinct from the sensor's native RAW code values.[^fadgi-metrics]

## 2  Physical model from illumination to RAW

For lamp channel j, photosite channel i, and film position p, equation (1) describes the linear signal after black-level subtraction. E is the lamp's spectral irradiance at the specified duty cycle and temperature. T is film transmittance, Q combines lens transmission with photosite responsivity, t is shutter duration, and g is gain at fixed ISO. The illumination geometry is held fixed for the same lamp across exposures. The model applies in the linear, unsaturated range.[^emva]

<p align="center"><img src="figures/equation-1.png" width="560" alt="Equation (1). S_ij(p) is proportional to t g times the integral of E_j(λ) T_p(λ) Q_i(λ) over wavelength λ."></p>

The cyan, magenta, and yellow dyes in color negative film have different absorption bands and also absorb outside those bands. Lighting one channel at a time identifies the source for each RAW exposure and avoids combining the three lamps in a single exposure. The camera still has a Bayer CFA, so photosites of other colors can respond, and the dye absorption bands still overlap. Improved separation under narrowband illumination is a testable hypothesis. The DIASTOR comparison varied both source and sensor, demonstrating differences between complete capture configurations. FIAF describes industrial area-array scanners that hold a film frame stationary while exposing it sequentially under three colors.[^diastor][^fiaf]

The linear signal at a fixed band, lamp setting, and camera configuration is related to transmittance. Taking the negative logarithm of the ratio between a sample and a film-base reference gives a system-relative density. A 1% relative signal difference corresponds to approximately 0.0043 D when both measurements are in the linear range and share the same optical path. We adjust light using relative film-base measurements. APD and Status M follow their own prescribed spectral measurement conditions.[^apd]

## 3  Measurement and closed-loop lighting control

![Mind map of closed-loop RGB color negative digitization](figures/mindmap.en.png)

Figure 1. The workflow from measurement references and light-board integration through closed-loop calibration and negative reconstruction. Finished images are evaluated with independent metrics.

![Flowchart of the RGB balancing loop](figures/workflow.en.png)

Figure 2. S1H manages capture and lighting, and PURE RGB measures linear RAW data. Every update is evaluated with a fresh RAW triplet.

### 3.1  Capture, synchronization, and verification

We examined S1H Native Tether RGB Balance 0.1.17 Build 36, with film-base metering provided by PURE RGB. The operator selects a clear area of processed film from the same roll in live view and confirms the region. S1H fixes ISO, aperture, and a single shutter speed for all three exposures. The experiments used DC-S1H RAW at standard resolution. Each round captures the red, green, and blue exposures separately and saves the three RW2 files over USB. The sequential mode initiates and downloads each capture in turn. The fast mode prepares a receiving session, verifies the current PWM settings, starts the light board's native three-color sequence, and associates fresh RAW files with the verified exposure order. Reading can begin as soon as each file is saved. The triplet result is computed after all three files have been verified.

Each round checks RAW identity and order, capture settings, film-base region, and file format. Reuse of the same RAW within a session is rejected. Content hashes associate files with their reports. The OLED shows channel or metering status, and numerical values come from the actual lamp readback. Displaying four decimal places makes individual PWM settings identifiable. With the firmware's 1,600-count period, one compare-count step changes the duty cycle by 0.0625 percentage points. The available integer counts determine the control resolution.

Graphify confirmed two strict call paths in the PURE RGB index at f300bba. analyze_triplet calls measure_cfa via read_capture and separately calls combine_readings. The S1H index at b21c4a1 covers the baseline native capture and event-handling paths. The balancing loop, on-board trigger, and Build 36 region policy were checked against source corresponding to locally installed artifacts. The source snapshots, extraction scope, and checksums are documented in CODE_PROVENANCE.md.

### 3.2  Light-board integration and camera synchronization

The modification reuses the board's existing LED drivers, timer, and shutter output. One USB cable connects the Mac to ST-LINK, which accesses the light-board microcontroller through its existing Serial Wire Debug (SWD) port. SWDIO carries data, SWCLK carries the clock, and the two devices share ground. The light board uses its own power supply.[^stlink] A separate USB cable connects the Mac to the DC-S1H to set capture parameters, receive new-image events, and download RW2 files. The original shutter-release cable connects the light board to the camera and carries remote focus and shutter signals. Firmware with precise preset storage writes integer PWM values to alternating flash pages with a sequence number and CRC. After a restart, the software can verify both the stored values and live PWM readbacks. The board OLED and the application preview can display the same 128 × 64 pixel image, which shows status and duty cycles to four decimal places. The original board display is restored when the session exits.

To begin fast balancing, the program checks that the board is idle, R/G/B are enabled, and W is off. It sets and verifies the target PWM values. The Mac arms the camera's USB receiver, then issues one firmware event equivalent to the release of a short press on PA3. The board runs its existing R → G → B sequence. After each change it checks that only the intended lamp is on, writes and verifies that lamp's compare value, and triggers the camera through the shutter cable. The stable fast-capture experiment added 240 ms before each shutter trigger while hardware PWM continued to run. The software associates the new RAW files with the exposure order, checks all three PWM readbacks, and solves for the next settings once the triplet is complete.

The board handles the timing of lamp switching and shutter triggers locally, while the Mac coordinates each round and receives the files. This reduces the round trips in sequential capture. The study verifies acquisition timing and repeatability for the camera and board used here. Direct measurements of sub-millisecond shutter latency, LED optical settling time, or PWM phase during each exposure would require instrumentation such as an oscilloscope or photodetector.

### 3.3  Linear metering, quality checks, and deviation

For each CFA site, black level B and the applicable saturation white level W come from RAW metadata. The integer RAW code q is converted to x. Each exposure is measured using the corresponding primary CFA channel, with both green CFA sites combined for the green exposure. The median of valid x values within the selected region gives the channel reading m. This process uses the original photosites and requires no demosaicing, rendered white balance, or inversion. Exposure checks are evaluated per CFA site type in every RAW. For example, if green photosites clip during the red exposure, the adjustment is applied to the red lamp. The program flags the measurement for review when there are fewer than 64 primary-channel samples, the normalized median is below 0.01, or the relative spread of medians in a 3 × 3 subdivision of the region exceeds 15%.

<p align="center"><img src="figures/equation-2.png" width="560" alt="Equation (2). x=(q−B)/(W−B). m₀ is the median of m_R, m_G, and m_B. e is 100 times the largest absolute value of m_i/m₀−1 across R, G, and B."></p>

The median reduces the effect of isolated dust and provides a relative target without requiring an absolute light calibration. The implementation counts normalized signals ≥0.998 as near the upper limit and signals ≥1 as clipped. An exposure is flagged if the 99.9th percentile for any CFA site type reaches 0.998 or more than 0.2% of samples of that type are near the limit. Build 36 uses the confirmed film-base region of interest (ROI) as the exposure-check region for balancing. Full-frame saturation statistics are still recorded for inspection of the retained image area or finished output. If a lamp exposure is flagged within the ROI, the program reduces the corresponding lamp duty by about 20%, keeps the shared shutter speed, and captures a fresh triplet. The flagged readings remain available for diagnosis. Fitting and acceptance use valid new captures.

### 3.4  Bounded PWM adjustment and acceptance

The three single-color exposures can form a 3 × 3 photosite response matrix. Columns represent lamp channels and rows represent RAW photosite colors. Precision control estimates lamp settings from the primary responses. The other responses can help verify the fast capture order and estimate optional mixed-light behavior. The matrix characterizes the selected area, camera, and optical path. Accurate color output also requires an independent color target to fit and validate the conversion.

The initial lamp response model uses the local power law in equation (3). Here c is the actual PWM compare value and fitting uses its ratios. The illuminated duty cycle shown in the interface is 100(c+1)/1600, with this conversion handled separately. Until sufficient history is available, the model sets α = 1 and assumes a proportional response. With at least three distinct settings, a span of at least 16 counts, and a ratio of at least 1.08 between highest and lowest settings, the program aggregates median log signals by setting. It fits the slope in log coordinates and constrains it to 0.5–1.5. In leave-one-setting-out validation, the fitted sum of absolute errors must be at most 75% of the proportional model's sum. The mean improvement must also exceed 0.004 log-signal units and twice the estimated variation at the same setting.

<p align="center"><img src="figures/equation-3.png" width="560" alt="Equation (3). Predicted signal after a PWM adjustment: m̂_i(c_i′)=m_i(c_i)×(c_i′/c_i)^(α_i)."></p>

Using the common median as the target, inverting equation (3) gives the candidate center c′ ≈ round[c(m₀/m)^(1/α)]. The program searches combinations of integer settings around proportional and fitted predictions. It limits changes to 80 counts per channel per round, equivalent to 5.0000 percentage points. A candidate is excluded if the higher of the two predicted RAW peaks reaches 0.985. Each candidate is scored by equation (2). The smallest maximum deviation wins, with ties broken by the smallest total adjustment. If increasing a weak channel would exhaust exposure headroom, the solver can lower the common reference and reduce the stronger channels. The predicted response guides setting selection. A fresh triplet after the write determines the next action.

### 3.5  Worked example from RAW codes to the next PWM setting

The repository includes a reproducible synthetic Bayer example. All three channels start at compare value 640, with black level B = 128 and white level W = 12288. The respective RAW median codes for the R, G, and B photosites are 6743, 5187, and 3941. After black subtraction and normalization, the medians are 0.543997, 0.416036, and 0.313569. The shared target is the green median, 0.416036. The deviations are approximately +30.7571%, 0%, and −24.6294%, giving a maximum absolute deviation of 30.7571%.

With α = 1, direct inversion gives approximate compare values of 489, 640, and 849. Under the per-round limit of ±80 counts, the search selects 560/638/720 for the next measurement. In later synthetic rounds, the maximum deviation reaches 0.0407% at 475/621/824. Those counts are held fixed and three new inputs are required before the verification state permits saving. This example uses a fixed response without random noise. Section 4 reports hardware repeatability.

### 3.6  Software calibration, confirmation, and saving

Calibration begins by fixing the sensor coordinates and capture conditions. The region selected in live view is mapped to the same patch of clear film using normalized coordinates of the visible RAW crop. ISO, aperture, shutter speed, and film position are fixed. The program verifies the shared exposure, acquisition order, and actual lamp settings for all three RW2s. It applies the camera's RAW black and white levels to each CFA site type and uses valid rounds to estimate each LED's local PWM response. Fresh captures test whether the balance is reproducible at the current settings. This procedure calibrates relative signals for the current optics and film. Absolute photometry, field uniformity, and the color of inverted images each require dedicated targets and measurements.

Standard mode targets ≤2%. Ordinary precision mode accepts one valid triplet at ≤1%. Under the tested stable fast-capture procedure at a shared 1/20 s with an additional 240 ms delay, a tuning round is followed by three consecutive fresh triplets at identical PWM settings, each at ≤1%. A failed round breaks the streak. A saved setting can be a starting point after checking the camera, exposure, board, selected area, and film-base conditions, followed by new captures. Verified settings and trial settings are saved with distinct statuses. Where precise preset storage is supported, the board values can be read back. The application can also keep a calibration profile on the Mac.

### 3.7  Original implementation and reproduction

The open-source implementation preserves the roles of the two projects. The PURE RGB analysis layer reads RAW metadata, measures the film base by CFA site type, and combines the three deviations. The S1H control layer manages camera reception and board triggering, verifies exposure and timing, and handles clipping recovery, the PWM search, same-setting verification, and saving. The accompanying offline library extracts the original metering, exposure-guard, and adjustment functions and adds a NumPy adapter and confirmation state machine. Unit tests cover numerical boundaries and reset behavior. CODE_PROVENANCE.md lists the source files, versions, and SHA-256 checksums. Running python3 -m rgb_balance_core reproduces the worked example. This entry point accepts decoded Bayer arrays. The upstream applications provide RW2 decoding and hardware integration.

## 4  Hardware results and offline replay

The records come from prior hardware sessions. Each triplet contains three original S1H RW2 exposures captured under common conditions. Table 2 reports the experiments separately to preserve the shutter speeds and measurement regions. The published round-level data reproduce the table's summary values.

| Record | Conditions and sample | Result |
| --- | --- | --- |
| A. Timing at fixed PWM | ISO 100, f/8, 1/25 s, PWM 843/694/932. Three triplets per method, interleaved. | Median triplet time fell from 14.0175 s to 6.5910 s, a 53.0% reduction. Final RAW save to result fell from 2.7182 s to 2.3818 s. One of three fast triplets met ≤1%. |
| B. Stable fast capture, passing session | ISO 100, f/8, 1/20 s, an additional 240 ms, fixed PWM 843/694/932. One tuning triplet and three verification triplets. | Tuning deviation was 0.5369%. Verification deviations were 0.7740%, 0.6159%, and 0.3070%. |
| C. Stability diagnostic | Same recorded exposure, commanded PWM, and 240 ms delay. Three further diagnostic triplets. | Deviations of 0.5014%, 1.1060%, and 1.0485%. Two exceeded the threshold. |
| D. Precision session after ROI change | ISO 100, f/8, 1/30 s, fast RGB, five rounds. | Deviation fell from 12.9414% to 0.3944%. PWM values changed from 703/527/895 to 727/593/801. |
| E. Replay of the full-frame exposure warning | ISO 100, f/8, 1/20 s, PWM 701/590/835. One archived RAW triplet. | Full-frame clipped-site counts were 31,530, 81,284, and 41,506 for the R/G/B exposures. All were zero in the ROI. The ROI was valid for metering under the new scope, with maximum deviation still at 6.9739%. |
| F. Mixed-light verification | A separate RGB triplet and mixed-light captures before and after adjustment in the same session. | The separate RGB triplet measured 0.7633%. Mixed-light maximum deviation fell from 17.9215% to 3.0603%. |

Table 2. Retrospective experiments with one camera and one light board. Round-level measurements are in data/rounds.csv. The regional statistics from the offline replay are in data/replay.json.

![Fixed-PWM repeatability and acquisition timing comparison](figures/evidence.en.png)

Figure 3. Left: passing and above-threshold triplets from separate sessions. Right: a separate comparison at 1/25 s. Bars mark the median triplet time and points show individual measurements.

The timing comparison interleaved sequential and fast modes in the order sequential, fast, fast, sequential, sequential, fast to reduce the effect of one-directional drift. The triplet medians differed by approximately 7.43 s. Analysis after the last RAW save was about 0.34 s shorter. Most of the saving in this comparison occurred before the last file was saved. The records quantify that interval as a whole. Attributing savings to camera timing or USB transfer individually would require more detailed paired measurements. Both passing and failing stability results are reported. The sample size and acquisition order are insufficient to isolate the effect of the 240 ms delay, PWM flicker, or temperature.

## 5  From balanced settings to negative digitization

### 5.1  Fixed acquisition conditions and trichrome reconstruction

After verification, the saved integer PWM values are used with the same film-base, optical, and exposure conditions as the negatives are captured frame by frame. Each frame yields red, green, and blue linear RAW exposures. Their registration is checked in a common coordinate system. The corresponding linear channel from each lighting exposure is extracted and combined into a transmissive image, while the three original RW2 files and capture parameters are retained. When normalizing against the same film base at identical lighting and exposure, the ratio of image to film-base signal estimates relative transmittance. Its negative base-10 logarithm gives relative density for that band. Low-signal, clipped, and misregistered regions should be flagged before logarithmic or color conversion.

An uninverted transmissive master can be retained for generating a positive rendition. Record the inversion, tonal mapping, and color transformations used for that rendition. Film-base balancing specifies a relative relationship among the three signals at minimum density. Dye crosstalk, image tonality, and spatial registration are assessed with separate targets and measurements.[^fadgi]

### 5.2  Scope and further validation

This study verifies a capture and balancing procedure for a particular camera, film-base region, and light-board setup. The deviation e is insensitive to a common increase or decrease in all three channels. Long-term stability also calls for tracking each absolute RAW signal over time. Controlled comparisons are needed to distinguish temperature drift, film movement, PWM phase variation, and lens flare. Each point in Figure 3's stability plot represents the maximum deviation from a fresh RAW triplet.

One way to evaluate finished images would be a blinded within-frame comparison of three methods: a single broadband white-light capture, a corrected single capture with mixed narrowband RGB illumination, and sequential captures with the same narrowband RGB lamps. Exposure headroom and an output reference would be specified in advance, with the original RAW files and inversion settings retained. A transmission step target can test high-density signal-to-noise and grayscale response. Color patches with independent reference values can support ΔE00 comparisons after inversion. Flat-field and edge targets can test uniformity, sharpness, and registration. A comparative claim should report repeats, framing and hardware conditions, and the distribution of errors. Published cross-scanner work offers an example using standard test negatives and a spectral-transmittance reference to measure tonality and glare separately.[^plutino]

## 6  Conclusion

The clear base from the same roll supplies a verifiable transmissive reference. Linear RAW measurements make balancing independent of preview white balance and inversion curves. A shared shutter speed, adjustments in actual PWM counts, and verification with fresh triplets form a repeatable capture loop. Three repeat triplets at fixed PWM values each showed a maximum deviation below 1% in one session. The report also includes another session with above-threshold results and a replay of the earlier full-frame exposure stop. The 1% tolerance is an engineering acceptance criterion for acquisition. Finished color and comparative performance across equipment require independent targets, controlled comparisons, and output measurements.

## Open materials

The publication includes a runnable numerical core, excerpts from the original implementation, synthetic-input regression tests, round-level measurement summaries, and plotting scripts. The hardware data come from previous camera sessions, with selected, anonymized fields released. Private original images and device identifiers remain at the capture site. See CODE_PROVENANCE.md for the full application and hardware-control dependencies. Source, data, and both language editions are available in the [research repository](https://github.com/easonzhangbin/rgb-trichrome-film-digitization).

[^kodak-dmin]: Eastman Kodak Company, [Basic Photographic Sensitometry Workbook](https://www.kodak.com/content/products-brochures/Film/Basic-Photographic-Sensitometry-Workbook.pdf#page=8), H-740 (2006), 8.
[^cineon]: Eastman Kodak Company, [Conversion of 10-bit Log Film Data to 8-bit Linear or Video Data for the Cineon Digital Film System](https://avpres.net/pub/cineon_2_1.pdf#page=4), v2.1 (1995), 4. Glenn Kennel and David Snider, [Gray-Scale Transformations of Digital Film Data for Display, Conversion, and Film Recording](https://journal.smpte.org/periodicals/SMPTE%20Journal/102/12/6/07238748.pdf#page=3), SMPTE Journal 102 (1993), 1111.
[^kodak-range]: Eastman Kodak Company, [Scanning Recommendations for Extended Dynamic Range Camera Films](https://www.kodak.com/content/products-brochures/Film/Scanning-Recommendations-for-Extended-Dynamic-Range-Camera-Films-EN.pdf), 2021, 1–4.
[^kodak-lad]: Eastman Kodak Company, [KODAK Digital LAD Test Image: User’s Guide and Digital Recorder Calibration and Aims](https://www.kodak.com/content/products-brochures/Film/Users-Guide-and-Digital-Recorder-Calibration-and-Aims-H-387.pdf#page=5), H-387 (2011), 1, 5, table VII.
[^apd]: Society of Motion Picture and Television Engineers, [Academy Printing Density (APD)](https://pub.smpte.org/latest/st2065-2/st2065-2-2020.pdf#page=6), ST 2065-2:2020, §4.1.2–4.1.3, 6–7.
[^fadgi]: FADGI Still Image Working Group, [Technical Guidelines for Digitizing Cultural Heritage Materials](https://www.digitizationguidelines.gov/guidelines/FADGITechnicalGuidelinesforDigitizingCulturalHeritageMaterials_ThirdEdition_05092023.pdf#page=60), 3rd ed. (2023), §3.11, 60–63.
[^fadgi-metrics]: FADGI, [Technical Guidelines](https://www.digitizationguidelines.gov/guidelines/FADGITechnicalGuidelinesforDigitizingCulturalHeritageMaterials_ThirdEdition_05092023.pdf#page=61), §2.4.2–2.4.8, §3.11, 13–14, 60–63. See the table notes for provisional and informational criteria.
[^emva]: European Machine Vision Association, [EMVA Standard 1288, Release 4.0 Linear](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf), 2021, §2, §5–6.
[^diastor]: Barbara Flueckiger et al., [Investigation of Film Material–Scanner Interaction](https://diastor.ch/wp-content/uploads/2018/03/flueckigeretal_investigationfilmmaterialscannerinteraction_2018_v_1-1c.pdf#page=15), v1.1c (2018), 14–16, figs. 7–8.
[^fiaf]: FIAF Technical Commission, [The Digital Statement, Part II](https://www.fiafnet.org/is/2/E-Resources/Digital-Statement-part-II.html), §5.
[^plutino]: Alice Plutino et al., [“Tonal Distribution and Glare Assessment in Cinematographic Film Scanners”](https://link.springer.com/article/10.1007/s11760-025-04569-8), Signal, Image and Video Processing 19 (2025), 976, §5–6.
[^stlink]: STMicroelectronics, [ST-LINK/V2 in-circuit debugger/programmer for STM8 and STM32](https://www.st.com/resource/en/user_manual/um1075-stsw-link007.pdf#page=12), UM1075 Rev. 10 (2024), §4.2, tables 4–5.
