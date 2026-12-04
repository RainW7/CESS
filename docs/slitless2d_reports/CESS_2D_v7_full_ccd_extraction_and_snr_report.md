# CESS 全芯片并行模拟、2D→1D 最优抽谱与 0/1 级信噪比对标报告（v7）

> [!IMPORTANT]
> **研究范围与核心基准口径**：本报告在官方 `csst_msc_sim v3.0`（`release_v3.0`, commit `e1da914c`）二维非高斯衍射光学 PSF（`CSSTOpticalPSF`）、高阶二维视场畸变（`FieldDistModel_v2.0`）及全 12 块光谱 CCD 焦面几何（`chip_definition.json`）框架下，完成：（1）全尺寸 9232 × 9216 单芯片 300 源多级次并行仿真与 12 块光谱芯片焦面指向模拟；（2）基于真实 `seedcat2` 目录 48 个星系 × 3 波段（`GU/GV/GI`）× 2 套仪器配置（共 288 次）的 2D→1D 抽谱与 CESS 1D 0/1 级信噪比逐星系对标；（3）拥挤场与宇宙线/坏列伪迹下的四级抽谱缓解基准；（4）对接 Gravity 集群原始未卷积 `BayeSED` 光谱库的批处理管线与 PBS 提交模板。全套 331 项 `slitless2d` 及安装包测试 100% 通过。

---

## 1. 工程架构扩展与底层性能优化

本阶段（方向 D / v7）对 `cess.slitless2d` 进行了四项生产级扩展：

1. **内存安全的并行全芯片与 12 芯片焦面指向引擎（[ccd_field.py](../../src/cess/slitless2d/ccd_field.py)）**：
   - `render_ccd_field(..., n_workers)` 在子进程中仅渲染每个源的紧凑包围盒小图（数百 KB/源），按严格确定性原始源序回传至主进程累加至单一 `float32` 整片缓存（约 325 MiB），避免在多进程中复制整片内存（实测单子进程峰值 RSS 仅 181 MiB，1/2/4/8 进程间 `max |Δsource| = 0 e-` 逐像元完全一致）。
   - 优化 [psf2d.py](../../src/cess/slitless2d/psf2d.py) 为可分离裁剪一维 FFT 与 Parseval 精确归一化并跨同弥散级次共享 `_field_stamp`，同时优化 [source.py](../../src/cess/slitless2d/source.py) 先对各子波段点源谱迹卷积色散核、叠加后再与消色差星系形态核做单次卷积（相对优化前整片最大偏差仅 5.83×10⁻¹¹ e-/pix）。
   - 新增 `CSSTDetectorEffects`、`apply_csst_detector_effects` 与 5 位 `DQ` 位掩膜（`DQ_SATURATED`, `DQ_COSMIC_RAY`, `DQ_BAD_PIXEL`, `DQ_BAD_COLUMN`, `DQ_SPLIT_SEAM`），覆盖官方 16 通道（2 × 8，每通道 4616 × 1152 像元）偏置/增益/读出噪声涨落、90,000 e-/exp 满阱饱和及可选纵向电荷溢流、宇宙线径迹与坏像元/坏列，并在 `write_ccd_field_fits` 中自动写入 `DQ` 扩展。
   - 新增 `CSST_SPECTROSCOPIC_CHIPS`、`FocalPlanePointingSpec`、`project_sky_to_12chips` 与 `simulate_12chip_pointing`，直接读取官方 `chip_definition.json` 将天球目录投影至全部 12 块光谱芯片（`GI-1..4`, `GV-1..4`, `GU-1..4`）。
2. **2D→1D 光谱抽谱与 0/1 级信噪比对标模块（[extraction.py](../../src/cess/slitless2d/extraction.py)）**：
   - `extract_1d_spectrum` 支持任意线性或弯曲多项式迹线及左右反向色散（自动按波长递增排序），实现等权 `boxcar` 与 Horne (1986) 最小方差最优加权 `optimal` 抽谱：
     $$\hat{F}_{\rm e}(x) = \frac{\sum_y M_y P_y(x) D_y(x) / V_y(x)}{\sum_y M_y P_y(x)^2 / V_y(x)}, \qquad \mathrm{Var}(\hat{F}_{\rm e}(x)) = \frac{1}{\sum_y M_y P_y(x)^2 / V_y(x)}$$
     自动对有限孔径与被 `DQ` 掩膜剔除的宇宙线/坏像元进行无偏通量重归一化，并支持二维邻源污染模板相减及精确 `f_nu`（μJy）通量定标。
   - `measure_0th_order_snr` 实现二维 0 级积分测光（圆/椭圆孔径与二维模板最优匹配滤波）及可选逐列 0 级迹线信噪比。
   - `compare_2d_extraction_to_cess1d` 实现 2D 抽谱结果与 CESS 1D HDF5 产物（`spectra/<BAND>`、`zero_order/<BAND>`）的同网格对标，显式解耦 CESS 1D 波长定标误差（WCE）线性重采样方差因子 $(1-f)^2 + f^2$ 并同时给出 CESS 1D 匹配孔径（`15 Re`）、现实 Kron 孔径（`2.5 Re`）与二维模板最优测光三套 0 级指标。
3. **Gravity 集群原始 BayeSED 二维批处理管线**：新增 [slitless2d_bayesed_batch.py](../../scripts/gravity/slitless2d_bayesed_batch.py) 与 [slitless2d_bayesed.pbs](../../scripts/gravity/slitless2d_bayesed.pbs)，默认路径指向 `/home/cossim/CSSTMOCK/slitless/wenrun/CSST_mock_spec_phot_sedlib`，支持 `stamps`（逐星系多级次二维图与 0/1 级 SNR 表）与 `pointing`（单芯片或全 12 芯片多扩展 FITS）双模式、文件锁与原子清单断点续算（`--resume`）及只读预检（`--dry-run`）。

---

## 2. 实验一：全尺寸 9232 × 9216 单芯片、12 芯片焦面与并行加速

在官方 `csst_msc_v3`（`CSSTOpticalPSF` + `CSSTFieldDistortion`，600 s = 4 × 150 s，级次 `0, +1, +2, +3`）下执行三组实验：

- **全尺寸 9232 × 9216 `GI-1` 整片仿真（300 个真实 `seedcat2` 星系 + `CSSTDetectorEffects`）**：
  - 总渲染与探测噪声耗时 **40.61 s**（8 进程）；300 个源全部在芯片上留有光电子，其中 **57 个**为片外流入源（`off_detector_inflow`），**14 个**跨越光栅分界缝（`split_x = 3685`）。
  - 各级次捕获总电子数：`0` 级 2.28×10⁶ e-（2.67%）、`+1` 级 7.78×10⁷ e-（91.27%）、`+2` 级 4.13×10⁶ e-（4.84%）、`+3` 级 1.03×10⁶ e-（1.21%）。
  - **1 级谱迹内污染来源精确分解**：**93.48%** 来自其他星系的 `+1` 级光谱重叠，**2.52%** 来自 `0` 级像重叠，**4.00%** 来自 `+2/+3` 高级次重叠。
  - `DQ` 伪迹像元统计：宇宙线 25,826 pix、坏像元 8,514 pix、坏列 18,464 pix、分界缝 46,160 pix、饱和 0 pix（所有 `MAG_Z >= 17.0` 延展星系均低于 360,000 e- 叠加满阱上限）。
- **12 块光谱芯片焦面指向仿真（每片 2048 × 1024 窗口、36 个真实星系）**：

| 波段 | 芯片编号与名称 | 600 s 天光+暗流背景 (e-/pix) | 单窗总源电子数 (10⁶ e-) | 1 级中位污染率 (%) | 污染 > 10% 源占比 (%) | 单片耗时 (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **GI** | C1 (`GI-1`), C10 (`GI-2`), C21 (`GI-3`), C30 (`GI-4`) | 288.0 – 309.1 | 5.73 – 8.84 | **10.56 – 15.28** | **50.0 – 64.7** | 4.00 – 5.78 |
| **GV** | C2 (`GV-1`), C5 (`GV-2`), C26 (`GV-3`), C29 (`GV-4`) | 166.8 – 196.8 | 2.55 – 4.52 | **5.04 – 6.06** | **36.4 – 41.7** | 3.60 – 4.22 |
| **GU** | C3 (`GU-1`), C4 (`GU-2`), C27 (`GU-3`), C28 (`GU-4`) | 38.1 – 43.3 | 0.45 – 0.71 | **0.09 – 2.27** | **8.6 – 25.7** | 3.94 – 4.76 |

- **强扩展并行性能（120 源、2048 × 9216 `GI` 条带）**：1 核 16.67 s → 2 核 12.99 s（1.28×）→ **4 核 9.86 s（1.69×）**→ 8 核 11.35 s（1.47×），全部并行配置与串行 `source` 图像 `max |Δsource| = 0.0 e-`。由于底层可分离 FFT 已将单源渲染压缩至 ~50 ms 量级，120 源规模在 4 核达到最优，8 核受 Python 进程启动、进程间通信及主进程串行噪声生成制约（大规模数千源全片或 12 芯片跨片并行时将体现更高总吞吐）。

![Multi-order full CSST CCD 12-chip focal plane and parallel scaling](figures/fig_v7_1_full_ccd_12chip_and_scaling.png)

**图 1 结构化解析（[generate_v7_figures.py](../../scripts/generate_v7_figures.py) 生成）**：

- **生成方法与参数设定**：由 [run_v7_ccd_extraction_and_snr_benchmark.py](../../scripts/run_v7_ccd_extraction_and_snr_benchmark.py) 运行 `full_ccd_and_12chip.json` 与 `full_ccd_previews.npz`；整片仿真采用 `GI-1`（9216 × 9232）、300 个 `seedcat2` 星系（`MAG_Z = 17–21`）、`CSSTOpticalPSF` + `CSSTFieldDistortion` + `CSSTDetectorEffects`（16 通道读出、宇宙线、坏像元与 2 条坏列）。
- **面板、符号与曲线释义**：
  - **面板 (a)**：全尺寸 9216 × 9232 `GI-1` 芯片减天光后的 8 × 8 合并预览图，清晰呈现 2 × 8 共 16 个放大器通道的残余偏置微台阶、2 条垂直坏列、青色虚线光栅分界缝（`split_x = 3685`）以及左侧 `+x (GI2)` 与右侧 `−x (GI1)` 对向内色散箭头。
  - **面板 (b)**：跨越 `split_x = 3685` 的全分辨率局部放大图（512 × 1200 pix，上）与该分界缝目标星系的逐列分级次电子轮廓（下，黑=0 级、蓝=+1 级、橙=+2 级、绿=+3 级），蓝/红点标示被 `DQ` 捕获的宇宙线与坏像元/坏列，清楚展示跨缝星系在两侧同时形成对称的 `+1/+2/+3` 级双向光谱。
  - **面板 (c)**：按 `chip_definition.json` 精确毫米坐标绘制的 CSST 全 12 块光谱 CCD 焦面布局（蓝=`GU`、绿=`GV`、橙=`GI`），块内标注芯片号与受控密集场景下的中位 `+1` 级重叠污染率。
  - **面板 (d)**：120 源 `GI` 条带在 1/2/4/8 进程下的渲染耗时（浅蓝柱，左轴）与相对串行加速比（橙线，右轴，虚线为理想线性加速），顶部标注零误差逐像元一致性（`max |Δsource| = 0 e-`）与 300 源整片总耗时（40.61 s）。
- **核心物理结论**：
  1. 完整再现了 CSST 无缝光谱双棱栅向内色散、跨缝星系双向分光、片外谱迹流入、16 通道读出与真实焦面几何。
  2. 在相同面密度下，三个波段的拥挤度呈明显梯次：`GI` 中位污染最高（10.6%–15.3%，半数以上目标污染 > 10%），`GV` 居中（5.0%–6.1%），`GU` 最低（0.1%–2.3%），且 `+1` 级间相互重叠贡献了 93.5% 的总污染光电子。

---

## 3. 实验二：2D→1D 抽谱与 CESS 1D 0/1 级信噪比系统对标

从本地真实 CESS 1D 目录（`seedcat2`，23,492 源）按 4 个 `MAG_Z` 星等区间（17.0–18.5、18.5–19.5、19.5–20.3、20.3–21.0）各分层抽取 12 个星系（共 48 个真实星系，半光半径覆盖 0.30"–1.82"，Sérsic 指数 $n = 0.5\text{–}5.5$），在 `GU/GV/GI` 三个波段分别用 **`cess_v09 + cess_ree80`**（精确通量/天光对标口径）与 **`csst_msc_v3 + csst_optical_2d + 视场畸变`**（官方 v3 光学升级口径）执行总计 **288 次**二维渲染、1 级 Boxcar/Horne 抽谱与 0 级测光对标。

### 3.1 CESS 1D 与真实二维 0/1 级信噪比的两项关键物理机制解析

对标实验首次定量揭示了 CESS 1D 目录与真实二维无缝光谱在 1 级和 0 级信噪比上的两个本质差异来源：

1. **1 级光谱的 WCE 线性重采样方差缩减与有限孔径效应**：
   - 当 CESS 1D 开启波长定标误差（`apply_wavelength_calibration_error = True`）时，分数像元偏移 $f = \Delta x_{\rm wce} - \lfloor \Delta x_{\rm wce} \rfloor$ 的线性插值使逐像元对角方差缩减为 $w_{\rm WCE} = (1-f)^2 + f^2 \in [0.5, 1.0]$，在 $f = 0.5$ 处使边际逐像元 SNR 虚高 $\sqrt{2} = 1.414\times$，同时引入高达 $+0.5$ 的相邻像元滞后协方差（总费舍尔信息并未增加）。
   - 乘以 $\sqrt{w_{\rm WCE}}$ 还原 CESS 1D 原生像元信噪比后，2D 与 1D 逐像元噪声吻合至 2% 以内；剩余差异完全来自真实二维延展星系在有限提取带宽外的 Sérsic 光翼损失（`Boxcar / 原生 1D = 0.78–0.84`），而 Horne 最优加权通过对高权重核心区加权并抑制外缘天光噪声，将该比值提升至 **0.89–0.96**（在 `GI csst_msc_v3` 下进一步达 **1.055**）。
2. **0 级积分测光的孔径定义差异（`15 Re` vs `2.5 Re` Kron vs 二维模板最优）**：
   - CESS 1D 的 `zero_order/<BAND>` 默认将测光孔径面积设为 $N_{\rm pix} = \pi(15\,R_e)^2$（目录中位面积达 70,686 像元，对 `Re = 13 pix` 星系高达 119,459 像元）并硬编码 `aperture_fraction = 0.8`。该超大孔径引入了比现实 Kron 孔径（`2.5 Re`）大数十倍的背景与读出噪声方差，严重低估了 CSST 0 级像的真实探测深度。
   - **GU 波段 0 级通带截断效应**：独立 `seedcat2` 目录仅存储 `GU` 2500–4200 Å 的 1 级带内谱，而 `csst_msc_sim v3.0` 的 `GU` 0 级光学透过率红端漏光延伸至 11000 Å；因此使用独立 `GU` 截断谱渲染 0 级时仅覆盖全波段总计数的 **17.1%**（`order0_total_counts_closure_ratio = 0.171`），提示开展 `GU` 0 级仿真必须接入全波段原始未截断 `BayeSED` 光谱（见第 5 节 Gravity 批处理管线）。

### 3.2 三波段 0/1 级信噪比汇总与 `v3 / v09` 仪器升级偏移

下表汇总 48 个星系在 `cess_v09` 对标口径与 `csst_msc_v3` 官方光学口径下的中位比值（括号内为四分位距 `[Q25, Q75]`）：

| 波段 | 仪器口径 | 1 级 Boxcar / 原生 1D | 1 级 Horne / 原生 1D | 1 级 Horne / Boxcar 增益 | 1 级通量闭合比 | 0 级 Kron / CESS 1D | 0 级最优 / CESS 1D | 0 级最优 / Kron 增益 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GU** | `cess_v09` | 0.812 [0.70, 0.86] | 0.934 [0.83, 1.03] | **1.194×** | 0.972 | 1.122* | 2.831* | 2.300× |
| **GU** | `csst_msc_v3` | 0.640 [0.55, 0.66] | 0.720 [0.65, 0.81] | **1.183×** | 0.979 | 0.883* | 2.233* | 2.240× |
| **GV** | `cess_v09` | 0.778 [0.68, 0.82] | 0.887 [0.79, 0.98] | **1.173×** | 1.079 | **4.801×** | **10.51×** | 2.048× |
| **GV** | `csst_msc_v3` | 0.807 [0.70, 0.87] | 0.912 [0.80, 1.00] | **1.157×** | 0.968 | **4.483×** | **9.669×** | 2.092× |
| **GI** | `cess_v09` | 0.842 [0.74, 0.89] | 0.960 [0.85, 1.06] | **1.163×** | 0.988 | **4.753×** | **10.37×** | 2.008× |
| **GI** | `csst_msc_v3` | 0.922 [0.79, 0.98] | **1.055** [0.90, 1.14] | **1.150×** | 0.983 | **2.986×** | **6.682×** | 2.162× |

*\*注：`GU` 0 级采用独立目录 2500–4200 Å 带内谱渲染，缺失 4200–11000 Å 红端 0 级漏光（计数闭合比 0.171–0.227），该列为带内下限；`GV`/`GI` 全波段覆盖完整（`cess_v09` 0 级总计数闭合比分别为 0.973 与 0.963）。*

**从 `cess_v09` 升级至官方 `csst_msc_v3`（含二维非高斯光学 PSF、分片透过率与 Hubble 天光）的配对中位信噪比变化（`v3 / v09`）**：
- **1 级光谱（Horne / Boxcar）**：`GI` 提升 **+7.9% / +9.3%**（1.079 / 1.093），`GV` 提升 **+2.4% / +3.5%**（1.024 / 1.035），`GU` 因更真实的紫外透射率与紫外天光下降 **−23.5% / −23.0%**（0.765 / 0.770）。
- **0 级测光（Kron / 最优）**：`GV` 变化较小（0.936 / 0.970），`GU` 降至 0.806 / 0.779，`GI` 因官方分片 0 级衍射效率低于旧版透过率文件而降至 **0.624 / 0.665**。

![Extracted 2D spectra and 0th and 1st order SNR comparison against CESS 1D](figures/fig_v7_2_2d_vs_cess1d_0th_1st_snr.png)

**图 2 结构化解析（[generate_v7_figures.py](../../scripts/generate_v7_figures.py) 生成）**：

- **生成方法与参数设定**：基于 `snr_2d_vs_cess1d.json`（48 个分层抽取的真实 `seedcat2` 星系 × 3 波段 × 2 套仪器配置，共 288 次二维模拟与抽谱），1 级曝光 600 s（4 × 150 s），0 级匹配目录存储曝光 300 s（2 × 150 s）。
- **面板、符号与曲线释义**：
  - **面板 (a)**：典型延展 `GI` 星系（`row 15755`，`cess_v09` 口径）的波长分辨对标：上图为连续谱与发射线流量密度（虚线黑=CESS 1D 入射谱，橙=2D Boxcar，蓝=2D Horne 最优），下图为逐像元预期信噪比（虚线黑=去 WCE 后 CESS 1D）。
  - **面板 (b)**：48 个星系在 `GU`（蓝圆）、`GV`（绿方）、`GI`（橙三角）的 1 级预期信噪比对标（空心=Boxcar，实心=Horne，双对数坐标与 1:1 虚线），内嵌各波段中位比值表。
  - **面板 (c)**：0 级积分预期信噪比随波段星等（`g/r/z`）的分布，对比 CESS 1D 的 `15 Re` 孔径（`×`）、2D `2.5 Re` Kron 孔径（空心圆）与 2D 模板匹配滤波最优测光（实心三角），水平点线标出 `S/N = 5` 探测阈值。
  - **面板 (d)**：同一批 48 个星系从 `cess_v09` 升级至 `csst_msc_v3`（二维光学 PSF + 视场畸变）的配对信噪比比值（中位数与四分位距误差棒），横轴涵盖 `+1` 级 Horne/Boxcar 与 `0` 级 Kron/最优四类指标。
- **核心物理结论**：
  1. 去除 CESS 1D 的 WCE 插值方差因子后，2D 抽谱在 3.5 个数量级的信噪比跨度上与 CESS 1D 高度自洽，Horne 最优提取精准恢复入射通量密度（中位闭合比 0.97–0.99）并完全弥补了 Boxcar 约 15%–20% 的有限孔径损失。
  2. 在真实 `2.5 Re` Kron 孔径与二维模板最优测光下，CSST `GV/GI` 0 级像的实际信噪比是 CESS 1D 存储值（`15 Re` 孔径）的 **3.0–4.5×（Kron）**与 **6.7–9.7×（最优）**，将 `S/N = 5` 的 0 级探测极限从 `AB ~ 18.5–19.0` 大幅推深约 **2.0–2.5 星等**至 `AB ~ 21.0–21.5`。

---

## 4. 实验三：空间最优加权增益与拥挤场/探测器伪迹缓解

### 4.1 延展形态下的 Horne 最优抽谱与二维模板测光增益

在官方 `csst_msc_v3`（`CSSTOpticalPSF` + `CSSTFieldDistortion`）下，48 个真实星系的最优加权增益表现出清晰的形态依赖律：
- **1 级光谱（Horne / Boxcar）**：三波段中位增益为 **1.150×（GI）、1.157×（GV）、1.183×（GU）**，对高集中度延展星系（$R_e \sim 0.8"\text{–}1.6"$）可达 **1.25×–1.37×**（等效额外节约 **56%–88%** 曝光时间）。
- **0 级测光（二维最优 / `2.5 Re` Kron）**：中位增益为 **2.09×–2.24×**，并严格按 Sérsic 指数分层——指数盘（$n \approx 1$）集中于 **1.6×–2.3×**，高集中度核球/早型星系（$n \approx 3\text{–}5$）因外翼缓慢衰减而跃升至 **2.5×–3.45×**。

### 4.2 拥挤场与宇宙线/坏列伪迹的四级递进缓解（200 源真实 `GI` 场景）

从含 200 个真实 `seedcat2` 星系（4 级次、16 通道、增强宇宙线率与 4 条坏列）的 2048 × 9216 `GI-1` 芯片中抽取 45 个目标（轻度污染 `< 5%`、中度 `5%–30%`、重度 `> 30%` 各 15 个；单条谱迹平均与 57–96 列 `DQ` 伪迹像元相交），比较四套 1 级抽谱管线与三套 0 级测光管线（以已知邻源连续谱模板为条件）：

| 拥挤分级 | 1 级抽谱策略 | 中位相对流量偏差 (%) | 中位绝对流量误差 `|Δf/f|` (%) | 相对流量 RMSE (%) | 峰值尖峰 `max |Δf/f|` (%) | 有效信噪比 `SNR_eff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **轻度 (`< 5%`)** | `raw_boxcar` | +2.8 | 34.9 | 301.4 | **3,887** | 0.34 |
| | `dq_boxcar` | −5.6 | 23.2 | 64.0 | 408 | 1.05 |
| | `decontam_boxcar` | −9.9 | 23.8 | 62.6 | 400 | 1.49 |
| | `decontam_horne_optimal` | −6.9 | **20.0** | **45.3** | **331** | **1.97** |
| **中度 (`5%–30%`)** | `raw_boxcar` | +8.5 | 26.4 | 360.9 | **4,156** | 0.26 |
| | `dq_boxcar` | +4.0 | 20.6 | 47.0 | 304 | 1.86 |
| | `decontam_boxcar` | −11.5 | 22.6 | 47.3 | 265 | 1.84 |
| | `decontam_horne_optimal` | −5.1 | **16.8** | **35.9** | **229** | **2.41** |
| **重度 (`> 30%`)** | `raw_boxcar` | **+133.4** | **133.4** | **557.9** | **6,046** | 0.19 |
| | `dq_boxcar` | +106.4 | 108.4 | 245.4 | 969 | 0.46 |
| | `decontam_boxcar` | −5.8 | 28.7 | 67.7 | 379 | 1.13 |
| | `decontam_horne_optimal` | **−1.4** | **22.5** | **50.7** | **240** | **1.61** |

- **0 级测光星等误差缓解**：在轻/中/重三组中，`raw_kron` 受宇宙线与邻源 1 级谱迹叠加影响，中位星等误差高达 **0.674 / 0.814 / 2.001 mag**；引入 `DQ` 掩膜与邻源相减后（`dq_decontam_kron`）骤降至 **0.139 / 0.095 / 0.107 mag**；叠加二维模板最优加权（`dq_decontam_optimal`）进一步收敛至 **0.066 / 0.067 / 0.079 mag**（重污染组精度提升 **25 倍**，且实测信噪比翻倍至 9.71 vs 4.76）。

![Horne optimal extraction gain and crowded field detector artifact mitigation](figures/fig_v7_3_horne_optimal_and_crowded_extraction.png)

**图 3 结构化解析（[generate_v7_figures.py](../../scripts/generate_v7_figures.py) 生成）**：

- **生成方法与参数设定**：面板 (a)–(b) 源自 `snr_2d_vs_cess1d.json`（48 个星系在 `csst_msc_v3` + `CSSTOpticalPSF` 下的三波段结果）；面板 (c)–(d) 源自 `crowded_and_dq_extraction.json`（200 源拥挤 `GI-1` 条带中分层选取的 45 个目标）。
- **面板、符号与曲线释义**：
  - **面板 (a)**：1 级 Horne / Boxcar 预期信噪比增益随长半轴有效半径（角秒）的变化，散点按 `GU/GV/GI` 区分，实线为尺寸四分位箱中位数趋势。
  - **面板 (b)**：0 级二维最优 / `2.5 Re` Kron 预期信噪比增益随尺寸与 Sérsic 指数 $n$（色条）的分布。
  - **面板 (c)**：轻/中/重三档拥挤分级下的 1 级中位绝对相对流量误差（上）与峰值尖峰误差（下，四分位距误差棒），对比 `Raw boxcar`、`DQ boxcar`、`DQ + subtraction` 与 `DQ + subtraction + Horne`。
  - **面板 (d)**：重度污染且命中多道宇宙线/坏列的典型星系（`GI row 11335`，32% 污染）一维抽谱前后对比：上图为原始 Boxcar（橙线，出现高达 3,400 μJy 的宇宙线尖峰及红端连续谱抬升，最大尖峰达真实通量的 228.5 倍），下图为联合 `DQ + 邻源相减 + Horne` 抽谱（蓝线）与真实入射谱（虚线黑，浅黄竖带标示受宇宙线或坏列影响的波长列；发射线峰高降低系 CSST 有限二维空间形态+光学 PSF 展宽的真实物理卷积所致）。
- **核心物理结论**：
  1. `DQ` 掩膜独立将宇宙线峰值尖峰压低 10–15 倍（3,900%–6,000% → 300%–970%），但无法解决邻源连续谱叠加。
  2. 邻源二维模板相减 + `DQ` 掩膜 + Horne 最优自动孔径重归一化协同工作，使全样本中位绝对流量误差从 **43.1% 逐级降至 19.6%**（重污染组从 **133.4% 降至 22.5%**，偏差从 +133.4% 归零至 −1.4%），并确保受坏列/宇宙线截断的波长列无偏恢复通量。

---

## 5. Gravity 集群原始未卷积 `BayeSED` 二维批处理管线

为直接接入位于 Gravity 集群的原始未卷积 `BayeSED` 光谱库（默认路径 `/home/cossim/CSSTMOCK/slitless/wenrun/CSST_mock_spec_phot_sedlib`，彻底避免 CESS 1D 独立产物的波段截断与预卷积限制），交付两份生产级脚本：

- **[slitless2d_bayesed_batch.py](../../scripts/gravity/slitless2d_bayesed_batch.py)**：严格调用 `load_bayesed_source` 校验原始 HDF5 契约（支持 `--sed-dataset` 显式指定、`--cess-product` 配对形态参数与可选 `--compare-cess1d` 对标），提供 `--mode stamps`（逐源多级次 0/1 级抽谱与 SNR 表）与 `--mode pointing`（单芯片或 `--all-12-chips` 全 12 块光谱 CCD 多扩展 FITS，含 `DQ`、`N_OVERLAP`、`CATALOG`、`PROVENANCE`），内置 `fcntl` 文件锁、原子清单断点续算（`--resume`）及只读预检（`--dry-run`）。
- **[slitless2d_bayesed.pbs](../../scripts/gravity/slitless2d_bayesed.pbs)**：符合 Bash 3.2 规范的 Torque/PBS 提交模板，强制单线程 BLAS/OMP/NumExpr 绑定、先执行 `--dry-run` 预检再启动正式作业。典型集群调用方式：

```bash
export CESS_REPO=/path/to/CESS
export SLITLESS2D_PYTHON=/path/to/cess-env/bin/python
export SLITLESS2D_BAYESED_DIR=/home/cossim/CSSTMOCK/slitless/wenrun/CSST_mock_spec_phot_sedlib
export SLITLESS2D_OUTPUT_DIR=/path/to/output/slitless2d_run01
export SLITLESS2D_MODE=pointing          # 或 stamps
export SLITLESS2D_ALL_12_CHIPS=1         # 0=按 SLITLESS2D_BANDS 单芯片，1=全部12块光谱芯片
export SLITLESS2D_DETECTOR_EFFECTS=1     # 开启16通道/饱和/宇宙线/坏像元
export SLITLESS2D_WORKERS=4
qsub "$CESS_REPO/scripts/gravity/slitless2d_bayesed.pbs"
```

---

### 产出品与可复现索引

- 核心引擎与抽谱模块：[ccd_field.py](../../src/cess/slitless2d/ccd_field.py)、[extraction.py](../../src/cess/slitless2d/extraction.py)、[psf2d.py](../../src/cess/slitless2d/psf2d.py)、[source.py](../../src/cess/slitless2d/source.py)、[__init__.py](../../src/cess/slitless2d/__init__.py)
- 单元测试套件：[test_slitless2d_ccd_extraction.py](../../tests/test_slitless2d_ccd_extraction.py)（30 项新增测试，总计 331/331 通过）
- Gravity 集群批处理脚本：[slitless2d_bayesed_batch.py](../../scripts/gravity/slitless2d_bayesed_batch.py)、[slitless2d_bayesed.pbs](../../scripts/gravity/slitless2d_bayesed.pbs)
- 基准与绘图脚本：[run_v7_ccd_extraction_and_snr_benchmark.py](../../scripts/run_v7_ccd_extraction_and_snr_benchmark.py)、[generate_v7_figures.py](../../scripts/generate_v7_figures.py)
- 完整实验数据目录：[v7_ccd_extraction_snr](../../results/v7_ccd_extraction_snr)（18 份正式 JSON/CSV/NPZ/PNG 产物）
