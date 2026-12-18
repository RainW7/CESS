# CESS v1.1.0 发布说明

[English](RELEASE_NOTES_v1.1.0.md) | 简体中文

**CESS v1.1.0** 是面向**一维高速无缝光谱模拟器（`cess`）**与**二维多级次/星系动力学正演引擎（`cess.slitless2d`）**的全面物理定标、数值精度与性能升级版本，同时完整保持与 `v1.0.0` 默认配置（`legacy_v10`）及 HDF5 schema 3.0 产物的 100% 向后兼容。

---

## v1.1.0 核心亮点

### 1. 一维高速模拟器物理定标与提速（`--preset csst_1d_v11`）
- **对齐官方 `csst_msc_sim v3.0` 一维仪器基准**：新增预设 `csst_1d_v11`（命令行 `--preset csst_1d_v11`，Python `load_config(preset="csst_1d_v11")`；原 `v1.0.0` 默认保留为 `legacy_v10`），全面对齐色散（`GU/GV/GI = 4.145 / 5.823 / 9.216 Å/pix`）、Chip-1 v3.0 透过率（含负值样条振铃保护）、官方 `sky_emiss_hubble_50_50_A.dat` 天光背景（`V = 22.31 AB`）、读出噪声 `4.5 e-/exp` 及 5 级次（`0, +1, +2, -1, -2`）弥散天光（与二维 `csst_msc_v3` 吻合至 `< 0.0003%`）。
- **连续矢量化 MGE 形态展宽（`src/cess/morphology/fast_mge.py`）**：以 42.5 KB 连续 Sérsic MGE 表（覆盖 `0.5 <= n <= 8.0`，径向 L1 误差 `<= 4.09e-5`、条带核一致至 `9.77e-15`，单源耗时 `0.21–0.42 ms`）取代旧版 97.87% 退化为各向同性高斯的 `widthlib/heightlib` 查表库。
- **1D Horne (1986) 最优抽谱与边缘缓冲**：实现自适应条带宽度、1D Horne 反方差加权抽谱（相对 Boxcar S/N 提升 `+22.4%`，与二维 Horne 同源流量/S/N 闭合在 `0.27%–2.5%` 内）、含读出噪声的局部天光方差修正，以及边缘填充卷积（真实星系有效科学像元达 `100.00%`）。
- **修复宽带（`NUV..y`）与 0 级测光孔径模型**：采用精确 Hoyt-CDF 椭圆 Kron 孔径（`mge_elliptical_aperture_fraction`）配合全探测器 5 级次天光与 4 次曝光 0 级合成，恢复宽带极限深度 `+2.27–2.35 mag`、0 级 S/N 提升 `7.8–10.4×`（与二维 Kron 闭合 `< 0.44%`）。
- **反方差加权匹配滤波发射线管线（`src/cess/lines/matched_filter.py`）**：覆盖 `GU / GV / GI` 全部三波段并支持 10 条原子发射线强制测量，实测将 `GI` 假阳性率由 `88.7%` 压至 `0.0%`、`GV` 由 `94.6%` 压至 `5.3%`、`GU` 符号翻转由 `9.0%` 压至 `0.0%`。
- **统一物理形态、WCE、黄道光与工程性能**：连续对数正态 van der Wel+2014 `R_maj(M*, z)`、`n` 耦合三维 `b/a` 及 Tractor 透传（`src/cess/morphology/physical.py`）；加噪前光子守恒 `wavelength_shift` WCE；逐波段独立掩膜 `per_band`；可选 J2000 `ecliptic_zodiacal` 黄道光；CODATA 2018 常数；单次融合多波段卷积（全效应较 `legacy_v10` 提速 `1.95×`、HDF5 缩小 `52.1%`）；新增兼容连续谱基底+独立发射线表与 Tractor 列的 `ModernCatalogAdapter`（`src/cess/io/catalog_adapter.py`）。

### 2. 二维无缝光谱与星系动力学引擎升级（`cess.slitless2d`）
- **原生低指数 Sérsic（`0.2 <= n <= 8.0`）与 DR9 Tractor 接入（强制 `REX`/`PSF` 倾角解耦）**：低 `n` 核区径向变量积分；`parse_tractor_morphology` 去除人工 `4 pix` 尺寸地板，强制解耦圆形约束 `REX`（`q = 1`）与未分辨 `PSF` 的形态圆度与运动学倾角（并同步集成至 `assign_tully_fisher_kinematics` 与 `load_cess_1d_source`）。
- **广义谱线复合体与独立形态尺度解耦**：新增 `Halpha_NII_SII`（`[S II] λλ6716,6731`）与 `line_complex_specs`，以命名谱线替换硬编码 3 线索引，支持自由有界 `fit_nii_ratio` / `fit_sii_ratio`；显式解耦 `(re_star_pixel, re_gas_pixel, rt_pixel)` 并将连续 `R_t/R_e` 边界放宽至 `[0.15, 3.0]`；`simulate_parametric_galaxy` 支持含静止系巴尔末吸收的连续谱。
- **生产级盲 `(Δx_j, Δy_j, v_sys)` 对准拟合器（`src/cess/slitless2d/recentering.py`）**：修复 `hypot(1, slope)` 色散速度矢量归一化并支持弯曲径迹 `PolynomialGeometry`；实现 Keys 三次亚像素平移、`±1,800 km/s` 正负粗到精搜索 + 阻尼联合 Gauss–Newton 求解、Schur 补边缘化协方差传递，以及快速模板库（`fit_blind_recentered_profile`）与连续非线性（`fit_kinematics_2d` / `fit_multiroll_kinematics_2d`）双后端。
- **联合校准选择判据 `Q(D, W, Z_soft)`、多峰诊断与标准化统计（`src/cess/slitless2d/diagnostics.py`）**：`SelectionRule` 默认强制有限视角不一度 `D` 与确定符号内部区间（`lo * hi > 0`），严格拦截持久化优化器失败/早停标志；新增四队列联合标定器 `calibrate_selection_rule`、`detect_multimodal_profile`、三分母分离统计 `summarize_kinematics_population`（含 sign-aligned 速度偏差与 Wilson 95% 区间）、共同 `Q` 子集比较 `compare_methods_common_q` 与浮点规范 SHA-256 `deterministic_rng`。
- **稠密与多尺度共享发射图求解器（`src/cess/slitless2d/emission_map.py`）**：支持 `dense`（177 节点）、`hybrid_multiscale`（203 节点）与 `coarse_26` 基底，配多起点交替正则化非负最小二乘（`fit_shared_emission_map`）、精确 `EDF` 追踪与 Schur 协方差（配对 GI 强团块盘约 `1.9 s` 收敛）。
- **多历元 `GV + GI` 联合模块、深场 `AB <= 24` 拥挤与 `FieldDistModel_v2.0` 标称畸变定标**：新增先验几何过滤 `select_valid_band_exposures`、精确相加 `χ²` 且支持单波段自动回退与 `Hα/[O III]` 失配诊断的 `fit_multiband_kinematics_2d`，以及独立联合 FPR 校准 `calibrate_multiband_fpr`（`src/cess/slitless2d/multiband.py`）；新增覆盖 `AB <= 24` 含发射线星系与 `1/sin|b|` 银纬恒星的 `generate_realistic_crowding_field`；新增锚定随包 `FieldDistModel_v2.0.pickle` 的 `measure_nominal_distortion_residuals` / `nominal_distortion_perturbation`，与 `stress_test_distortion_perturbation` 严格隔离。

---

## 从 v1.0.0 升级说明
- 默认 `load_config()`（`emulator_parameters.json`）与 `v1.0.0` 保持 100% 比特兼容（别名 `preset="legacy_v10"`）；命令行传入 `--preset csst_1d_v11` 或 Python 调用 `load_config(preset="csst_1d_v11")` 即可启用全部 v1.1.0 一维升级。
- 在集群运行 `scripts/gravity/preflight.sh` 或 `catalogue_array.py` 时，请将环境变量更新为 `CESS_EXPECTED_VERSION=1.1.0`。
