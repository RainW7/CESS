# CESS 版本变更记录

[English](CHANGELOG.md) | [简体中文](CHANGELOG_zh-CN.md)

## v1.1.0 (2026-12-18)

面向**一维高速模拟器（`cess`）**与**二维星系动力学引擎（`cess.slitless2d`）**的全面物理定标、数值精度与性能升级版本，完整保持 `v1.0.0` 默认配置（`legacy_v10`）100% 向后兼容。

### 一维高速模拟器升级（`--preset csst_1d_v11`）
- **对齐官方 `csst_msc_sim v3.0` 一维仪器预设（`csst_1d_v11`）**：定常色散网格（`GU/GV/GI = 4.145 / 5.823 / 9.216 Å/pix`）、Chip-1 v3.0 透过率、官方 `sky_emiss_hubble_50_50_A.dat` 天光（`V = 22.31 AB`）、`read_noise = 4.5 e-/exp` 与 5 级次（`0, +1, +2, -1, -2`）弥散天光（与二维 `csst_msc_v3` 吻合至 `< 0.0003%`）。
- **连续矢量化 MGE 形态与 1D Horne 最优抽谱**：以 42.5 KB 连续 Sérsic MGE 表（`0.5 <= n <= 8.0`，`src/cess/morphology/fast_mge.py`）取代旧版 4D 查表库；新增自适应条带宽度、1D Horne (1986) 反方差加权抽谱（S/N 提升 `+22.4%`，与 2D 闭合在 `0.27%–2.5%`）、含读出噪声的天光方差与边缘填充卷积（有效科学像元 `100%`）。
- **测光、三波段匹配滤波发射线与物理先验**：精确 Hoyt-CDF 椭圆 Kron 宽带（`NUV..y`，深度恢复 `+2.27–2.35 mag`）与 4 曝光 0 级测光（S/N 提升 `7.8–10.4×`）；覆盖 `GU/GV/GI` 的反方差加权匹配滤波发射线探测与 10 条强制原子线表（`src/cess/lines/matched_filter.py`）；连续 van der Wel+2014 `R_maj(M*, z)`、`n` 耦合三维 `b/a` 与 Tractor 透传（`src/cess/morphology/physical.py`）；光子守恒 `wavelength_shift` WCE；`per_band` 独立掩膜；可选 J2000 `ecliptic_zodiacal` 黄道光；CODATA 2018 常数；单次融合多波段卷积（提速 `1.95×`、HDF5 缩小 `52.1%`）；新增 `ModernCatalogAdapter`（`src/cess/io/catalog_adapter.py`）。

### 二维无缝光谱与星系动力学升级（`cess.slitless2d`）
- **低指数 Sérsic（`0.2 <= n <= 8.0`）、Tractor 形态接入与 `REX`/`PSF` 倾角解耦**：低 `n` 核区径向积分；`parse_tractor_morphology` 去除人工 PSF 尺寸地板并强制解耦 `REX`/`PSF` 倾角（`catalog_link.py`、`forecast.py`、`presets.py`）。
- **广义谱线复合体与 `(Re_star, Re_gas, Rt_phys)` 解耦**：新增 `Halpha_NII_SII`（`[S II] λλ6716,6731`）、命名谱线索引、自由有界 `fit_nii_ratio`/`fit_sii_ratio`、放宽连续 `R_t/R_e` 至 `[0.15, 3.0]`、显式报告 `v2re_star_km_s`/`v2re_gas_km_s` 及巴尔末吸收连续谱。
- **生产级盲 `(Δx_j, Δy_j, v_sys)` 对准（`recentering.py`, `kinematics.py`）**：补齐 `hypot(1, slope)` 与弯曲径迹色散速度矢量、Keys 三次亚像素平移、`±1,800 km/s` 正负粗到精搜索 + 阻尼联合 Gauss–Newton 求解、Schur 补边缘化协方差传递及模板库/连续非线性双后端。
- **联合标定 `Q(D, W, Z_soft)`、标准化统计与稠密共享发射图（`diagnostics.py`, `emission_map.py`）**：强制有限视角不一度 `D` 与符号确定区间（`lo * hi > 0`），持久化拦截优化器失败/早停，四队列联合标定 `calibrate_selection_rule`、`detect_multimodal_profile`、三分母分离统计 `summarize_kinematics_population` + sign-aligned 偏差 + `compare_methods_common_q`、浮点规范 SHA-256 `deterministic_rng`，以及 177 节点 `dense` / 203 节点 `hybrid_multiscale` 多起点正则化 NNLS 共享发射图（`fit_shared_emission_map`）。
- **多历元 `GV + GI` 自动回退、深场 `AB <= 24` 拥挤与 `FieldDistModel_v2.0` 标称畸变定标（`multiband.py`, `crowding.py`, `distortion.py`）**：先验几何过滤选曝光、独立振幅精确相加 `χ²` 与单波段自动回退、`Hα/[O III]` 动力学失配诊断、独立 `calibrate_multiband_fpr`、`AB <= 24` 含发射线星系 + `1/sin|b|` 银纬恒星拥挤生成器，以及锚定随包 `FieldDistModel_v2.0.pickle` 的标称畸变残差（与容差压力测试严格隔离）。

---

## v1.0.0 (2026-12-04)

重大里程碑版本：在保持原有一维大样本模拟器（`cess`）完全兼容的基础上，正式集成**二维多级次无缝光谱正演建模、展源星系运动学恢复、全芯片/12 芯片指向模拟与 2D→1D 最优光谱提取引擎（`cess.slitless2d`）**。

### 新增二维无缝光谱引擎 (`cess.slitless2d`)
- **官方 CSST MSC v3.0 定标资源**：在 `src/cess/slitless2d/data/csst_msc_sim_v3/` 随包内置 12 块光谱芯片的 24 套光栅配置、120 条分级别透过率（`0, +1, +2, -1, -2`）、官方天光光谱、芯片机械几何及 `FieldDistModel_v2.0` 焦平面畸变模型。
- **高精度数值积分与光学建模**：实现任意实数 Sérsic $n \in [0.5, 8]$ 的精确 Gauss-Jacobi 径向积分、PSF 自适应分环、2× 过采样可分离 FFT 静态连续谱卷积、非高斯二维光学 PSF（`CSSTOpticalPSF`、`FITS2DPSFOptics` 及对接国家天文台 PCA 库的 `CSSTSLSPSFInterp`），以及带边缘平滑切线延拓的高阶视场畸变。
- **三类输入与多级次正演**：支持参数化星系、CESS 1D 模拟产物与原始未卷积 BayeSED HDF5 光谱三种入口，完整渲染 `0, +1, +2, +3, -1, -2` 多级次二维图像。
- **展源盘星系运动学与系统误差分析**：提供连续源平面正演拟合（`fit_kinematics_2d`、`fit_multiroll_kinematics_2d`，含两阶段无偏 IRLS、Gauss-Newton 误差传递、`GV+GI` 独立振幅联合与自由 `[N II]/Hα` 拟合）、模型无关 PV 质心提取、PSF 波前像差容限诊断、五档拥挤场联合退混、团块 H II 盘/核球+盘与恒星 Balmer 吸收/径向 `[N II]/Hα` 梯度模块，以及 CSST 宽/深场产率与 Tully-Fisher 偏差预研工具。
- **全芯片 / 12 芯片模拟与 2D→1D 提取**：多进程并行全尺寸 `9232 × 9216` 单芯片及 12 芯片天球指向模拟，包含 `split_x = 3685` 双光栅接缝源平面切分、视场外入画源与 16 通道/饱和溢流/宇宙线/坏像元及 5-bit `DQ` 掩膜；提供 2D→1D Boxcar 与 Horne 最优光谱提取、0 级孔径/Kron/2D 匹配滤波测光以及与 CESS 1D 的定量信噪比对标。
- **Gravity 集群原始 BayeSED 2D 批量脚本**：新增 `scripts/gravity/slitless2d_bayesed_batch.py` 与 `slitless2d_bayesed.pbs`，并在 Gravity 集群真实 BayeSED 与配对 CESS 1D 产物上完成实测验证。

### 文档与打包升级
- 面向普通科研用户全面梳理并重写中英文文档（`README`、`QUICKSTART`、`USER_GUIDE`、`SCIENCE_MODELS`、`SLITLESS2D_GUIDE`、`RELEASE_NOTES_v1.0.0`），聚焦科学原理与实用流程。
- 在 `docs/slitless2d_reports/` 完整归档 v2–v7 六份二维专项技术报告与全部 20 张配套图表。
- 完整保留既有 CESS 1D 模拟流程、HDF5 schema 3.0 格式及 `src/cess/data/` 随包资源兼容性。

---

## v0.9.0

- 重构为 Python 3.12 软件包（`src/cess`），提供 `cess simulate`、`cess el-detect`、`cess merge` 命令行及中英文桌面浏览器 `cess-viewer`。
- 依据 arXiv:2511.06917v2 更新 GU/GV/GI 波段范围（2550–4100 / 4000–6400 / 6200–10000 Å）与中心分辨本领（287 / 232 / 207），采用 $R = 300$ BayeSED 模板 LSF 约定。
- 引入分片并行与断点续跑、结构化 HDF5 schema 3.0、波长定标误差协方差传播（`paired-wce`）、七波段及零级合成测光、发射线检测与流量测量、正值 MGE strip 形态展宽，以及 Gravity 集群 PBS 批量运行脚本。
