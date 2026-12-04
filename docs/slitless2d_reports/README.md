# CESS 2D 无缝光谱技术报告存档 (`cess.slitless2d`)

本目录存档 `cess.slitless2d` 二维无缝光谱正演建模、展源星系运动学恢复、全芯片模拟与 0/1 级 SNR 评估系列的全部正式技术报告（v2–v7）及其配套图表（`figures/`）。

## 报告目录

| 版本 | 报告文件 | 核心内容 |
| :---: | :--- | :--- |
| **v2** | [CESS_2D_v2_development_and_kinematics_report.md](CESS_2D_v2_development_and_kinematics_report.md) | 2D 多级次（0–+3）建模架构、连续源平面正演拟合与 PV 质心提取、五维物理参数扫描、多滚转角/对向光栅策略与单芯片全尺寸模拟基线 |
| **v3** | [CESS_2D_v3_numerical_psf_distortion_report.md](CESS_2D_v3_numerical_psf_distortion_report.md) | 精确 Gauss-Jacobi 积分、自适应分环、2× 可分离 FFT 加速、非高斯 2D 光学 PSF（`CSSTOpticalPSF` / `FITS2DPSFOptics` / `CSSTSLSPSFInterp`）与官方 `csst_msc_sim v3.0` 高阶视场畸变（`FieldDistModel_v2.0`）验证 |
| **v4** | [CESS_2D_v4_psf_tolerance_and_crowding_report.md](CESS_2D_v4_psf_tolerance_and_crowding_report.md) | **方向 A**：PSF 波前像差（Zernike Z4–Z11 与离轴定标偏置）对旋转曲线恢复的容限边界，以及 5 档拥挤场联合退混（含色散轴斜率基与固定掩膜 3.5σ 剔除）在 120 源真实密度条带上的恢复评估 |
| **v5** | [CESS_2D_v5_survey_forecast_and_tully_fisher_report.md](CESS_2D_v5_survey_forecast_and_tully_fisher_report.md) | **方向 B**：`GV + GI` 独立振幅跨波段联合运动学拟合、v3.0 光学下的 CSST Wide/Deep 五维恢复图谱，以及基于真实 `seedcat2` 星表的 CSST 巡天可恢复盘星系产率与 Tully-Fisher 零点/斜率偏差预测 |
| **v6** | [CESS_2D_v6_astrophysical_morphology_systematics_report.md](CESS_2D_v6_astrophysical_morphology_systematics_report.md) | **方向 C**：团块 H II 盘宇称抵消定理（`GI2 + GI1` 对向色散 vs 90° 正交滚转）、核球+盘分解与恒星 Balmer 吸收、自由 `[N II]/Hα` 拟合及径向金属丰度梯度系统误差定量分析 |
| **v7** | [CESS_2D_v7_full_ccd_extraction_and_snr_report.md](CESS_2D_v7_full_ccd_extraction_and_snr_report.md) | **方向 D**：并行全尺寸 `9232 × 9216` 单芯片与 12 块光谱芯片指向级模拟、16 通道/饱和/宇宙线/坏像元 `DQ` 掩膜、2D→1D Boxcar/Horne 最优提取、0/1 级 SNR 与 CESS 1D 深度对标（含 WCE 方差缩减与 `15 Re` 孔径诊断），以及 Gravity 集群原始 BayeSED 批量脚本 |

## 补充记录：Gravity 集群真实原始 BayeSED 实测验证（2026-12-04）

在 Gravity `login01`（Python 3.12.14, NumPy 2.2.6, SciPy 1.15.3, Astropy 8.0.2, h5py 3.14.0）使用真实原始未卷积 BayeSED 文件（`seedcat2_0420_1058_MzLS_*.hdf5`，静止波长 0.010–9.983 μm）与配对 D5 CESS 1D 产物（4.5 GB）完成了端到端小批量实测：

- **PBS 预检与断点续跑**：`SLITLESS2D_DRY_RUN=1 bash scripts/gravity/slitless2d_bayesed.pbs` Exit 0；`--resume` 正常校验清单并跳过已完成文件。
- **12 源三波段（`GU/GV/GI`）`stamps + --compare-cess1d`**：
  - `cess_v09`：耗时 2 min 34 s，峰值 RSS 844 MiB；接入全波段原始 BayeSED 后，三波段 0 级总计数闭合全部收敛至 **0.9907**，1 级流量闭合 **0.973–0.989**，Horne 最优提取优于 Boxcar **1.18–1.22×**，0 级 2.5 Re Kron / 2D 最优测光较 CESS 1D `15 Re` 孔径分别提升 **5.07×** / **10.5–10.6×**。
  - `csst_msc_v3`（2D 光学 PSF + 视场畸变）：耗时 1 min 42 s，峰值 RSS 881 MiB；`GU` 0 级计数闭合由独立 1D 截断谱的 `0.171` 恢复至 **0.8567**（反映官方 v3.0 `GU1.Throughput.0st.fits` 与 CESS 1D 0 级透过率的真实差异），`GV`/`GI` 分别为 **1.3128** / **1.0767**。
- **三波段 `pointing`（芯片 03 `GU` / 05 `GV` / 01 `GI`，`1024 × 2048` 子阵，15 源，全套探测器效应）**：耗时 1 min 12 s，峰值 RSS 771 MiB；自动跳过 1 行无效源，3 份 FITS（各 67.2 MB，12 扩展）全部通过 `checksum=True` 校验。
