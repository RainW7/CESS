# CESS v1.0.0 — 二维无缝光谱建模与运动学指南 (`cess.slitless2d`)

[English](SLITLESS2D_GUIDE.md) | 简体中文

`cess.slitless2d` 是 CESS 内置的二维 CSST 无缝光谱正演建模、展源星系运动学恢复、全芯片/12 芯片指向模拟及 2D→1D 最优提取引擎。它与一维模拟器共享同一 Python 3.12 环境与核心依赖（`numpy`、`scipy`、`astropy`、`h5py`），无需额外安装外部图像渲染库。

---

## 1. 仪器预设、二维光学 PSF 与视场畸变

使用 `get_csst_preset` 可一键构造 **GU**、**GV** 或 **GI** 波段的自洽仪器配置：

```python
from cess.slitless2d import get_csst_preset

inst = get_csst_preset(
    band="GI",
    preset="csst_msc_v3",          # 'csst_msc_v3'（默认，官方 v3.0）或 'cess_v09'（与 1D 对标）
    chip_id=1,                     # 可选：指定该波段任一物理光谱芯片号
    n_exposures=4,                 # 宽场 4×150 s (600 s) 或极深场 16×150 s (2400 s)
    exposure_time_s=150.0,
    psf_mode="csst_optical_2d",    # 非高斯二维光学 PSF
    apply_field_distortion=True,   # 官方 FieldDistModel_v2.0 高阶视场畸变
)
```

### 支持的仪器预设与 PSF 模式
- **仪器预设（`preset`）**：
  - `csst_msc_v3`（默认）：采用官方 `csst-sims/csst_msc_sim`（`release_v3.0`）全部 24 套光栅配置、`0, +1, +2, -1, -2` 级透过率、`9216 × 9232` CCD、`split_x = 3685` 双光栅分界、读出噪声 `4.5 e-/exp`、暗电流 `0.02 e-/s/pix` 与官方天光背景积分。
  - `cess_v09`：采用 CESS 1D 的 0 级/1 级透过率与背景谱，搭配 v3.0 色散轨迹，专用于二维与一维信噪比定量对标。
- **PSF 模型（`psf_mode`）**：
  - `csst_optical_2d`：2.0 m 环形光瞳衍射 + 视场相关 Zernike 像差场（离焦、像散、彗差、三叶差、球差），芯片中心锚定波段 REE80（GU `0.17"`、GV/GI `0.19"`）。
  - `csst_spec_optical_2d`：同上光瞳模型，中心锚定 CSST 技术指标 `0.30"`。
  - `cess_ree80` / `csst_spec_ree80`：高速二维解析高斯 PSF 近似。
  - `fits_2d`：通过 `psf_fits_path` 读取任意外部 FITS 二维 PSF 或波长立方体。
  - `sls_pca`：通过 `psf_pca_dir` 直接插值国家天文台官方 `SLS_PSF_PCA_fp/` 光栅 PCA PSF 库。

---

## 2. 多级次二维图像正演

### 参数化星系一键渲染

`simulate_parametric_galaxy` 可同时生成连续谱与旋转发射线复合物（`Halpha`、`Halpha_NII`、`OIII_Hbeta` 或 `OII`）在 `0, +1, +2, +3`（及可选 `-1, -2`）级次的二维图像：

```python
from cess.slitless2d import simulate_parametric_galaxy
from cess.slitless2d.observation import write_observation

scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.60,
    sersic_n=1.0,
    pa_deg=90.0,
    inclination_deg=60.0,
    vmax_km_s=200.0,
    rt_over_re=0.60,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)
write_observation("gi_galaxy.fits", scene, order_images, prov)
```

### 从 CESS 1D 产物或原始 BayeSED 星表直接渲染

```python
from cess.slitless2d import simulate_from_cess_1d, Rotation

scene, order_images, prov, inst = simulate_from_cess_1d(
    product_path="/path/to/CSST_grism_product.hdf5",
    row=100,
    input_path="/path/to/raw_bayesed.hdf5",  # 可选：传入原始 BayeSED 读取未卷积全波段 SED
    band="GI",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    inject_line_complex="Halpha_NII",
    inject_line_flux_erg_cm2_s=3e-15,
    inject_rotation=Rotation(vmax_km_s=200.0, rt_pixel=5.0, inclination_deg=60.0),
)
```

> **物理提示**：手头有原始未卷积 BayeSED HDF5 文件时建议同时传入 `input_path`，这样二维模拟直接使用 `0.01–10 μm` 全波段本征光谱，既避免重复卷积 1D LSF，也能完整覆盖 **GU 0 级** 延伸至 11000 Å 的红端透过率。

---

## 3. 展源盘星系二维旋转曲线恢复

在无缝光谱中，星系盘视线方向旋转速度场 $v_{\rm los}(R, \phi)$ 会直接将色散后的二维发射线轮廓沿色散方向剪切与倾斜。`cess.slitless2d` 提供两种互补恢复方法：

1. **连续源平面二维正演拟合（`fit_kinematics_2d`、`fit_multiroll_kinematics_2d`）**：
   - 使用 `FastMultiLineRenderer` 对 Sérsic 发射线复合物做连续源平面渲染，完整计入二维光学 PSF 与局地视场畸变雅可比矩阵；
   - 采用两阶段无偏 IRLS 方差权重与线性解析剖面拟合（发射线/连续谱/背景振幅），相对精确嵌套的零旋转假设给出 $\Delta\chi^2_{\rm rot}$ 与 Gauss-Newton 误差传递（$V_{\rm proj}$、$R_t$、$V(2 R_e)$）；
   - 支持**多滚转角 / 对向双光栅（`GI2 + GI1`）联合拟合**、**跨波段联合拟合**（`GV [O III]` + `GI Hα`，`independent_visit_amplitudes=True`）以及**自由 `[N II]/Hα` 线比拟合**（`fit_nii_ratio=True`）。
2. **模型无关的位置-速度（PV）质心提取（`extract_pv_curve`）**：
   - 扣除连续谱后逐行拟合高斯线心与线性基线，直接测量经验 PV 曲线与速度梯度。

```python
from cess.slitless2d import FastMultiLineRenderer, Sersic, fit_kinematics_2d

renderer = FastMultiLineRenderer(
    base_morphology=Sersic(re_pixel=8.1, n=1.0, axis_ratio=0.5, pa_deg=90.0),
    line_wavelengths_A=(6548.05 * 1.2, 6562.80 * 1.2, 6583.45 * 1.2),
    line_relative_fluxes=(0.35 / 3.96, 1.0, 0.35 * 2.96 / 3.96),
    reference_flux_erg_cm2_s=3e-15,
    order=order1,
    source_xy=(6450.0, 4616.0),
    shape_yx=cutout.shape,
    origin_xy=origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    field_distortion=inst.field_distortion,
)

fit = fit_kinematics_2d(
    observed_minus_bkg=cutout,
    background_e=inst.total_background_e,
    read_noise_e=inst.total_read_noise_e,
    renderer=renderer,
    continuum_template=cont_template,
    nuisance_mode="realistic",     # 同时放开 vproj, Rt, v_sys, sigma_v 与气体 Re/PA
    fit_nii_ratio=True,            # 可选：自由拟合全局 [N II]/Halpha 比值
)
print(f"V(2Re) = {fit['v2re_km_s']:.1f} +/- {fit['v2re_err_km_s']:.1f} km/s, dchi2 = {fit['delta_chi2_rot']:.1f}")
```

### 拥挤场退混与天体物理系统误差模块
- **拥挤场联合退混（`crowding.py`）**：`extract_target_cutout_and_contaminants`、`fit_crowded_kinematics_2d`、`fit_crowded_multiroll_kinematics_2d` 支持五档策略（`unmitigated`、`contam_mask`、`fixed_subtract`、`joint_deblend`、`joint_deblend_plus_mask`），支持色散轴斜率基（`include_slope_basis=True`）与 `robust_sigma_clip=3.5`。
- **星系形态与金属丰度系统误差（`morphology.py`）**：团块 H II 盘（`ClumpyDiskSpec`、`render_clumpy_emission_line`）、核球+盘与恒星 Balmer 吸收（`BulgeDiskSpec`、`render_bulge_disk_continuum`、`build_bulge_disk_fit_templates`）及径向 `[N II]/Hα` 梯度（`RadialNIIGradientSpec`、`render_radial_nii_halpha`）。
- **核心天体物理结论**：对向双光栅观测（`GI2 + GI1`，180° 反向色散）利用静态形态的偶宇称与多普勒速度的奇宇称正交特性，可在所有多极阶上抵消团块 H II 区和倾斜金属丰度梯度造成的虚假旋转信号，显著优于单光栅和 90° 正交滚转观测。

---

## 4. 全芯片 / 12 芯片指向模拟与 2D→1D 光谱提取

### 多进程全尺寸 CCD 模拟（`ccd_field.py`）

```python
from cess.slitless2d import (
    PointingSpec, CSSTDetectorEffects,
    build_dense_pointing_catalog_from_cess, render_ccd_field, write_ccd_field_fits,
)

pointing = PointingSpec(ra_deg=150.0, dec_deg=2.0, roll_deg=0.0)
galaxies, meta_rows, wcs = build_dense_pointing_catalog_from_cess(
    "/path/to/CSST_grism_product.hdf5",
    pointing=pointing,
    n_sources=300,
    band="GI",
)

result = render_ccd_field(
    galaxies,
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    detector_effects=CSSTDetectorEffects(),  # 16 通道读出、饱和、宇宙线、坏像元/坏列与 5-bit DQ
    n_workers=4,
    wcs=wcs,
    meta_rows=meta_rows,
)
write_ccd_field_fits("csst_gi1_full_ccd.fits", result, overwrite=True)
```

全焦面 12 块光谱芯片（`GU`×4、`GV`×4、`GI`×4）天球投影与批量模拟请使用 `FocalPlanePointingSpec`、`project_sky_to_12chips` 与 `simulate_12chip_pointing`。

### 2D→1D 最优提取与 0/1 级信噪比评估（`extraction.py`）

- `extract_1d_spectrum(..., method="optimal")`：实现 Horne (1986) 反方差最优权重列提取，自动处理 `DQ` 坏像元掩膜与孔径重归一化、近邻污染扣除及精确 $f_\nu$（μJy）流量定标，兼容直线与弯曲色散轨迹。
- `measure_0th_order_snr(..., method="aperture" | "optimal")`：支持圆形/椭圆/Kron 孔径及二维匹配滤波最优测光，输出 0 级流量、AB 星等与信噪比。
- `compare_2d_extraction_to_cess1d(...)`：将二维提取结果与 CESS 1D 产品逐源逐波段定量对标（含 WCE 方差因子校正与 2.5 Re Kron / 最优 0 级增益）。

---

## 5. Gravity 集群原始 BayeSED 二维批量运行

使用 `scripts/gravity/slitless2d_bayesed_batch.py`（或配合 `scripts/gravity/slitless2d_bayesed.pbs` 提交 PBS 作业）可直接对接集群上的原始 BayeSED 星表目录，支持 `stamps` 与 `pointing` 两种模式及 `--resume` 断点续跑：

```bash
python scripts/gravity/slitless2d_bayesed_batch.py \
  --bayesed-input /path/to/CSST_mock_spec_phot_sedlib \
  --cess-product /path/to/cess_1d_products \
  --mode pointing --bands GU GV GI --subarray 1024 2048 \
  --detector-effects --workers 4 \
  --output-dir /path/to/slitless2d_out
```

完整的定量基准测试、方法学图表与科学结论详见[二维技术报告存档（v2–v7）](slitless2d_reports/README.md)。

---

## 6. 上游仪器配置出处与致谢

默认 `csst_msc_v3` 仪器预设所使用的 24 套 aXe 光栅配置文件、120 份多级次透过率 FITS 文件、12 芯片焦面布局（`chip_definition.json`）、高阶光学视场畸变模型（`FieldDistModel_v2.0` / `FieldDistModelGlobal_mainFP_v1.0`）以及天光背景模板（`sky_emiss_hubble_50_50_A.dat`），均引用并整理自 **CSST 模拟团队（国家天文台 / CSST 科学数据系统）** 开发的官方模拟器 **`csst-sims/csst_msc_sim`**（`release_v3.0`，提交 `e1da914c`）。

衷心感谢 CSST 模拟团队开放并提供上述仪器模型。使用 `cess.slitless2d` 发表科研成果时，建议同时引用 CESS 与 CSST 无缝光谱模拟参考论文（Zhang 等，[arXiv:2511.06917](https://arxiv.org/abs/2511.06917)）。完整文件溯源与归属声明见 [`src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md`](../src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md) 及 [RESOURCE_NOTICE_zh-CN.md](../RESOURCE_NOTICE_zh-CN.md)。
