# CESS v1.0.0 快速开始

[English](QUICKSTART.md) | 简体中文

本页帮助您在 5 分钟内跑通 **一维大样本模拟器（`cess`）** 与 **二维多级次/运动学引擎（`cess.slitless2d`）**。完整参数说明与科研案例见[中文用户指南](USER_GUIDE_zh-CN.md)和[二维无缝建模指南](SLITLESS2D_GUIDE_zh-CN.md)。

---

## 1. 安装 CESS（Python 3.12）

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
cd /path/to/CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.0.0
```

如需在 Linux/HPC 集群（如 glibc 2.17）离线安装或启用图形界面（`viewer`），见[安装指南](INSTALL_zh-CN.md)。

---

## 2. 一维大样本模拟（命令行）

### 运行微型示例

```bash
mkdir -p cess_quickstart && cd cess_quickstart
python /path/to/CESS/examples/make_toy_input.py toy.hdf5 --sources 4
cess simulate -i toy.hdf5 -o results_1d --all-effects --seed 1214
```

该命令生成 `results_1d/CSST_grism_toy_4.hdf5`，包含 GU/GV/GI 一维模拟光谱、七波段与零级测光以及发射线测量结果。

### 处理真实 BayeSED 星表

```bash
# 单文件模拟（先用 --dry-run 预览，再正式运行）
cess simulate -i /path/to/input.hdf5 -o /path/to/output --all-effects --dry-run
cess simulate -i /path/to/input.hdf5 -o /path/to/output --all-effects

# 批量处理整个目录（2 进程并行，每输入文件输出一份完整 HDF5）
cess simulate -i /path/to/catalog_dir -o /path/to/batch_out --all-effects -j 2

# 大文件分片并行，再无损合并为单份完整 HDF5
cess simulate -i /path/to/big.hdf5 -o /path/to/chunks --all-effects --chunk-size 1000 -j 4
cess merge -i /path/to/chunks -o /path/to/merged/big_complete.hdf5 --input-source /path/to/big.hdf5
```

常用参数说明：
- `--all-effects`：同时开启形态自展宽、波长定标误差、七波段测光和发射线检测（默认关闭以保持基础模拟高速运行）。
- `--mode paired-wce`：同时输出共享噪声实现的“无/有波长误差”配对结果，便于定量对比波长定标系统误差。
- `--source-start 0 --source-stop 50`：仅模拟第 0–49 行源。
- `--manifest /path/to/run.json --resume`：大批量运行中断后安全续跑。

### 读取与可视化一维结果

```python
from cess.io.products import open_product

with open_product("results_1d/CSST_grism_toy_4.hdf5") as prod:
    gi = prod.spectra["GI"]
    wave = gi["wave"][:]        # 观测波长 [Angstrom]
    flux = gi["flux_ujy"][0]    # 含噪观测流量密度 [uJy]
    snr  = gi["snr"][0]         # 逐像元信噪比
```

也可直接启动桌面图形浏览器交互式查看：

```bash
cess-viewer results_1d/CSST_grism_toy_4.hdf5
```

---

## 3. 二维多级次模拟与光谱提取

### 命令行一键生成多级次 2D FITS

```bash
python -m cess.slitless2d multiorder \
  --band GI --preset csst_msc_v3 --orders 0,1,2,3 \
  --ab-mag 18.5 --redshift 0.20 --re-arcsec 0.60 \
  --pa-deg 90 --vmax 200 --line-complex Halpha_NII --rest-ew 80 \
  --output gi_disk_2d.fits
```

### Python 端到端示例：2D 正演 + Horne 最优提取 + 0 级测光

```python
from cess.slitless2d import (
    simulate_parametric_galaxy,
    extract_1d_spectrum,
    measure_0th_order_snr,
)

# 1. 使用 CSST MSC v3.0 二维光学 PSF 与视场畸变渲染 0、+1、+2、+3 级
scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.50,
    pa_deg=90.0,
    vmax_km_s=200.0,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)

# 2. 对 +1 级执行 Horne 最优权重 2D→1D 光谱提取
source_xy = (6450.0, 4616.0)
orders = {o.order: o for o in inst.make_order_factory(orders=(0, 1), side="right")(source_xy)}
sci_minus_bkg = scene.observed_electrons - scene.background_electrons

spec_1d = extract_1d_spectrum(
    sci_minus_bkg,
    scene.variance_electrons2,
    order=orders[1],
    source_xy=source_xy,
    origin_xy=scene.origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    method="optimal",
    spatial_profile_2d=order_images[1],
)
print(f"1 级 Horne 最优提取中位 S/N: {spec_1d['median_snr']:.2f}")

# 3. 对 0 级执行二维匹配滤波最优测光
phot_0 = measure_0th_order_snr(
    sci_minus_bkg,
    scene.variance_electrons2,
    order0=orders[0],
    source_xy=source_xy,
    origin_xy=scene.origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    method="optimal",
    template_2d=order_images[0],
)
print(f"0 级最优测光 S/N: {phot_0['snr']:.2f}, AB 星等: {phot_0['observed_mag']:.2f}")
```

如需进一步开展旋转盘运动学拟合（`fit_kinematics_2d`、`fit_multiroll_kinematics_2d`）、拥挤场联合退混或全芯片/12 芯片模拟，请继续阅读[二维无缝建模与运动学指南](SLITLESS2D_GUIDE_zh-CN.md)。
