# CESS v1.1.0

**CSST Emulator for Slitless Spectroscopy — CSST 一维与二维无缝光谱模拟器**

[English](README.md) | 简体中文

**CESS** 是面向**中国空间站巡天望远镜（CSST）**无缝光谱仪（**GU**、**GV**、**GI**，2550–10000 Å）的开源 Python 模拟与科学分析软件包。CESS 将高速一维大样本模拟器与高保真二维多级次/运动学正演引擎整合为统一框架，覆盖从千万级星系巡天预研到单目标/全芯片二维精细分析的完整科研需求：

1. **一维高速无缝光谱模拟器（`cess`）** — 直接读取 BayeSED 等星系光谱库，在大样本尺度上快速生成 GU/GV/GI 一维模拟光谱，包含星系形态自展宽、波长定标误差与协方差传播、七波段及零级合成测光、发射线自动检测与流量测量，并附带中英文 HDF5 桌面浏览器。
2. **二维多级次无缝建模与运动学引擎（`cess.slitless2d`）** — 接入官方 `csst_msc_sim`（`release_v3.0`）12 块光谱芯片的 24 套光栅配置、级次透过率与高阶视场畸变模型，实现 `0, +1, +2, +3, -1, -2` 多级次二维图像正演与非高斯二维光学 PSF 卷积；内置展源盘星系旋转曲线恢复、PSF 像差容限与拥挤场联合退混、团块盘/核球/金属丰度梯度系统误差建模、多进程并行全芯片（`9232 × 9216`）与 12 芯片指向模拟（含探测器 16 通道/饱和/宇宙线/坏像元 `DQ` 掩膜），以及 2D→1D Boxcar/Horne 最优提取和 0/1 级信噪比评估。

---

## 快速上手

### 安装环境（Python 3.12）

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
git clone https://github.com/RainW7/CESS.git
cd CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.1.0
```

离线安装包、Linux 集群无界面部署及可选组件（`viewer`、`render`）见[安装指南](docs/INSTALL_zh-CN.md)。

### 一维大样本模拟（命令行）

```bash
# 生成 4 个星系的示例输入并运行完整一维模拟（--preset csst_1d_v11 启用 v1.1.0 物理与仪器预设）
python examples/make_toy_input.py toy.hdf5 --sources 4
cess simulate -i toy.hdf5 -o results --preset csst_1d_v11 --all-effects --seed 1214

# 使用桌面图形界面查看模拟结果（可选）
cess-viewer results/CSST_grism_toy_4.hdf5
```

### 二维多级次模拟与旋转盘建模（命令行 / Python）

```bash
# 一键生成包含 0、+1、+2、+3 级的二维旋转盘星系 FITS 图像
python -m cess.slitless2d multiorder \
  --band GI --orders 0,1,2,3 --ab-mag 18.5 --redshift 0.20 \
  --re-arcsec 0.60 --pa-deg 90 --vmax 200 --output gi_disk_2d.fits
```

```python
from cess.slitless2d import simulate_parametric_galaxy

scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.60,
    pa_deg=90.0,
    vmax_km_s=200.0,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)
```

---

## CSST 无缝光谱仪基准参数

| 波段 | 波长范围 (Å) | 中心波长 (Å) | 中心分辨本领 $R$ | 标称色散 (Å/pix) | 空间 REE80 | 光谱芯片布局 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GU** | 2550 – 4100 | 3370 | 287 | ~4.15 | 0.17" | 4 块（芯片 3, 4, 27, 28） |
| **GV** | 4000 – 6400 | 5250 | 232 | ~5.95 | 0.19" | 4 块（芯片 2, 5, 26, 29） |
| **GI** | 6200 – 10000 | 8100 | 207 | ~9.25 | 0.19" | 4 块（芯片 1, 10, 21, 30） |

- **望远镜与探测器**：口径 2.0 m，单块 CCD 尺寸 `9216 × 9232` 像元，像元尺度 `0.074"/pixel`，双光栅对向色散分界位于 `split_x = 3685`（左侧向 `+x` 色散，右侧向 `-x` 色散）。
- **标准巡天曝光**：宽场巡天 `4 × 150 s = 600 s`，极深场巡天 `16 × 150 s = 2400 s`。

---

## 核心功能一览

| 模块 | 主要科研能力 |
| :--- | :--- |
| **一维星表模拟器 (`cess`)** | BayeSED HDF5 与 `ModernCatalogAdapter` 读取、对齐官方 `csst_msc_sim v3.0` 的 `csst_1d_v11` 预设（兼顾 `legacy_v10` 兼容）、精确光子响应积分、连续矢量化 Sérsic MGE 形态自展宽与 1D Horne (1986) 最优提取、通量守恒 `wavelength_shift` 波长定标误差与 `paired-wce` 对照、Hoyt-CDF 椭圆 Kron 七波段（`NUV u g r i z y`）与零级测光、`GU/GV/GI` 匹配滤波发射线检测及 10 条强制原子线测量、分片并行与断点续跑 |
| **HDF5 桌面浏览器 (`cess-viewer`)** | 中英文只读交互界面，支持逐源一维光谱浏览、星表散点/直方图探索、条件筛选与 CSV/图像导出 |
| **二维多级次引擎 (`cess.slitless2d`)** | 支持参数化输入、CESS 1D 产物与原始未卷积 BayeSED 光谱；渲染 `0, +1, +2, +3, -1, -2` 多级次；Gauss-Jacobi 与低指标积分支持任意实数 Sérsic $n \in [0.2, 8.0]$；DR9 Tractor 形态导入与强制 `REX`/`PSF` 倾角解耦；自适应分环与 2× 可分离 FFT 连续谱卷积；非高斯二维光学 PSF（`CSSTOpticalPSF`、`FITS2DPSFOptics` 及兼容国家天文台 PCA 库的 `CSSTSLSPSFInterp`）；官方 `FieldDistModel_v2.0` 高阶视场畸变与实测标称残差定标 |
| **二维星系运动学与系统误差** | 连续源平面正演拟合（`fit_kinematics_2d`、`fit_multiroll_kinematics_2d`），内置 `[S II] λλ6716,6731`、`(Re_star, Re_gas, Rt_phys)` 尺度解耦、盲 `(Δx_j, Δy_j, v_sys)` 联合定心（`±1,800 km/s`）与 Schur 补协方差；177 节点稠密/多尺度共享发射线场（`fit_shared_emission_map`）；4 组别定标 `Q(D, W, Z_soft)` 筛选、多峰诊断与标准群体统计；多历元 `GV+GI` 跨波段联合拟合（含单波段自动退回）；深场 `AB <= 24` 发射线星系与银纬恒星拥挤背景场；模型无关 PV 质心提取与 CSST 宽/深场 Tully-Fisher 预研 |
| **全芯片 / 12 芯片模拟与光谱提取** | 多进程并行全尺寸 `9232 × 9216` 单芯片与 12 块光谱芯片指向模拟（含双光栅接缝源平面切分、边缘入画源、16 通道读出/饱和溢流/宇宙线/坏像元与 5-bit `DQ` 掩膜）；2D→1D Boxcar 与 Horne 最优光谱提取、0 级孔径/Kron/2D 匹配滤波测光及 2D vs 1D 信噪比对标 |

---

## 仓库目录结构

```text
CESS/
├── src/cess/
│   ├── cli/            # 一维命令行工具（simulate, el-detect, merge, plot）
│   ├── config/         # 仪器与巡天配置加载
│   ├── spectra/        # 光谱单位、数值积分与 LSF 卷积算子
│   ├── instrument/     # 天空背景、探测器噪声与波长误差模型
│   ├── morphology/     # Sérsic 形态库与多高斯展开（MGE）
│   ├── photometry/     # 七波段与零级合成测光
│   ├── lines/          # 发射线峰检测与通量测量
│   ├── pipeline/       # 标准、配对 WCE 与批处理管线
│   ├── io/             # 结构化 HDF5（schema 3.0）读写与任务清单
│   ├── viewer/         # 中英文 HDF5 桌面浏览器
│   ├── data/           # 一维随包透过率、背景与形态库资源
│   └── slitless2d/     # 二维多级次建模、运动学、拥挤退混、全芯片模拟与提取
│       └── data/csst_msc_sim_v3/  # 官方 CSST MSC v3.0 光栅配置、透过率与视场畸变
├── examples/           # 一维与二维可运行入门示例
├── scripts/gravity/    # 高性能集群（PBS）一维与二维 BayeSED 批量脚本
├── docs/               # 用户指南、科学模型说明及 v2–v7 二维技术报告存档
└── tests/              # 自动化验证套件
```

---

## 文档导航

- **入门与使用**：[安装指南](docs/INSTALL_zh-CN.md) · [快速开始](docs/QUICKSTART_zh-CN.md) · [中文用户指南](docs/USER_GUIDE_zh-CN.md) · [Bash 命令手册](docs/COMMANDS_zh-CN.md)
- **二维无缝光谱专题**：[二维无缝建模与运动学指南](docs/SLITLESS2D_GUIDE_zh-CN.md) · [二维技术报告存档（v2–v7）](docs/slitless2d_reports/README.md)
- **物理模型与数据格式**：[科学模型与物理约定](docs/SCIENCE_MODELS_zh-CN.md) · [CSST 仪器参考参数](docs/INSTRUMENT_MODEL_251106917_zh-CN.md) · [MGE 形态模型](docs/MGE_MODELS_zh-CN.md) · [HDF5 输出格式说明](docs/OUTPUT_LAYOUT_zh-CN.md) · [HDF5 桌面浏览器](docs/VIEWER_zh-CN.md)
- **集群与大规模计算**：[Gravity / PBS 使用说明](scripts/gravity/README_zh-CN.md) · [大批量星表作业数组](scripts/gravity/ARRAY_zh-CN.md)
- **发布与许可**：[v1.1.0 发布说明](docs/RELEASE_NOTES_v1.1.0_zh-CN.md) · [v1.0.0 发布说明](docs/RELEASE_NOTES_v1.0.0_zh-CN.md) · [版本变更记录](CHANGELOG_zh-CN.md) · [MIT 许可协议](LICENSE) · [随包资源说明](RESOURCE_NOTICE_zh-CN.md)

---

## 许可、数据出处与致谢

- **代码许可**：CESS 源码和文档采用 [MIT 许可协议](LICENSE)。
- **CSST 官方模拟配置与数据出处（`csst-sims/csst_msc_sim`）**：[`src/cess/slitless2d/data/csst_msc_sim_v3/`](src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md) 随包的 24 套光栅 aXe 配置文件（`CSST_{GU,GV,GI}{1..8}.conf`）、120 份多级次透过率 FITS 文件、12 芯片焦面定义（`chip_definition.json`）、高阶视场畸变模型（`FieldDistModel_v2.0` / `FieldDistModelGlobal_mainFP_v1.0`）以及天光背景模板（`sky_emiss_hubble_50_50_A.dat`），均引用并整理自 **CSST 模拟团队（国家天文台 / CSST 科学数据系统）** 开发的官方模拟器 **`csst-sims/csst_msc_sim`**（`release_v3.0`，提交 `e1da914c`，`https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim`）。
- **参考论文**：一维默认 GU/GV/GI 波段范围与中心分辨本领采用 Zhang 等《Mock Observations for the CSST Mission: Main Surveys – the Slitless Spectroscopy Simulation》（[arXiv:2511.06917](https://arxiv.org/abs/2511.06917)）表 1 的设计参考值。
- **致谢**：衷心感谢 **CSST 模拟团队**（`csst-sim` / `csst_msc_sim`）、早期 CSST 无缝模拟工具（`sls_1d_spec_master`）以及 **BayeSED** 合成星系星表框架对本项目的支持。完整资源清单与归属说明见 [RESOURCE_NOTICE_zh-CN.md](RESOURCE_NOTICE_zh-CN.md)。
