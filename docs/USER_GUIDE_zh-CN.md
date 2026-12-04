# CESS v1.0.0 中文用户指南

[English](USER_GUIDE.md) | 简体中文

本指南介绍 **CESS v1.0.0** 的完整使用流程，涵盖 **一维大样本模拟（`cess`）** 与 **二维多级次建模、星系运动学、全芯片模拟及 2D→1D 提取（`cess.slitless2d`）**。各物理方程与模型细节请配合阅读[科学模型与物理约定](SCIENCE_MODELS_zh-CN.md)。

---

## 1. 一维与二维引擎分工

| 科研场景 | 推荐引擎 | 主要入口 |
| :--- | :--- | :--- |
| 千万级星系样本 S/N 统计、红移完备度、发射线光度函数预研 | **一维模拟器 (`cess`)** | `cess simulate` |
| 多级次（`0, +1, +2, +3, -1, -2`）二维光谱图像、PSF/畸变评估、盘星系旋转曲线恢复、拥挤场退混 | **二维引擎 (`cess.slitless2d`)** | `python -m cess.slitless2d` 或 Python API |
| 全尺寸 `9232 × 9216` CCD / 12 芯片指向模拟（含探测器效应）与 2D→1D 最优光谱提取 | **二维引擎 (`cess.slitless2d`)** | `render_ccd_field`、`simulate_12chip_pointing`、`slitless2d_bayesed_batch.py` |

---

## 2. 安装与环境配置

CESS 运行在 **Python 3.12** 环境中。建议创建独立 Conda 环境并从源码根目录安装：

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
cd /path/to/CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.0.0
```

可选附加组件：
- `.[viewer]`：启用 HDF5 桌面浏览器（`cess-viewer`，需环境包含 Tk）。
- `.[render]`：可选 GalSim 支持，用于 MGE 形态库辅助校验。

Linux 高性能集群（如 glibc 2.17）或离线安装包部署步骤见[安装指南](INSTALL_zh-CN.md)。

---

## 3. 输入星表格式（BayeSED HDF5）

一维模拟器与二维原始光谱接口共同读取标准 BayeSED HDF5 文件，核心数据集包括：
- `/ID`：一维源标识数组（长度 `N`）。
- `/best_fit/wavelength_rest`：共享静止系波长网格（单位 $\mu\text{m}$，长度 `W`，严格递增）。
- `/best_fit/z`：星系红移（长度 `N`）。
- `/best_fit/spec_*`：观测系归一化流量密度 $f_\nu$（单位 $\mu\text{Jy}$，形状 `(N, W)`）。
- `/parameters` 与 `/parameters_name`：星等（`MAG_G`, `MAG_R`, `MAG_Z`）、天球坐标（`RA`, `DEC`）、恒星质量与形态参数。

若个别源行存在非有限值或超出安全范围的红移，输出 HDF5 会完整保留其原始行号与 ID，并以 `data_mask = 2` 及 `input_quality_flags` 标记，保证输入与输出逐行一一对应。

---

## 4. 运行一维无缝光谱模拟（`cess`）

### 单文件与目录批量模拟

```bash
# 生成 4 个星系的示例文件以快速验证安装
python examples/make_toy_input.py toy.hdf5 --sources 4

# 先用 --dry-run 预览任务计划与内存占用
cess simulate -i toy.hdf5 -o results_1d --all-effects --dry-run

# 运行完整一维模拟（开启形态展宽、波长误差、测光与发射线分析）
cess simulate -i toy.hdf5 -o results_1d --all-effects --seed 1214

# 对整个目录内的 HDF5 星表开启 4 进程并行模拟（每文件输出一份完整 HDF5）
cess simulate -i /path/to/catalog_dir -o /path/to/output_dir --all-effects -j 4
```

### 科学效应开关与运行模式
为兼顾基础模拟速度，四个可选科学效应开关默认关闭，可单独开启或用 `--all-effects` 一键全部启用：
- `--morphology`：启用星系形态沿色散方向的自展宽。
- `--wavelength-error`：施加亚像元波长定标随机偏移并保存相邻像元协方差 `covariance_lag1`。
- `--photometry`：计算 CSST 七波段（`NUV u g r i z y`）与零级通带积分测光。
- `--emission-lines`：执行发射线峰检测、参考峰匹配与窗口线通量/信噪比测量。

其他常用选项：
- `--mode paired-wce`：同时输出共享噪声实现的“无/有波长误差”配对结果。
- `--source-start START --source-stop STOP`：仅模拟原始行区间 `[START, STOP)`。
- `--config /path/to/custom_parameters.json`：加载自定义仪器或曝光参数配置。

### 大文件分片并行、合并与断点续跑

```bash
# 将单个大文件按每片 1000 行并行模拟
cess simulate -i big.hdf5 -o chunks --all-effects --chunk-size 1000 -j 4

# 按原始行序无损合并为单份自包含 HDF5
cess merge -i chunks -o merged/big_complete.hdf5 --input-source big.hdf5

# 使用 manifest 清单支持大规模任务中断后续跑
cess simulate -i /path/to/catalog_dir -o /path/to/out --all-effects --manifest /path/to/out/run.json
cess simulate -i /path/to/catalog_dir -o /path/to/out --all-effects --manifest /path/to/out/run.json --resume
```

程序不会静默覆盖已有科学产品。如需对已有 1D 光谱产物单独重跑发射线检测，可执行 `cess el-detect -i product.hdf5 -o el_out`。完整命令行参数说明见[Bash 命令手册](COMMANDS_zh-CN.md)。

---

## 5. 读取一维产物与桌面图形浏览

一维输出默认采用结构化 **HDF5 schema 3.0**（完整字段说明见[输出布局说明](OUTPUT_LAYOUT_zh-CN.md)）：
- `/catalog/`：`ID`、`input_row_indices`、`data_mask`、`parameters_desi`、`parameters_grism`。
- `/spectra/{GU,GV,GI}/`：`wave`、`wave_edges`、`flux_ujy_model`、`flux_ujy`、`ferr`、`snr`、`covariance_lag1`、`spec_mask`、`snr_mask`。
- `/photometry/` 与 `/zero_order/{GU,GV,GI}/`：七波段与零级测光模型/观测流量、星等、误差及信噪比。
- `/emission_lines/{GU,GV,GI}/`：探测候选峰、本征参考峰与窗口通量测量结果。

```python
from cess.io.products import open_product

with open_product("results_1d/CSST_grism_toy_4.hdf5") as prod:
    wave = prod.spectra["GI"]["wave"][:]
    fnu  = prod.spectra["GI"]["flux_ujy"][0]
    ferr = prod.spectra["GI"]["ferr"][0]
```

启动中英文只读 HDF5 桌面浏览器交互查看光谱、绘制星表关系图并导出筛选结果：

```bash
cess-viewer results_1d/CSST_grism_toy_4.hdf5
```

详细操作说明见[HDF5 桌面浏览器指南](VIEWER_zh-CN.md)。

---

## 6. 二维无缝光谱建模、运动学与全芯片模拟 (`cess.slitless2d`)

`cess.slitless2d` 基于官方 `csst_msc_sim v3.0` 的 12 芯片光栅配置、分级别透过率、非高斯二维光学 PSF 与 `FieldDistModel_v2.0` 视场畸变，提供完整的二维无缝光谱科研能力：

- **单星系多级次正演**：`simulate_parametric_galaxy`、`simulate_from_cess_1d` 或命令行 `python -m cess.slitless2d multiorder`，支持 `0, +1, +2, +3, -1, -2` 级次。
- **盘星系旋转曲线恢复**：`FastMultiLineRenderer`、`fit_kinematics_2d`、`fit_multiroll_kinematics_2d` 与 `extract_pv_curve`，支持对向双光栅（`GI2+GI1`）、跨波段联合（`GV+GI`）、自由 `[N II]/Hα` 拟合、拥挤场联合退混（`crowding.py`）以及团块盘/核球+盘/金属丰度梯度系统误差分析（`morphology.py`）。
- **全芯片 / 12 芯片指向模拟与 2D→1D 提取**：`render_ccd_field`（多进程并行 + `CSSTDetectorEffects` 探测器效应）、`simulate_12chip_pointing`、`extract_1d_spectrum`（Boxcar 与 Horne 最优提取）、`measure_0th_order_snr` 与 `compare_2d_extraction_to_cess1d`。

详细 Python 代码示例请见[二维无缝建模与运动学指南](SLITLESS2D_GUIDE_zh-CN.md)；各模块完整基准与定量科学结论存档于[二维技术报告存档（v2–v7）](slitless2d_reports/README.md)。

---

## 7. 高性能集群（Gravity / PBS）批量运行

`scripts/gravity/` 提供可直接部署至 PBS/Torque 集群的批量运行工具：
- **一维大批量星表作业数组**：`scripts/gravity/catalogue_array.py` 与 `scripts/gravity/cess.pbs`（见[作业数组指南](../scripts/gravity/ARRAY_zh-CN.md)与[Gravity 使用说明](../scripts/gravity/README_zh-CN.md)）。
- **二维原始 BayeSED 批量脚本（`stamps` / `pointing` 模式）**：`scripts/gravity/slitless2d_bayesed_batch.py` 与 `scripts/gravity/slitless2d_bayesed.pbs`。

所有集群脚本均自动将数值库线程锁定为每 worker 单线程以避免核数超订，并支持 `--dry-run` 预检与 `--resume` 断点续跑。
