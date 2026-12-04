# CESS v1.0.0 发布说明

[English](RELEASE_NOTES_v1.0.0.md) | 简体中文

**CESS v1.0.0** 是项目的首个完整里程碑版本，正式将面向大样本统计的 **CSST 一维无缝光谱模拟器（`cess`）** 与 **二维多级次正演建模、星系运动学恢复、全芯片模拟及 2D→1D 最优提取引擎（`cess.slitless2d`）** 整合为统一软件包。

---

## v1.0.0 核心亮点

### 1. 完整的二维多级次无缝光谱正演引擎（`cess.slitless2d`）
- **内置官方 CSST MSC v3.0 定标数据**：涵盖全部 12 块光谱芯片的 24 套对向光栅配置、120 条分级别透过率（`0, +1, +2, -1, -2`）、官方天光光谱、芯片几何及 `FieldDistModel_v2.0` 高阶视场畸变模型。
- **高精度数值与光学内核**：实现任意实数 Sérsic $n \in [0.5, 8]$ 的精确 Gauss-Jacobi 积分、自适应分环、2× 可分离 FFT 连续谱渲染与非高斯二维光学 PSF（`CSSTOpticalPSF`、`FITS2DPSFOptics` 及兼容国家天文台 PCA 库的 `CSSTSLSPSFInterp`），支持参数化星系、CESS 1D 产物与原始未卷积 BayeSED 光谱三种入口。

### 2. 展源盘星系运动学恢复与系统误差分析框架
- 提供连续源平面二维正演拟合（`fit_kinematics_2d`、`fit_multiroll_kinematics_2d`，含两阶段无偏 IRLS、Gauss-Newton 误差传递、对向双光栅 `GI2+GI1` 与跨波段 `GV+GI` 联合拟合及自由 `[N II]/Hα` 测量）与模型无关 PV 质心提取。
- 内置 PSF 波前容限诊断、五档拥挤场联合退混、团块 H II 盘、核球+盘与恒星 Balmer 吸收、径向金属丰度梯度及 CSST 宽/深场旋转盘产率与 Tully-Fisher 偏差预研工具。

### 3. 并行全芯片 / 12 芯片指向模拟与 2D→1D 最优提取
- 支持内存可控的多进程全尺寸 `9232 × 9216` 单芯片及 12 块光谱芯片天球指向模拟，实现 `split_x = 3685` 双光栅接缝切分、边缘入画源与 16 通道/饱和/宇宙线/坏像元 `DQ` 掩膜。
- 提供 2D→1D Boxcar 与 Horne (1986) 最优提取、0 级孔径/Kron/2D 匹配滤波测光、2D vs 1D 信噪比对标及 Gravity 集群原始 BayeSED 批量脚本（`scripts/gravity/slitless2d_bayesed_batch.py` 与 `.pbs`）。

### 4. 面向科研用户的全新中英文文档与报告存档
- 全面梳理重写了 `README`、`QUICKSTART`、`USER_GUIDE`、`SCIENCE_MODELS` 与 `SLITLESS2D_GUIDE`，聚焦科学背景与实用工作流。
- 全部 6 份二维技术报告（v2–v7）与 20 张配套图表完整存档于 `docs/slitless2d_reports/`。

---

## 从 v0.9.0 升级说明
- 所有原有一维命令行接口（`cess simulate`、`cess el-detect`、`cess merge`、`cess-viewer`）、HDF5 schema 3.0 输出格式及随包一维资源均保持完全兼容。
- 在集群运行 `scripts/gravity/preflight.sh` 或 `catalogue_array.py` 时，请将环境变量更新为 `CESS_EXPECTED_VERSION=1.0.0`。
