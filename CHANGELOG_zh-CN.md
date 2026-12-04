# CESS 版本变更记录

[English](CHANGELOG.md) | [简体中文](CHANGELOG_zh-CN.md)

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
