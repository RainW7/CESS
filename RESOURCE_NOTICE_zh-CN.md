# 代码许可、随包资源出处与致谢

[English](RESOURCE_NOTICE.md) | [简体中文](RESOURCE_NOTICE_zh-CN.md)

CESS 源码和文档采用 [MIT License](LICENSE)。随包附带的外部仪器定标数据、配置文件以及第三方软件依赖均保留其原有知识产权、许可协议与引用要求。

---

## 1. CSST 官方模拟资源（`src/cess/slitless2d/data/csst_msc_sim_v3/`）

CESS 二维无缝光谱模块（`cess.slitless2d`）随包集成的 CSST 主巡天相机（MSC）光谱配置文件、级次透过率、芯片布局与光学视场畸变模型，均引用和整理自 **CSST 模拟团队（中国科学院国家天文台 / CSST 科学数据系统）** 开发的官方模拟软件 **`csst-sims/csst_msc_sim`**：

- **上游仓库**：`https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim`
- **上游版本 / 提交**：`release_v3.0`（commit `e1da914c38585589d57f3e21aa7a9517b8cebb6a`，2026-07-10）
- **本地溯源与声明**：[`src/cess/slitless2d/data/csst_msc_sim_v3/PROVENANCE.json`](src/cess/slitless2d/data/csst_msc_sim_v3/PROVENANCE.json)、[`NOTICE.md`](src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md)

| 资源路径 | 文件数 | 说明 |
| --- | ---: | --- |
| `sls_conf/CSST_{GU,GV,GI}{1..8}.conf` | 24 | 全焦面 12 块光谱 CCD（每片左右双光栅）的 aXe 格式轨迹与色散多项式配置 |
| `sls_conf/{GU,GV,GI}{1..8}.Throughput.{-2,-1,0,1,2}st.fits` | 120 | 各光栅 `-2, -1, 0, +1, +2` 级次总透过率曲线 |
| `ccd/chip_definition.json` | 1 | 12 块光谱芯片的焦面布局与坐标定义 |
| `field_distortion/FieldDistModel_v2.0.pickle`、`FieldDistModelGlobal_mainFP_v1.0.pickle` | 2 | CSST 主焦面高阶光学视场畸变模型 |
| `sky_emiss_hubble_50_50_A.dat` | 1 | 天光背景发射谱模板 |

---

## 2. 一维模拟资源（`src/cess/data/`）

默认一维资源位于 `src/cess/data/`。[资源清单](docs/RESOURCE_MANIFEST.json)记录了各文件的精确路径、字节数和 SHA-256 校验值。

| 资源路径 | 文件数 | 说明 |
| --- | ---: | --- |
| `csst_phot_tp/csst_phot.{nuv,u,g,r,i,z,y}.fits` | 7 | CSST 七波段测光滤光片响应曲线 |
| `csst_sls_tp/*throughput*.fits` | 6 | GU/GV/GI 零级和一级光谱透过率响应 |
| `basic_file/updated_bkg.fits` | 1 | 固定天空背景模板 |
| `basic_file/gems_cat.fits` | 1 | 用于经验形态统计的 GEMS 星系星表 |
| `basic_file/{widthlib,heightlib}_20x20x10x10.pkl` | 2 | CESS 形态渲染程序生成的预存一维展宽 profile 库 |
| `emulator_parameters.json` | 1 | 默认一维仪器与流程配置文件 |

一维默认的 GU/GV/GI 波段边界与中心分辨本领采用 Zhang 等《Mock Observations for the CSST Mission: Main Surveys – the Slitless Spectroscopy Simulation》（[arXiv:2511.06917](https://arxiv.org/abs/2511.06917)）表 1 的设计参考值，详见 [docs/INSTRUMENT_MODEL_251106917_zh-CN.md](docs/INSTRUMENT_MODEL_251106917_zh-CN.md)。`GV_throughput_0th_no56.fits` 和 `GV_throughput_1st_no1567.fits` 沿用上游提供的响应文件名。

---

## 3. 第三方依赖

NumPy、SciPy、Astropy、h5py、Specutils 及可选依赖（Pandas、Matplotlib、GalSim）均独立安装，遵循各自原许可协议。CESS 不分发 pPXF 源码，内置的 Gaussian 平滑辅助函数为独立实现。

---

## 4. 致谢

衷心感谢以下团队与项目对 CESS 开发的支撑与启发：

- **CSST 模拟团队**（`csst-sims/csst_msc_sim` 与 CSST 科学数据系统）：提供了官方 CSST 主巡天相机焦面定义、光栅色散配置文件、多级次透过率表、光学视场畸变模型及天光背景模板。
- **Zhang 等**（[arXiv:2511.06917](https://arxiv.org/abs/2511.06917)）：提供了 CSST 主巡天无缝光谱模拟的关键仪器参考参数与方法论框架。
- **CSST 无缝光谱前期模拟工具**（`sls_1d_spec_master`）与 **BayeSED** 合成星系光谱星表框架：为 CESS 的一维/二维接口与星表桥接奠定了基础。
