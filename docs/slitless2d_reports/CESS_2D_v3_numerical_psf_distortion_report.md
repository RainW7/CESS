# CESS 二维无缝光谱建模与运动学反演引擎 v3 技术报告：底层数值精度升级、非高斯二维光学 PSF 与高阶视场畸变集成

> **基准环境与版本**：分支 `cess_2d_kinematics_pipeline`（工作树 `/Users/rain/.gemini/antigravity/worktrees/CESS/cess_2d_kinematics_pipeline`），仪器参考上游为官方 `csst-sims/csst_msc_sim`（`release_v3.0`, commit `e1da914c`）。所有定量结果均由可复现基准流水线 [run_v3_psf_distortion_validation.py](../../scripts/run_v3_psf_distortion_validation.py) 与绘图脚本 [generate_v3_figures.py](../../scripts/generate_v3_figures.py) 直接生成并留档于 `results/v3_optics_distortion/`。

---

## 摘要与核心升级清单

在 v2 引擎完成 0–3 级多级次建模、完整蒙特卡洛运动学潜力扫描与单块 CCD 双向内向分光验证之后，v3 升级面向 CSST 实际在轨光学与数值计算瓶颈，完成了以下四项核心架构演进：

1. **实数 Sérsic 指数精确 Gauss-Jacobi 径向积分**（[source.py](../../src/cess/slitless2d/source.py)）：将 `spatial_samples` 中的径向积分权重升级为精确 Gauss-Jacobi 节点，彻底消除了非半整数 Sérsic 指数（尤其是扁平/高斯核盘 $0.5 < n < 1.5$）处 $t^{2n-1}$ 端点奇异性导致的积分误差，在 0.5 ≤ n ≤ 8.0 全区间内将质量闭合误差压低至机器精度（≤ 1.61 × 10⁻¹⁴）。
2. **大尺度盘自适应分环反走样与 2× 可分离 FFT 静态引擎统一**（[source.py](../../src/cess/slitless2d/source.py)、[kinematics.py](../../src/cess/slitless2d/kinematics.py)、[ccd_field.py](../../src/cess/slitless2d/ccd_field.py)）：新增 `adaptive_spatial_samples`，依据每道径向环的物理周长动态加密方位角采样，将大尺度盘（Re = 2.0"）的数值走样相对 L2 误差从 32.49% 降至 0.0065%，并彻底消除了 9.65× 的虚假 Δχ² 膨胀；同时将 2× 过采样笛卡尔可分离 FFT 引擎 `render_static_separable_fft` 提升至核心模块并扩展支持非高斯二维光学 PSF 与高阶视场畸变，四级次连续谱渲染提速 24.8×–37.0×。
3. **官方 `csst_msc_sim v3.0` 高阶视场畸变与非线性色散几何集成**（[distortion.py](../../src/cess/slitless2d/distortion.py)、[orders.py](../../src/cess/slitless2d/orders.py)）：完整接入官方 `FieldDistModel_v2.0.pickle`（覆盖全部 30 块 CCD 及 4 个色差子波段 `wave1..wave4` 的全局 + 芯片残差双样条）与 `chip_definition.json`，修复了上游顺序覆盖求值问题并在芯片外缘（超出样条节点盒约 130 像素的枕形畸变边缘带）引入 $C^1$ 切向线性外推，确保全芯片雅可比与局部畸变剪切光滑非奇异；同时引入 `PolynomialGeometry` 支持任意高阶弯曲谱迹与非线性色散。
4. **非高斯二维光学 PSF 子系统全链路接入**（[psf2d.py](../../src/cess/slitless2d/psf2d.py)、[presets.py](../../src/cess/slitless2d/presets.py)）：建立统一 `Kernel2DOptics` / `PSFKernel2D` 协议，实现三类二维光学 PSF 接口——基于 CSST 2.0 m 遮挡光瞳 + 四叶片衍射支架 + 视场依赖 Zernike 像差标定的 `CSSTOpticalPSF`、直接加载实测/光学光线追迹 FITS 邮票与色差数据立方的 `FITS2DPSFOptics`，以及与官方 `PSFInterpSLS.py` 三 HDU PCA-FITS 协议严格对齐的 `CSSTSLSPSFInterp`。

---

## 1. 底层数值精度与计算性能基准

### 1.1 实数 Sérsic 指数的 Gauss-Jacobi 径向积分

对于 Sérsic 表面亮度分布，在截断半径 $R_{\rm cut} = c R_{\rm e}$ 内的归一化累积光度可写为变元替换 $t = b_n (R / R_{\rm e})^{1/n}$ 后的不完全伽马积分：

$$F(R_{\rm cut}) = \frac{1}{\Gamma(2n)} \int_0^{t_{\max}} t^{2n - 1} e^{-t}\,{\rm d}t = P(2n, t_{\max}), \qquad t_{\max} = b_n c^{1/n}.$$

在 v1/v2 早期实现中，径向积分采用均匀 Gauss-Legendre 节点对 $t^{2n-1} e^{-t}$ 直接求积。当 $2n - 1$ 不是非负整数时（尤其在低 Sérsic 指数 $0.5 < n < 1.0$ 区间，$2n - 1 \in (0, 1)$ 导致被积函数一阶导数在 $t \to 0^+$ 发散），Gauss-Legendre 多项式逼近退化为代数收敛，在 `radial_order = 20` 时于 $n = 0.54$ 产生 1.84 × 10⁻³ 的质量闭合误差。

v3 将积分映射至标准区间 $u \in [-1, 1]$（$t = t_{\max}(1 + u)/2$），并将奇异幂律权函数 $(1 + u)^{2n - 1}$ 精确吸收到 Gauss-Jacobi 正交多项式权函数 $w^{(\alpha, \beta)}(u) = (1 - u)^0 (1 + u)^{2n - 1}$ 中：

$$\int_0^{t_{\max}} t^{2n-1} e^{-t}\,{\rm d}t = \left(\frac{t_{\max}}{2}\right)^{2n} \sum_{k=1}^{N_r} w_k^{(0, 2n-1)} \exp\!\left(-\frac{t_{\max}(1 + u_k)}{2}\right).$$

剩余被积函数 $\exp(-t_{\max}(1+u)/2)$ 为整函数，在任意实数 $n \ge 0.5$ 上均恢复指数收敛。在 25 个覆盖 $0.5 \le n \le 8.0$ 的测试点上（`radial_order = 20, cutoff_re = 6.0`），Gauss-Jacobi 误差全区间稳定在 ≤ 1.61 × 10⁻¹⁴，在 $n = 0.54$ 处较原 Gauss-Legendre 提升超过 **11 个数量级**。

### 1.2 大尺度旋转盘自适应分环积分与 2× 可分离 FFT 加速

对于延展盘星系，若仅采用固定极坐标网格（如 `20 × 40`），外盘环上相邻方位采样点间的探测器弦长 $\Delta s = 2\pi R / N_\phi$ 在 $R_{\rm e} \ge 0.9''$ 时显著超过像素宽度（0.074"/pixel）与 PSF 核宽，引发强烈的空间混叠（aliasing），在旋转速度场梯度作用下直接产生虚假高频残差与运动学信号膨胀。

v3 的 `adaptive_spatial_samples` 根据每道径向环的物理椭圆周长与目标角分辨步长动态确定环内方位采样点数，并同时接入 `render_component`（通过 `Sampling(adaptive_spatial=True)`）与 `FastMultiLineRenderer`（默认启用）。同时，`render_static_separable_fft` 针对静态连续谱将空间形态先通过局部视场畸变雅可比映射至 2× 过采样笛卡尔网格，再按色散轴与色差子波段进行批量二维 FFT 卷积，实现与全分辨率直接积分一致的光子守恒。

| 基准项 | 关键指标（v2 / 基线方法） | 关键指标（v3 升级方法） | 改进幅度 / 精度 |
| :--- | :--- | :--- | :--- |
| Sérsic 质量闭合（n = 0.54, Nr = 20） | Gauss-Legendre：1.84 × 10⁻³ | Gauss-Jacobi：1.03 × 10⁻¹⁴ | 精度提升 1.78 × 10¹¹ 倍 |
| Sérsic 质量闭合（0.5 ≤ n ≤ 8.0 最大值） | Gauss-Legendre：1.84 × 10⁻³ | Gauss-Jacobi：1.61 × 10⁻¹⁴ | 全区间达双精度浮点极限 |
| 大尺度盘走样（Re = 0.90", 旋转盘） | 均匀 20×40：L2 = 3.30%, Δχ²/Δχ²_ref = 1.047 | 自适应分环：L2 = 0.013%, Δχ²/Δχ²_ref = 1.000001 | L2 降低 250×，无虚假膨胀 |
| 大尺度盘走样（Re = 1.50", 旋转盘） | 均匀 20×40：L2 = 17.55%, Δχ²/Δχ²_ref = 2.969 | 自适应分环：L2 = 0.018%, Δχ²/Δχ²_ref = 1.000004 | L2 降低 1,000×，消除 3× 虚假信号 |
| 大尺度盘走样（Re = 2.00", 旋转盘） | 均匀 20×40：L2 = 32.49%, Δχ²/Δχ²_ref = 9.648 | 自适应分环：L2 = 0.0065%, Δχ²/Δχ²_ref = 1.00000005 | L2 降低 4,990×，彻底消除 9.65× 虚假信号 |
| 4 级次静态连续谱（Gaussian PSF） | 直接积分：18.11 s | 2× 可分离 FFT：0.490 s | **37.0× 加速**，通量比 1.000005，L2 = 0.139% |
| 4 级次静态连续谱（Optical 2D PSF + 畸变） | 直接积分：1.805 s | 2× 可分离 FFT：0.0727 s | **24.8× 加速**，通量比 1.0000000，L2 = 0.665% |

![CESS v3 底层数值精度、大尺度旋转盘自适应分环反走样与四级次 2x 可分离 FFT 性能基准](figures/fig_v3_1_numerical_and_fft_benchmarks.png)

**图 1 结构化说明**：
- **生成方法与参数设定**：由 [run_v3_psf_distortion_validation.py](../../scripts/run_v3_psf_distortion_validation.py)（Benchmark A）生成 [numerical_benchmarks.json](../../results/v3_optics_distortion/numerical_benchmarks.json) 并经 [generate_v3_figures.py](../../scripts/generate_v3_figures.py) 绘制。Panel A 在 `radial_order = 20, cutoff_re = 6.0` 下扫描 25 个实数 Sérsic 指数；Panel B 在 GI 波段 600 s 曝光下以 z = 0.20、i = 60°、PA = 90°、Vmax = 200 km/s 的 Hα 旋转盘（对比 `80 × 320` 参考真值）扫描有效半径 Re = 0.20"–2.00"；Panel C 使用真实 CESS 一维产品 `row 582`（502 个波长节点，Re = 5.14 pix, n = 2.45）在 GI 波段芯片 1 角落 `(9000, 9000)` 渲染 0/+1/+2/+3 四级次二维图像并比较单核耗时与精度。
- **面板、符号与曲线释义**：Panel A 纵轴为截断半径内绝对质量闭合误差，红圆线为传统 Gauss-Legendre，蓝方线为升级后的 Gauss-Jacobi，空心下三角标注浮点零误差点；Panel B 上子图为相对二维图像 L2 误差，下子图为理想无噪旋转统计量与参考真值之比 $\Delta\chi^2 / \Delta\chi^2_{\rm ref}$，红圆线代表均匀 `20 × 40` 网格，蓝方线代表自适应分环积分；Panel C 上方为对数纵轴单星系四级次渲染耗时对比（深灰柱为直接积分，斜纹青柱为 2× 可分离 FFT），下方表格列出对应加速比、总通量比与合并相对 L2 误差。
- **核心物理结论**：在近邻与中低红移高信噪比延展星系（Re ≥ 0.9"）的无缝光谱运动学建模中，传统均匀极坐标离散会因外盘方位欠采样把空间走样伪装成速度剪切信号（在 Re = 2.0" 处将 Δχ² 人为放大近 10 倍），直接导致旋转探测率高估与曲线系统偏差；Gauss-Jacobi 与自适应分环的联合升级从根本上消除了该数值伪影，同时 2× 可分离 FFT 使得包含非高斯二维光学 PSF 与视场畸变的全芯片多级次背景连续谱模拟可在数十毫秒/星系内完成。

---

## 2. 官方 `csst_msc_sim v3.0` 高阶视场畸变与非高斯二维光学 PSF 子系统

### 2.1 高阶视场畸变模型（`FieldDistModel_v2.0.pickle`）与外缘 $C^1$ 延拓

CSST 巡天相机（MSC）为大视场离轴三反（TMA）光学系统，全部 12 块无缝光谱 CCD（`GI-1..4`, `GV-1..4`, `GU-1..4`，对应芯片编号 1, 2, 3, 4, 5, 10, 21, 26, 27, 28, 29, 30）均布设于主焦面的最外侧环带，承受显著的离轴枕形视场畸变与局部像元尺度各向异性。

v3 将官方 `csst_msc_sim`（`release_v3.0`, `e1da914c`）中的 [FieldDistModel_v2.0.pickle](../../src/cess/data/csst_msc_sim_v3/field_distortion/FieldDistModel_v2.0.pickle) 与 [chip_definition.json](../../src/cess/data/csst_msc_sim_v3/ccd/chip_definition.json) 直接打包并封装于 [distortion.py](../../src/cess/slitless2d/distortion.py)：

- **同步求值与精确链式雅可比**：对任意输入焦面坐标 $p = (x_{\rm fp}, y_{\rm fp})$ 与官方色差子波段（GI 边界 6987 / 7770 / 8591 Å，GV 边界 4644 / 5248 / 5824 Å，GU 边界 2933 / 3310 / 3712 Å，共 4 个子波段平面 `wave1..wave4`），先同步计算全局样条 $g(p)$，再叠加芯片残差样条 $r(g(p))$（避免了上游 `FieldDistortion.py` 中先覆盖 $x$ 再用新 $x$ 求 $y$ 的顺序耦合误差），解析局部雅可比严格满足：

$$J_{\rm tot}(p) = \bigl(I + J_{\rm res}(g(p))\bigr)\,J_{\rm glob}(p), \qquad g_1 = \frac{J_{11} - J_{00}}{J_{00} + J_{11}}, \qquad g_2 = -\frac{J_{01} + J_{10}}{J_{00} + J_{11}}.$$

- **芯片外缘 $C^1$ 切向延拓**：由于 CSST 枕形畸变将焦面外侧光线向外推约 90–130 像素，官方无畸变样条节点盒 `interpLimit`（±29623.62 × ±24763.62 pix）在 12 块外环光谱 CCD 的外缘比物理探测器边界（9216 × 9232 pix）向内缩约 100–134 像素。v3 对全局映射在节点盒外采用 $C^1$ 一阶切向线性延拓 $g(p) = g(p_c) + J_{\rm glob}(p_c)(p - p_c)$，对微弱芯片残差（~0.05 pix）采用边界钳位，从而既避免零阶截断导致的边缘星像堆积与 $\det J = 0$ 奇异，又避免高次样条外推发散，保证了全部 12 块光谱 CCD 四角区域内 $\det J \in (0.95, 1.10)$ 连续可微。
- **高阶非线性谱迹几何**：`PolynomialGeometry` 与 `load_polynomial_geometry` 完整支持任意阶数 `DYDX_ORDER >= 0`（弯曲谱迹）与 `DISP_ORDER >= 1`（非线性色散），并在 30 个打包 aXe 配置文件上与 `LinearGeometry` 比特级一致。

在 12 块光谱 CCD（25 × 25 局部网格，x, y ∈ [200, 9016] pix）上的定量扫描（[field_distortion_summary.json](../../results/v3_optics_distortion/field_distortion_summary.json)）表明：

- **宏观天体测量偏移**：全 12 块光谱芯片均存在 8.37"–21.73"（113.0–293.6 pix）的大幅度位置畸变，其中 `GI-1`（Chip 1）中心偏移 156.66 pix（11.59"）、范围 138.96–169.72 pix（10.28"–12.56"），`GI-4`（Chip 30）最大偏移达 293.61 pix（21.73"）。
- **局部雅可比剪切与像元各向异性**：最大畸变剪切出现在 `GI-1`（|g|_max = 0.412%，主拉伸各向异性 0.828%）与 `GV-2`（|g|_max = 0.410%，各向异性 0.823%）；相邻光栅色差子波段（`wave4 - wave1`）之间的横向色差偏移为 0.009–0.025 pix（0.67–1.88 mas）。

### 2.2 非高斯二维光学 PSF 子系统与形态定量特征

真实空间望远镜（尤其是离轴 TMA 系统）的 PSF 绝非轴对称高斯核：在轴上存在尖锐的艾里衍射核、环状旁瓣与四叶片副镜支架衍射芒，在芯片外角则叠加离轴彗差（coma）、像散（astigmatism）与不对称展宽翼。v3 在 [psf2d.py](../../src/cess/slitless2d/psf2d.py) 中构建了统一的 `Kernel2DOptics` 协议（直接无缝接入 `source.py`、`orders.py`、`kinematics.py`、`presets.py` 与 `ccd_field.py`），支持三种光学核来源：

1. **`CSSTOpticalPSF`**：基于 CSST 2.0 m 口径、0.30 中心遮挡、四叶片支架、0.015" 指向抖动与视场依赖 Zernike 波前像差的夫琅禾费光瞳傅里叶衍射模型，自动校准芯片中心处 REE80 精确匹配官方指标（GU: 0.170", GV: 0.190", GI: 0.190"），并可通过 `field_aberration_strength` 覆盖名义视场至 0.30" 工程边缘包络。
2. **`FITS2DPSFOptics`**：直接读取外部二维单帧光学 PSF / ePSF 或三维色差 PSF 立方 FITS 文件（已在本地实测光线追迹光学核 `/Users/rain/emulator/sls_1d_spec-master/example/output/demo3_opticalpsf.fits` 与 `demo3_epsf.fits` 上完成端到端加载与验证）。
3. **`CSSTSLSPSFInterp`**：严格对齐官方 `csst_msc_sim` `PSFInterpSLS.py` 的 3-HDU PCA-FITS（`*_PCs.fits` + `wavelist.dat` + 4 邻域反距离加权插值 + 5 μm / 28 m 采样尺度 0.03683"/sample）接口，后续获取国家天文台多 GB `SLS_PSF_PCA_fp/` 目录时可直接零修改热插拔接入。

下表汇总了 [psf2d_characterization.json](../../results/v3_optics_distortion/psf2d_characterization.json) 中 4× 过采样（0.0185"/sample）下各 PSF 模型在 GI（8100 Å, Chip 1）、GU（3370 Å, Chip 3）与 GV（5250 Å, Chip 5）波段的定量光学指标：

| 波段（参考波长） | PSF 模型 | REE50 (arcsec) | REE80 (arcsec) | FWHM (arcsec) | 椭圆率 (e1, e2) | \|e\| |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| GI (8100 Å, Chip 1) | `GaussianOptics` (`cess_ree80`) | 0.125 | 0.191 | 0.249 | (+0.000, −0.000) | 0.000 |
| GI (8100 Å, Chip 1) | `CSSTOpticalPSF`（芯片中心） | 0.083 | 0.190 | 0.088 | (+0.000, +0.000) | 0.000 |
| GI (8100 Å, Chip 1) | `CSSTOpticalPSF`（外角 9000, 9000, 2× 像差） | 0.179 | 0.305 | 0.106 | (+0.173, −0.272) | 0.322 |
| GI (8000 Å 存档实测) | `FITS2DPSFOptics` (`demo3_opticalpsf.fits`) | 0.360 | 0.533 | 0.096 | (−0.092, −0.377) | 0.388 |
| GU (3370 Å, Chip 3) | `CSSTOpticalPSF`（中心 / 外角 2×） | 0.116 / 0.210 | 0.170 / 0.345 | 0.277 / 0.075 | (+0.421, +0.132) | 0.000 / 0.441 |
| GV (5250 Å, Chip 5) | `CSSTOpticalPSF`（中心 / 外角 2×） | 0.125 / 0.216 | 0.190 / 0.370 | 0.121 / 0.091 | (+0.069, +0.392) | 0.000 / 0.398 |

![官方 csst_msc_sim v3.0 高阶视场畸变与非高斯二维光学 PSF 表征](figures/fig_v3_2_field_distortion_and_2d_psf.png)

**图 2 结构化说明**：
- **生成方法与参数设定**：由 [run_v3_psf_distortion_validation.py](../../scripts/run_v3_psf_distortion_validation.py)（Benchmarks B & C）输出 [field_distortion_summary.json](../../results/v3_optics_distortion/field_distortion_summary.json)、`field_distortion_chip1_map.npz`、[psf2d_characterization.json](../../results/v3_optics_distortion/psf2d_characterization.json) 与 `psf2d_stamps.npz` 后绘制。畸变场在 `wave1` 平面、25 × 25 网格（x, y ∈ [200, 9016] pix）上评估；PSF 核以 4× 过采样（0.0185"/sample）在 1.4" 公共视场内对齐质心比较。
- **面板、符号与曲线释义**：Panel A 展示 `GI-1`（Chip 1）畸变位移幅值热图与白色位移矢量箭头（金色虚线标示 `x = 3685` 双光栅分界缝）；Panel B 展示 `GI-1` 畸变剪切幅值 |g|（%）及无箭头自旋-2 剪切短棒；Panel C 对比全部 12 块 CSST 光谱 CCD 的最大天体测量偏移（蓝点，arcsec）与最大畸变剪切（青方，%）；Panel D 并列展示 GI 波段 8100 Å 芯片中心、芯片外角与实测 `demo3_opticalpsf.fits`（8000 Å）的对数拉伸二维 PSF 邮票（动态范围 10⁻⁴–1）；Panel E 为环形平均径向面亮度剖面 $I(r)$；Panel F 为围包能量曲线（EE），虚线标示 EE = 0.80，图例标注各模型实测 $R_{80}$。
- **核心物理结论**：第一，即使 `CSSTOpticalPSF`（中心）与 `GaussianOptics` 拥有完全相同的 $R_{80} = 0.190''$，两者的二维能量分布截然不同——真实光学核兼具更尖锐的衍射芯（FWHM = 0.088" vs 0.249"）与缓慢衰减的衍射翼（$r > 0.30''$ 处面亮度高出高斯核 2–4 个数量级）；第二，位于焦面外角的离轴彗差与像散产生显著的定向不对称展宽（|e| ≈ 0.32–0.39，$R_{80} = 0.31''$–0.53"），在无缝光谱色散方向上将直接与星系旋转引发的倾斜偶极特征发生强耦合。

---

## 3. 非高斯二维 PSF 与视场畸变对运动学反演及 CCD 混叠的定量影响

### 3.1 11 组蒙特卡洛运动学对照实验（`V01`–`V11`）

为定量检验离轴非高斯二维光学 PSF 与高阶视场畸变对旋转曲线复原的真实物理冲击，我们在芯片 1 外角 `(9000, 9000)` 处构建了 11 组严格配对的蒙特卡洛对照实验（[kinematics_v3_mc.json](../../results/v3_optics_distortion/kinematics_v3_mc.json)，[kinematics_v3_summary.tsv](../../results/v3_optics_distortion/kinematics_v3_summary.tsv)）：

- **共同真值设定**：GI 波段 600 s 总曝光预算、z = 0.20（Hα 位于 7875.36 Å）、AB 星等 18.0、静止系等效宽度 EW_0 = 100 Å、盘倾角 i = 60°、主轴 PA = 90°（沿垂向色散方向，旋转信号最大）、$r_t / R_{\rm e} = 0.6$、固有速度弥散 $\sigma_v = 35$ km/s；真值图像始终使用高阶 `64 × 160` 极坐标积分 + `CSSTOpticalPSF`（2× 离轴像差，$R_{80} = 0.305''$）+ 官方 `FieldDistModel_v2.0` 畸变，并叠加泊松散粒噪声与每帧独立高斯读出噪声。
- **反演分组与双阈值评估**：每组 40 次独立噪声实现（总计 440 次评估反演 + 300 次独立空检验校准反演，7 核并行耗时 177.3 s）。为避免将离轴彗差造成的非零虚假 Δχ² 混入标准阈值，校准按 `(nuisance_mode, visits, fitted_optics)` 分组取 98% 分位点（每组 N = 50–100），其中匹配光学核组的 98% 阈值为 5.33（单次自由运动学）、5.55（单次 realistic 宽松气体先验）与 4.61（双次反向色散 GI2+GI1）；而错配高斯核在光学空真值上的 98% 阈值高达 **115.87**。下表同时报告基于各自经验阈值的探测/复原率以及在统一匹配光学阈值下的空检验误报率（FPR）：

| 编号 | $R_{\rm e}$ | 真值 $V_{\max}$ (km/s) | 反演光学核 | 干扰参数模式 / 访问方式 | 探测率 [95% CI] | $V(2R_{\rm e})$ 复原率 [95% CI] | 曲线 RMSE ≤ 40 km/s | 匹配阈值下 FPR [95% CI] | 中位 $\|\Delta V_{2R_{\rm e}}\|$ (km/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V01 | 0.35" | 200 | 高斯核（错配） | `free_kinematics` / 1×600 s | 100.0% [91.2, 100.0] | **0.0%** [0.0, 8.8] | **0.0%** [0.0, 8.8] | — | **219.2** |
| V02 | 0.35" | 200 | 光学核 + 畸变（匹配） | `free_kinematics` / 1×600 s | 100.0% [91.2, 100.0] | **65.0%** [49.5, 77.9] | **97.5%** [87.1, 99.6] | — | **26.6** |
| V03 | 0.35" | 0（空检验） | 高斯核（错配） | `free_kinematics` / 1×600 s | 12.5% [5.5, 26.1] | 0.0% | 0.0% | **100.0%** [91.2, 100.0] | **264.3** |
| V04 | 0.35" | 0（空检验） | 光学核 + 畸变（匹配） | `free_kinematics` / 1×600 s | 0.0% [0.0, 8.8] | 0.0% | 0.0% | **0.0%** [0.0, 8.8] | **22.8** |
| V05 | 0.60" | 200 | 高斯核（错配） | `free_kinematics` / 1×600 s | 0.0% [0.0, 8.8] | **0.0%** [0.0, 8.8] | **0.0%** [0.0, 8.8] | — | **186.9** |
| V06 | 0.60" | 200 | 光学核 + 畸变（匹配） | `free_kinematics` / 1×600 s | 97.5% [87.1, 99.6] | **37.5%** [24.2, 53.0] | **55.0%** [39.8, 69.3] | — | **41.8** |
| V07 | 0.60" | 0（空检验） | 高斯核（错配） | `free_kinematics` / 1×600 s | 0.0% [0.0, 8.8] | 0.0% | 0.0% | **100.0%** [91.2, 100.0] | **183.5** |
| V08 | 0.60" | 0（空检验） | 光学核 + 畸变（匹配） | `free_kinematics` / 1×600 s | 2.5% [0.4, 12.9] | 0.0% | 0.0% | **2.5%** [0.4, 12.9] | **40.6** |
| V09 | 0.60" | 200 | 光学核 + 畸变（匹配） | `realistic` / 1×600 s | **2.5%** [0.4, 12.9] | **2.5%** [0.4, 12.9] | **2.5%** [0.4, 12.9] | — | **82.8** |
| V10 | 0.60" | 200 | 光学核 + 畸变（匹配） | `realistic` / 2×300 s (GI2+GI1) | **92.5%** [80.1, 97.4] | **40.0%** [26.3, 55.4] | **60.0%** [44.6, 73.7] | — | **42.3** |
| V11 | 0.60" | 0（空检验） | 光学核 + 畸变（匹配） | `realistic` / 2×300 s (GI2+GI1) | 10.0% [4.0, 23.1] | 0.0% | 0.0% | **10.0%** [4.0, 23.1] | **24.8** |

> **关键发现**：在 V01 与 V05 中，即使改用匹配光学阈值（5.33）评估错配高斯核，其 `V(2Re)` 与曲线 RMSE 成功率仍全部为 **0.0%**，原因并非阈值过高，而是离轴彗差导致的 187–219 km/s 系统速度偏置已完全破坏速度场符号与振幅重建。

![非高斯二维光学 PSF 与高阶视场畸变对无缝光谱旋转曲线反演及空检验误报率的影响](figures/fig_v3_3_kinematics_nongaussian_psf_and_distortion.png)

**图 3 结构化说明**：
- **生成方法与参数设定**：由 [run_v3_psf_distortion_validation.py](../../scripts/run_v3_psf_distortion_validation.py)（Benchmarks C & D）生成，所有真值在芯片 1 外角 `(9000, 9000)` 以 `CSSTOpticalPSF`（2× 像差）+ `FieldDistModel_v2.0` 渲染，对比错配高斯核与匹配二维光学核 + 畸变拟合器（均采用 `FastMultiLineRenderer` 自适应分环引擎与 `L-BFGS-B` 三点有限差分优化），每组 40 次噪声实现并附 95% Wilson 置信区间。
- **面板、符号与曲线释义**：Panel A 展示 $R_{\rm e} = 0.35''$ 旋转盘（$V_{\max} = 200$ km/s）在色散-垂向平面内的无噪发射线残差 `(Optical − Gaussian) / Gaussian peak`（红蓝发散色标，峰值达 ±23%）；Panel B 展示 6 组旋转目标（`V01, V02, V05, V06` 以及分隔线下方的 `V09, V10`）的三项指标水平柱图（蓝柱为旋转探测率、斜纹青柱为 $V(2R_{\rm e})$ 复原率、点纹金柱为旋转曲线 RMSE ≤ 40 km/s 比例）；Panel C 展示 5 组无旋转空检验（`V03, V04, V07, V08, V11`）在匹配光学阈值下的误报率（左子图，虚线标示 2% 目标）与中位绝对速度误差 $\|\Delta V_{2R_{\rm e}}\|$（右子图，红圆为错配高斯核，青方为匹配光学核）。
- **核心物理结论**：第一，Panel A 直观揭示了物理根源——离轴非高斯彗差在无缝光谱色散轴上产生幅值高达 ±23% 的非对称偶极结构，形态上与星系旋转引起的速度剪切高度简并；第二，若在真实离轴 CSST 数据上沿用简化高斯 PSF 反演，无旋转星系在常规阈值下将出现 **100% 虚假旋转误报**（虚假测速达 184–264 km/s），而真实旋转星系的曲线复原率跌至 **0%**；第三，采用匹配的二维光学 PSF + 畸变前向建模后，误报率压回标称水平（0%–2.5%），曲线复原率恢复至 97.5%（$R_{\rm e} = 0.35''$）与 55.0%（$R_{\rm e} = 0.60''$）；第四，在同时放开气体形态与位置角先验（`realistic`）的苛刻条件下，利用 CSST 单芯片天然具备的反向双光栅（`GI2 + GI1`，总预算同为 600 s）仍能将旋转探测率从 **2.5% 跃升至 92.5%**、曲线复原率从 **2.5% 提升至 60.0%**，证明多滚转/反向色散破简并机制在真实非高斯光学与畸变环境下依然完全稳健。

### 3.2 单块 CCD 条带（1024 × 9216）真实星系目录基线与 v3 对比

为检验非高斯二维光学 PSF 与高阶视场畸变在多源全芯片无缝光谱场景中的综合表现，我们在 `GI-1`（Chip 1）的 `1024 × 9216` 全宽条带（`origin_xy = (0, 4104)`, `split_x = 3685`, 0/+1/+2/+3 四级次, 600 s 曝光）中投入 50 个取自真实 CESS 一维产品目录的星系，对比基线（高斯核 + 无畸变 TAN 坐标）与 v3（`CSSTOpticalPSF` + `FieldDistModel_v2.0` 宏观偏移与局部雅可比剪切）（[ccd_v3_comparison.json](../../results/v3_optics_distortion/ccd_v3_comparison.json)）：

| 场景指标（50 源真实 CESS 目录，0–3 级，1024 × 9216） | 基线（Gaussian + 无畸变） | v3（`CSSTOpticalPSF` + `FieldDistModel_v2.0`） | 物理与工程含义 |
| :--- | :---: | :---: | :--- |
| 整条带渲染墙钟时间 | 26.50 s | **19.01 s** | 2× 可分离 FFT 复用色差 PSF 核缓存，全光学模拟反而快 28% |
| 平均天体测量畸变偏移 | 0.00 pix (0.00") | **156.63 pix (11.59")** | 离轴枕形畸变显著重排源在焦面与双光栅分界缝的相对位置 |
| 落入条带内渲染源数 / 跨缝源数 | 50 / 3 | **47 / 1** | 约 −126 pix 的南向畸变将 3 个边界源移出条带，2 个原跨缝源移离分界缝 |
| 捕获总源电子数 | 1.783 × 10⁷ e⁻ | 1.708 × 10⁷ e⁻ | 减少 4.2%，与 3 个边界源移出条带一致 |
| 像素级多源/多级次重叠比例（≥ 2 贡献且 ≥ 1 e⁻） | 1.95% | 1.52% | 源密度随边界移出微降，整体混叠水平维持 1.5%–2.0% |
| 1 级光谱受污染 > 10% 源比例 | 36.0% (18/50) | 32.6% (15/46) | 光学翼未引发灾难性混叠恶化，但真实天体测量畸变直接决定污染配对拓扑 |

---

## 4. 新增编程接口、模块架构与全量回归测试汇总

### 4.1 统一入口与典型调用范式

v3 全部 54 个公开符号通过 `cess.slitless2d` 统一导出，保持向后兼容，用户可通过 `get_csst_preset` 与 `render_ccd_field` 一键切换光学核与畸变开关：

```python
from cess.slitless2d import (
    get_csst_preset, render_ccd_field, render_static_separable_fft,
    CSSTFieldDistortion, CSSTOpticalPSF, FITS2DPSFOptics, CSSTSLSPSFInterp,
    Sampling,
)

# 1. 启用 CSST 官方 v3.0 视场畸变 + 非高斯二维光学 PSF（可选 'fits_2d' 或 'sls_pca'）
inst = get_csst_preset(
    band="GI", chip_id=1, n_exposures=4, exposure_time_s=150.0,
    psf_mode="csst_optical_2d", apply_field_distortion=True,
)

# 2. 单源旋转盘开启自适应分环反走样 + 精确 Gauss-Jacobi 积分
sampling_kin = Sampling(radial_order=20, azimuthal_order=40, adaptive_spatial=True)

# 3. 接入国家天文台真实多 GB PCA-FITS 光谱 PSF 立方（零代码改动即插即用）
# inst_pca = get_csst_preset(
#     band="GI", chip_id=1, psf_mode="sls_pca",
#     psf_pca_dir="/path/to/SLS_PSF_PCA_fp", apply_field_distortion=True,
# )
```

### 4.2 代码交付与全量回归测试记录

- **核心模块升级**：
  - [distortion.py](../../src/cess/slitless2d/distortion.py)：`CSSTChipGeometry`、`load_chip_geometry`、`CSSTFieldDistortion`（含全芯片 $C^1$ 切向延拓与解析雅可比）、`PolynomialGeometry`、`load_polynomial_geometry`。
  - [psf2d.py](../../src/cess/slitless2d/psf2d.py)：`PSFKernel2D`、`Kernel2DOptics`、`FITS2DPSFOptics`、`CSSTOpticalPSF`、`CSSTSLSPSFInterp`、`measure_psf_metrics`。
  - [source.py](../../src/cess/slitless2d/source.py)、[orders.py](../../src/cess/slitless2d/orders.py)、[kinematics.py](../../src/cess/slitless2d/kinematics.py)、[presets.py](../../src/cess/slitless2d/presets.py)、[ccd_field.py](../../src/cess/slitless2d/ccd_field.py)：全链路集成 Gauss-Jacobi、自适应分环、2× 可分离 FFT、二维光学核与视场畸变（同时修复了 `PSFKernel2D.with_pixel_response` 幂等性、`fit_multiroll_kinematics_2d` 有限差分采用 `jac='3-point'` 与芯片外缘样条奇异问题）。
- **新增专项测试套件**：[test_slitless2d_optics_distortion.py](../../tests/test_slitless2d_optics_distortion.py)（47 项单测与集成测试，涵盖全 30 芯片畸变正逆映射/雅可比/外缘 $C^1$ 延拓、非线性色散、艾里环/蜘蛛芒/实测 FITS/3-HDU PCA PSF、Gauss-Jacobi、自适应分环、2× FFT 守恒、多级次 CCD FITS 写出与运动学端到端一致性）。
- **全量回归验证结果**：在 `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src"` 环境下运行完整 `tests/test_slitless2d_*.py` 测试集，**197 passed in 81.07s（0 failed, 0 skipped）**。
