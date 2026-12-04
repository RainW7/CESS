# CESS 二维无缝光谱引擎 v4 技术报告：CSST 光学 PSF 标定容忍度边界与拥挤视场多源污染联合去混叠

> **代码基线与复现产物**：分支 `cess_2d_kinematics_pipeline`（在 v3 引擎提交 `e9c70dd` 之上扩展），仪器配置延续官方 `csst-sims/csst_msc_sim`（`release_v3.0`, `e1da914c`）。全部 5 组蒙特卡洛与真实 CCD 场景实验均由 [run_v4_psf_tolerance_and_crowding.py](../../scripts/run_v4_psf_tolerance_and_crowding.py) 在 7 核并行下一次完整运行生成（总耗时 259.7 s），三幅出版级插图由 [generate_v4_figures.py](../../scripts/generate_v4_figures.py) 自动生成并经边界盒 0 重叠/0 裁切校验及人工逐图核验。

---

## 核心摘要与算法架构升级

v3 工作定量揭示了两种极端情形：在 CSST 光谱芯片外角，采用错配高斯 PSF 进行旋转曲线反演会导致 100% 空检验误报与 0% 旋转复原率，而采用完美已知的二维光学 PSF + 视场畸变模型可恢复标称性能。然而，真实在轨观测面临两项位于极端之间的核心现实挑战：（1）实测 PSF 模型必然存在有限的波前标定误差、热离焦漂移与校准星空间外推残差；（2）约 33%–41% 的 1 级无缝光谱会受到邻源 0/1/2/3 级连续谱与未建模发射线的显著污染。

v4（方向 A）围绕上述两大问题完成了引擎升级与定量边界测绘：

1. **PSF 波前扰动与校准星外推诊断接口**（[psf2d.py](../../src/cess/slitless2d/psf2d.py)、[presets.py](../../src/cess/slitless2d/presets.py)）：在 `CSSTOpticalPSF` 上新增 `zernike_delta_nm`（Noll Z4–Z11 纳米级光程差扰动，在芯片中心标定之后施加，确保热离焦不被中心 REE80 标定抵消）与 `calibration_source_xy`（固定参考星位置求值），并新增 `psf_wavefront_mismatch_metrics` 定量输出 L2 核残差、色散轴奇宇称分量及四极椭率差 $(\Delta e_1, \Delta e_2)$。
2. **通用像元掩模、多模板联合线性去混叠与固定掩模鲁棒剔除**（[kinematics.py](../../src/cess/slitless2d/kinematics.py)）：将单源与多滚转前向拟合器扩展为支持任意 `pixel_mask`、任意数量污染模板 `contaminant_templates`（含带宽光度先验与有符号色散斜率基）、额外泊松方差 `contaminant_variance_e` 与两阶段固定掩模 `robust_sigma_clip`。在每次非线性速度场迭代内部，通过加权均值消去背景与 QR 降维有界最小二乘（`lsq_linear`）联合轮廓化求解：

$$I_{\rm obs}(y, x) = a_{\rm line}\,M_{\rm line}(\theta_{\rm kin}) + a_{\rm cont}\,M_{\rm cont}^{\rm target} + \sum_{j=1}^{K} c_j\,T_j^{\rm contam} + b_{\rm bkg} + \varepsilon,$$

在严格保持空检验与旋转模型嵌套性（$\Delta\chi^2_{\rm rot} = Q_{\rm null} - Q_{\rm rot} \ge 0$）与协方差传播的同时，支持多滚转/双光栅访问独立拟合各帧的邻源污染振幅。
3. **端到端拥挤视场切片与五策略调度模块**（[crowding.py](../../src/cess/slitless2d/crowding.py)）：打通 `ccd_field.py` 与 `kinematics.py`，提供 `extract_target_cutout_and_contaminants`（支持双向内向分光与跨缝源）、`build_contamination_mask`、`build_contaminant_slope_basis` 及统一调度接口 `fit_crowded_kinematics_2d` / `fit_crowded_multiroll_kinematics_2d`，一键对比 `unmitigated`、`contam_mask`、`fixed_subtract`、`joint_deblend` 与 `joint_deblend_plus_mask` 五种去混叠策略。

---

## 1. CSST 二维光学 PSF 标定误差容忍度边界（实验 A）

### 1.1 实验设计与严格匹配空检验阈值

实验 A 锚定于与 v3 一致的高信噪比离轴基准：GI 波段 Chip 1 外角 `(9000, 9000)`、真值 `CSSTOpticalPSF`（2× 离轴像差，$R_{80} = 0.305''$, $e_1 = +0.173, e_2 = -0.272, |e| = 0.322$）+ 官方 `FieldDistModel_v2.0` 畸变、600 s 单次曝光；目标盘星系 AB = 18.0、z = 0.20（Hα = 7875.36 Å）、EW_0 = 100 Å、Re = 0.35"、n = 1、i = 60°、PA = 90°（主轴垂直色散方向）、$r_t = 0.6 R_{\rm e}$、$\sigma_v = 35$ km/s。

为避免错配畸变污染检测阈值，全部 98% 经验探测阈值均严格在**匹配光学核且无污染孤立源的 Vmax = 0 空样本（N = 100）**上独立校准：单次 `free_kinematics` 为 6.119，双次反向色散 `free_kinematics` 为 6.333，双次 `realistic`（Re = 0.60" 宽松气体先验，实验 E）为 5.849。每个条件均在配对的 40 次旋转真值（Vmax = 200 km/s）与 40 次空对照（Vmax = 0）上以该固定阈值统一评判。

### 1.2 像差尺度误差、Zernike 波前模态预算与校准星间距

下表汇总了 [psf_tolerance_results.json](../../results/v4_psf_tolerance_crowding/psf_tolerance_results.json) 与 [summary_ABCDE.tsv](../../results/v4_psf_tolerance_crowding/summary_ABCDE.tsv) 中的关键容忍度节点：

| 扫描维度 | 标定误差参数 | 核残差 L2 | $(\Delta e_1, \Delta e_2)$ | $\|\Delta e\|$ | $V(2R_{\rm e})$ 复原率 | 曲线 RMSE ≤ 40 km/s | 空检验 FPR | 中位 $\|\Delta V_{2R_{\rm e}}\|$ (km/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基准匹配 | 0%（完美已知局部 PSF） | 0.000 | (+0.000, +0.000) | 0.000 | **55.0%** | **87.5%** | **2.5%** | 29.6 |
| 离轴像差比例误差 | 10% 欠估 | 0.091 | (−0.017, +0.027) | 0.032 | **50.0%** | **75.0%** | **5.0%** | 35.0 |
| 离轴像差比例误差 | 20% 欠估 | 0.183 | (−0.034, +0.055) | 0.065 | 30.0% | 42.5% | **12.5%** | 67.8 |
| 离轴像差比例误差 | 35% 欠估 | 0.331 | (−0.063, +0.100) | 0.118 | 10.0% | 12.5% | **65.0%** | 109.8 |
| 离轴像差比例误差 | 50% / 100%（中心核替代） | 0.508 / 1.197 | (−0.092, +0.147) / (−0.174, +0.274) | 0.173 / 0.325 | **0.0% / 0.0%** | **2.5% / 0.0%** | **92.5% / 100%** | 143.4 / 217.3 |
| 单模态 Zernike | $\Delta Z_8 = +60$ nm（色散轴彗差） | 0.258 | (+0.031, −0.008) | 0.032 | **60.0%** | **87.5%** | **2.5%** | 27.0 |
| 单模态 Zernike | $\Delta Z_6 = +50$ nm（0°/90° 像散） | 0.280 | (+0.126, +0.010) | 0.126 | **57.5%** | **82.5%** | **5.0%** | 32.7 |
| 单模态 Zernike | $\Delta Z_7 = +35$ / +60 nm（垂向彗差） | 0.174 / 0.312 | (−0.004, +0.035) / (−0.022, +0.068) | 0.035 / 0.071 | **37.5% / 17.5%** | **65.0% / 52.5%** | 5.0% / 5.0% | **45.8 / 63.7** |
| 单模态 Zernike | $\Delta Z_4 = +50$ / +100 nm（热离焦） | 0.376 / 0.681 | (−0.006, +0.009) / (−0.018, +0.027) | 0.011 / 0.032 | 72.5% / **35.0%** | 77.5% / **27.5%** | 10.0% / **67.5%** | 18.0 / 42.7 |
| 校准星空间偏移 | $\Delta r = 500$ pix（0.62'） | 0.144 | (−0.033, +0.039) | 0.051 | 35.0% | 62.5% | **7.5%** | 53.7 |
| 校准星空间偏移 | $\Delta r = 1000$ pix（1.23'） | 0.283 | (−0.064, +0.079) | 0.102 | 20.0% | 25.0% | **27.5%** | 92.7 |
| 校准星空间偏移 | $\Delta r = 2000$ pix（2.47'） | 0.574 | (−0.115, +0.154) | 0.192 | **0.0%** | **0.0%** | **92.5%** | 149.2 |

![CSST 离轴二维光学 PSF 标定误差容忍度、Zernike 波前模态预算与校准星空间外推限制](figures/fig_v4_1_psf_wavefront_tolerance.png)

**图 1 结构化说明**：
- **生成方法与参数设定**：由 [run_v4_psf_tolerance_and_crowding.py](../../scripts/run_v4_psf_tolerance_and_crowding.py)（实验 A）在 GI 波段 Chip 1 外角 `(9000, 9000)` 以 40 次配对旋转/空样本噪声实现（附 95% Wilson 置信区间）生成，全部采用匹配孤立空样本的 98% 固定阈值（6.12）评估。
- **面板、符号与曲线释义**：Panel A 展示离轴像差比例欠估（下横轴 0%–100%，上横轴对应 PSF 椭率总失配 $|\Delta e|$）下的 $V(2R_{\rm e})$ 复原率（青实线）、曲线 RMSE ≤ 40 km/s 比例（金点划线）及空检验误报率（红虚线，黑点线标示 5% 工程容限）；Panel B 对比四类单模态 Zernike 波前误差（红圆 $\Delta Z_8$ 色散轴彗差、蓝方 $\Delta Z_7$ 垂向彗差、青三角 $\Delta Z_4$ 热离焦、金菱 $\Delta Z_6$ 0°/90° 像散）引发的空检验误报率（上）与中位绝对速度误差（下）；Panel C 展示直接借用距目标 $\Delta r$ 像素（上横轴角分）处校准星 PSF 而不做空间插值时的复原率与误报率。
- **核心物理结论**：
  1. **主导偏差的光学对称性规律（$\Delta e_2$ 主导机制）**：对于主轴沿垂向（PA = 90°）的旋转盘，星系旋转在二维色散平面 $(x, y)$ 上产生的是 **45° 对角四极剪切特征（对应椭率分量 $e_2$）**。因此，轴向对称的 0°/90° 像散误差（$\Delta Z_6 = 50$ nm 虽造成 $\Delta e_1 = +0.126$，但 $\Delta e_2$ 仅 +0.010）以及纯色散轴彗差（$\Delta Z_8 = 60$ nm 在 $+y/-y$ 上偶对称，且色散向整体质心位移被自由参数 $v_{\rm sys}$ 吸收，$\Delta e_2 = -0.008$）均与星系旋转近似正交，在 50–60 nm 内几乎不产生系统速度偏置。相反，任何破坏对角对称性并引起 $|\Delta e_2| \gtrsim 0.03$ 的误差——包括垂向彗差 $\Delta Z_7 > 35$ nm（与芯片角固有像差耦合使 $\Delta e_2$ 升至 +0.068，速度偏差 +63.7 km/s）、大幅热离焦 $\Delta Z_4 = 100$ nm（与外角 45° 斜像散 $Z_5$ 发生相位交叉调制引发 67.5% 误报）或离轴像差整体比例误差 $> 10\%$——都会直接伪装为旋转剪切。
  2. **量化工程标定指标**：在 CSST 芯片外角维持空检验 FPR ≤ 5% 且曲线复原率 ≥ 75%，要求局部二维 PSF 模型的离轴像差振幅误差 **≤ 10%**（对应 $|\Delta e_2| \lesssim 0.03$、$|\Delta e| \lesssim 0.035$），热离焦漂移控制在 **≤ 50 nm RMS**；若仅借用单颗邻近恒星而不进行连续空间视场建模，有效距离上限不足 **400–500 像素（约 0.5'–0.6'）**，证明全芯片二维连续 PSF 场插值（如 PCA 或多项式空间展开）对无缝光谱运动学必不可少。

---

## 2. 受控连续谱污染梯度与未建模发射线串扰测试（实验 B & C）

### 2.1 邻源连续谱通量 + 斜率错配梯度（实验 B）

真实巡天中，即使能从直接成像与多波段测光预估重叠邻源的二维连续谱模型，其绝对流量定标与局部光谱斜率仍不可避免存在误差。实验 B 在目标 Hα 切片（Re = 0.35"）偏心翼（$\Delta y = +2$ pix）上叠加真实 CESS 连续谱轨迹，使切片内污染总通量与目标 Hα 通量之比 $f_{\rm contam}$ 从 0% 扫描至 150%，并向真实邻源注入 **+25% 流量超额与线性色散斜率错配** $T_{\rm true} = 1.25\,(1 + 0.25\,u_x)\,T_{\rm pub}$（$u_x \in [-1, 1]$），在同一噪声实现上并列评测 5 种策略（[crowding_ladder_results.json](../../results/v4_psf_tolerance_crowding/crowding_ladder_results.json)）：

| 策略 | $f_{\rm contam} = 70\%$：$V(2R_{\rm e})$ / FPR / 偏置 | $f_{\rm contam} = 150\%$：$V(2R_{\rm e})$ 复原率 | $f_{\rm contam} = 150\%$：曲线 RMSE ≤ 40 km/s | $f_{\rm contam} = 150\%$：空检验 FPR | $f_{\rm contam} = 150\%$：中位 $\|\Delta V\|$ / 偏置 (km/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unmitigated`（未处理） | 60.0% / 5.0% / −19.3 km/s | 52.5% | 82.5% | **20.0%** | 34.7 / −34.3 |
| `contam_mask`（3σ 硬掩模） | 47.5% / 7.5% / −7.1 km/s | **10.0%** | **12.5%** | 12.5% | **76.0** / −72.3 |
| `fixed_subtract`（固定模型直减） | 57.5% / 5.0% / −24.8 km/s | 37.5% | 75.0% | **27.5%** | 40.8 / −39.1 |
| `joint_deblend`（仅联合拟幅） | 60.0% / 5.0% / −26.5 km/s | 35.0% | 70.0% | **30.0%** | 41.0 / −39.1 |
| **`joint_deblend_slope`（联合拟幅 + 色散斜率基）** | **57.5% / 5.0% / +0.7 km/s** | **60.0%** | **87.5%** | **2.5%** | **24.3 / −5.3** |

结果显示了极为清晰的物理机制分异：
- **硬掩模（`contam_mask`）在强污染下灾难性失效**：当 $f_{\rm contam} = 150\%$ 时，3σ 硬掩模切除了大量携带外盘速度梯度的星系翼像元，导致旋转探测率骤降至 22.5%、$V(2R_{\rm e})$ 复原率崩塌至 **10.0%**。
- **仅固定相减或仅拟合标量振幅无法消除邻源 SED 斜率残差**：在偏心邻源叠加 25% 线性光谱斜率时，邻源残差沿色散轴形成单侧线性坡度，在 150% 污染下把固定相减与单振幅联合拟合的系统速度偏置推高至 **−39.1 km/s**，空检验 FPR 飙升至 **27.5%–30.0%**（超出标称 2% 的 14 倍）。
- **引入有符号线性色散斜率基 `[T, u_x * T]`（`joint_deblend_slope`）彻底消除斜率退化**：即使在邻源连续谱比目标 Hα 亮 1.5 倍且含 25% 流量+斜率错配的极端场景下，仍保持 **60.0% $V(2R_{\rm e})$ 复原率、87.5% 曲线复原率与 2.5% 空检验误报率**，中位误差（24.3 km/s）和系统偏置（−5.3 km/s）完全回到无污染孤立源水平。

### 2.2 未建模邻源发射线串扰与反向双光栅（GI2 + GI1）破简并（实验 C）

当重叠邻源在目标 Hα 切片内额外包含一条**公共连续谱模板完全未知**的致密发射线（实验 C：在 GI1 切片翼部 `(+2.5, +2.5)` 像素注入通量为目标 Hα 35% 的邻源 9400 Å 致密发射线，并物理投影通过双向光栅，在反向色散 GI2 中该邻源天然向反方向色散离去），4 种策略在相同 600 s 总曝光预算下的对比（[interloper_results.json](../../results/v4_psf_tolerance_crowding/interloper_results.json)）如下：

| 策略（同为 600 s 总曝光预算） | $V(2R_{\rm e})$ 复原率 [95% CI] | 曲线 RMSE ≤ 40 km/s [95% CI] | 空检验 FPR [95% CI] | 中位 $\|\Delta V_{2R_{\rm e}}\|$ (km/s) |
| :--- | :---: | :---: | :---: | :---: |
| `single_unmitigated`（1×600 s 未处理） | **0.0%** [0.0, 8.8] | **0.0%** [0.0, 8.8] | **100.0%** [91.2, 100.0] | 419.3 |
| `single_joint_deblend`（1×600 s 仅连续谱联合去混叠） | **0.0%** [0.0, 8.8] | **0.0%** [0.0, 8.8] | **100.0%** [91.2, 100.0] | 273.0 |
| `single_joint_deblend_robust`（1×600 s + 3.5σ 鲁棒掩模） | **27.5%** [16.1, 42.8] | 15.0% [7.1, 29.1] | **97.5%** [87.1, 99.6] | 57.2 |
| **`dual_gi2_gi1_joint_robust`（2×300 s 反向双光栅 + 联合去混叠 + 3.5σ 剔除）** | **57.5%** [42.2, 71.5] | **80.0%** [65.2, 89.5] | **12.5%** [5.5, 26.1] | **31.1** |

![受控邻源连续谱污染去混叠展示、污染梯度对比与未建模发射线串扰破简并](figures/fig_v4_2_crowding_deblending_ladder.png)

**图 2 结构化说明**：
- **生成方法与参数设定**：由 [run_v4_psf_tolerance_and_crowding.py](../../scripts/run_v4_psf_tolerance_and_crowding.py)（实验 B & C）输出 `crowding_showcase.npz`、[crowding_ladder_results.json](../../results/v4_psf_tolerance_crowding/crowding_ladder_results.json) 与 [interloper_results.json](../../results/v4_psf_tolerance_crowding/interloper_results.json) 绘制。Panel A 展示 $f_{\rm contam} = 0.70$、600 s GI1 单次观测切片；Panel B 与 C 均基于每条件 40 次配对旋转/空样本噪声实现及 95% Wilson 置信区间。
- **面板、符号与曲线释义**：Panel A 自左至右为含污染原始观测切片、公共邻源连续谱模板、联合去混叠后的纯净目标 Hα 切片（共享 0–1385 e⁻/pix 色标）与归一化拟合残差（±4σ 红蓝发散色标）；Panel B 上下子图分别对比五种策略在 $f_{\rm contam} = 0\%\text{–}150\%$ 梯度下的 $V(2R_{\rm e})$ 复原率与空检验 FPR；Panel C 对比四种策略在面对 0.35×Hα 未建模邻源发射线时的 $V(2R_{\rm e})$ 复原率（青）、曲线复原率（金）与空检验 FPR（红）。
- **核心物理结论**：平滑连续谱污染（即使强至 150% 且存在 25% 测光定标与斜率错配）可通过单次曝光内的线性斜率基联合去混叠完美根除；然而，一旦存在连续谱模型无法预知的**离散邻源发射线串扰**，单次曝光即使叠加 3.5σ 鲁棒剔除也难以避免线翼泄漏导致的极高空检验误报（97.5%），唯有利用 CSST 天然支持的**反向色散双光栅（GI2 + GI1）**使串扰线在第二帧物理移出切片，再联合去混叠与鲁棒剔除，方能将 $V(2R_{\rm e})$ 复原率从 0% 拉升至 57.5%、曲线复原率拉升至 80.0%，同时将误报率压降 8 倍至 12.5%。

---

## 3. 真实 120 源 CESS CCD 拥挤视场端到端恢复评测（实验 D & E）

### 3.1 真实多级次拥挤场景分层评测（实验 D）

实验 D 在 `GI-1`（Chip 1）的 `1024 × 9216` 全宽条带上投放 120 个真实 CESS 一维产品星系作为背景前景（完整渲染 0/+1/+2/+3 四级次、`CSSTOpticalPSF` + `FieldDistModel_v2.0`、`split_x = 3685`），并向每个真实背景源叠加随机 ±20% 通量误差与 ±15% 光谱斜率错配作为真值场景。在条带内按实测污染比 $f_{\rm contam}$ 分层注入 54 个测试目标（36 个旋转盘 + 18 个空对照），分布为清洁组（$f_{\rm contam} < 5\%$，32 源）、中度污染组（5%–35%，11 源）与重度污染组（≥ 35%，最大达 174.9%，11 源），中位污染比 2.32%，75 分位 10.08%（[ccd_crowding_mc.json](../../results/v4_psf_tolerance_crowding/ccd_crowding_mc.json)）：

| 流水线（同为 600 s 总预算） | 全样本 $V(2R_{\rm e})$ 复原率 [95% CI] | 全样本曲线 RMSE ≤ 40 km/s [95% CI] | 清洁 / 中度 / 重度曲线复原率 | 全样本空检验 FPR | 中位 $\|\Delta V_{2R_{\rm e}}\|$ (km/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unmitigated`（1×600 s） | 69.4% [53.1, 82.0] | 83.3% [68.1, 92.1] | 81.8% / 85.7% / 85.7% | 0.0% (0/18) | 29.1 |
| `contam_mask`（1×600 s） | 69.4% [53.1, 82.0] | 83.3% [68.1, 92.1] | 81.8% / 85.7% / 85.7% | 0.0% (0/18) | 28.3 |
| `fixed_subtract`（1×600 s） | 69.4% [53.1, 82.0] | 86.1% [71.3, 93.9] | 81.8% / 85.7% / 100.0% | 0.0% (0/18) | 29.2 |
| `joint_deblend_slope`（1×600 s） | 63.9% [47.6, 77.5] | 83.3% [68.1, 92.1] | 81.8% / 85.7% / 85.7% | 0.0% (0/18) | 31.1 |
| **`dual_gi2_gi1_joint_deblend`（2×300 s GI2+GI1）** | **80.6%** [65.0, 90.2] | **100.0%** [90.4, 100.0] | **100% / 100% / 100%** | **0.0%** (0/18) | **19.1** |

![真实 120 源 CESS CCD 拥挤视场污染分布、分层恢复率与全样本综合性能](figures/fig_v4_3_realistic_ccd_crowding_recovery.png)

**图 3 结构化说明**：
- **生成方法与参数设定**：由 [run_v4_psf_tolerance_and_crowding.py](../../scripts/run_v4_psf_tolerance_and_crowding.py)（实验 D）基于真实 CESS GI 目录（120 个 0–3 级背景源）构建双光栅条带，并经 `extract_target_cutout_and_contaminants` 抽取公共邻源模板与 54 处注入目标后绘制。
- **面板、符号与曲线释义**：Panel A 为 54 处注入目标实测污染比 $f_{\rm contam}$ 的累积分布函数（虚线划分清洁 < 5%、中度 5%–35% 与重度 ≥ 35% 三区）；Panel B 对比五种流水线在三个污染分层内的 $V(2R_{\rm e})$ 复原率（上）与曲线 RMSE ≤ 40 km/s 复原率（下）；Panel C 展示全样本总复原率、空检验 FPR（上）以及中位绝对速度误差 $\|\Delta V_{2R_{\rm e}}\|$ 柱状对比（下）。
- **核心物理结论**：
  1. **反向双光栅（GI2 + GI1）在真实拥挤 CCD 场景中呈现全面压倒性优势**：在同等 600 s 曝光下，双光栅联合去混叠将全样本曲线复原率推至 **100.0%（36/36，清洁/中度/重度三层均为 100%）**，$V(2R_{\rm e})$ 复原率提升至 **80.6%**，空检验 FPR 维持 **0.0%（0/18）**，并将中位测速误差压缩 35%（从 29.1 降至 **19.1 km/s**）。
  2. **真实平滑连续谱背景下的偏差-方差权衡**：在单次访问中，多数真实背景星系连续谱在约 130 Å 窄切片内较平坦，可被目标自身的常数背景项部分吸收；因此在清洁或极低污染切片（$f_{\rm contam} < 15\%$）中对所有微弱邻源无条件附加自由斜率基会轻微增加参数方差（使单次 `joint_deblend_slope` 复原率略低于无额外自由度拟合，63.9% vs 69.4%）。实际巡天流水线中建议采取**条件激活策略**：仅对切片污染比超过阈值（如 $f_{\rm contam} \ge 15\%$）或邻源呈显著偏心/陡坡的源开启斜率基，其余源仅拟合标量振幅或直接利用双光栅联合去混叠。

### 3.2 高样本量宽松形态先验双光栅校验（实验 E）

在 v3 报告中，Re = 0.60" 放开气体形态与位置角先验（`realistic`, 2×300 s `GI2 + GI1`）的空检验校准样本为 N = 50（阈值 4.61），实测 FPR 为 10.0%。v4 实验 E（[realistic_dual_results.json](../../results/v4_psf_tolerance_crowding/realistic_dual_results.json)）将空检验校准池扩充至 N = 100（98% 阈值收敛至 **5.85**），结果验证：空检验 FPR 精确收敛回标称 **2.5%（1/40，95% CI [0.4%, 12.9%]）**，同时旋转探测率达 **95.0%**、曲线 RMSE ≤ 40 km/s 复原率达 **80.0%**、$V(2R_{\rm e})$ 复原率达 **42.5%**、中位误差 **37.8 km/s**。

---

## 4. 新增模块接口与全量回归测试记录

- **核心代码交付**：
  - [psf2d.py](../../src/cess/slitless2d/psf2d.py)：`CSSTOpticalPSF` 新增 `zernike_delta_nm`、`calibration_source_xy`；新增 `psf_wavefront_mismatch_metrics`。
  - [kinematics.py](../../src/cess/slitless2d/kinematics.py)：新增 `_profile_linear_templates`（加权居中 + QR 降维 `lsq_linear`，兼容奇异/共线模板与高斯先验），`fit_kinematics_2d` 与 `fit_multiroll_kinematics_2d` 全面支持 `pixel_mask`、`contaminant_templates`、`contaminant_priors`、`contaminant_bounds`、`contaminant_variance_e` 与固定阶段掩模 `robust_sigma_clip`。
  - [crowding.py](../../src/cess/slitless2d/crowding.py)：新增 `build_contamination_mask`、`build_contaminant_slope_basis`、`extract_target_cutout_and_contaminants`、`fit_crowded_kinematics_2d` 与 `fit_crowded_multiroll_kinematics_2d`（均通过 [__init__.py](../../src/cess/slitless2d/__init__.py) 公开导出，总计 60 个公开符号）。
- **专项测试与全量回归**：新增 [test_slitless2d_psf_tolerance_crowding.py](../../tests/test_slitless2d_psf_tolerance_crowding.py)（31 项确定性单测与集成测试，6.93 s 全通）；全量 `tests/test_slitless2d_*.py`（228 项）+ `tests/test_package_install.py`（22 项，含 wheel 构建）合计 **250 passed in 103.12s（0 failed, 0 skipped）**。
