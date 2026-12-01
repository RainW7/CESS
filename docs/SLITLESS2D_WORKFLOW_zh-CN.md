# CESS 二维源、运动学恢复与 CCD 条件研究工作流

本模块独立于 CESS 一维生产路径。它提供可运行的参数化二维模型、分离的注入/恢复/评分命令和指向天区 CCD 场景接口。历史 GI 等配置、分界位置、PSF 与响应组成均需用户明确指定；现有实现不是 CSST 实测定标。

## 快速生成 0、1、2 级光谱

从仓库根目录执行（将输出换成一个尚不存在的目录）：

```sh
env PYTHONPATH=/absolute/path/to/CESS/src \
  /path/to/cess/python -m cess.slitless2d render \
  /absolute/path/to/CESS/examples/slitless2d_parametric.json \
  --output /absolute/path/to/new-output
```

`python -m cess.slitless2d --help` 列出四个命令：`render`、`generate`、`recover`、`score`。它们不改动一维 CLI，不修改原始输入，也不覆盖既有输出目录。科研示例默认只证明所声明条件下的模型行为。

修改 JSON 中的 `sources[].components[]` 即可设置不同气体和恒星分量：

| 字段 | 定义 |
|---|---|
| `morphology.re_pixel` / `re_arcsec` | PSF 前半长轴有效半径；角秒需显式像元尺度，两者只选一项 |
| `morphology.n` | Sérsic 指数，支持 0.5–8；必须通过具体参数下的求积检查 |
| `morphology.axis_ratio` | 投影轴比 b/a；不自动据此推断倾角 |
| `morphology.pa_deg` | 从探测器 +x 逆时针测量的长轴角度 |
| `rotation.vmax_km_s` | 带符号的内禀渐近圆周速度 |
| `rotation.rt_pixel` | 盘平面的旋转曲线转折半径，独立于光分布 Re |
| `rotation.inclination_deg` | 0° 为面朝向，90° 为侧向 |
| `rotation.systemic_velocity_km_s` | 相对于已给系统波长的附加视向速度，默认 0 |
| `sigma_v_km_s` | 源平面额外 Gaussian 速度宽度；不是自动设置的仪器 LSF |

采用 `V(R)=(2/π)Vmax arctan(R/Rt)`，`v_los=V(R) sin(i) cos(phi)+v_systemic`。局部速度与谱宽在源平面施加，再依次进入谱级响应、色散映射、Gaussian 光学核和一次精确矩形像元积分。气体和连续谱分量可以具有不同形态和速度；设置 `rotation: null` 得到静态分量。输入光通量相对于无限 Sérsic 总量定义，有限源尾、波段、迹线与画布截断均不重新归一。

## 光谱输入

支持以下 `spectrum.type`：

- `line`：`wavelength_A` 与积分 `flux_erg_cm2_s`，或 `rest_wavelength_A`、`redshift` 与观测积分流量。红移移动波长；给定流量须已包含距离效应。
- `flat_fnu`：`range_A` 加 `ab_mag` 或 `fnu_ujy`。AB 转换使用 `10**((23.9-m)/2.5)` μJy。
- `array`：显式 `wave_A`、`fnu_ujy` 与可选 `provenance`。
- `bayesed`：原始文件 `path`、`source_row` / `source_id` 和必要时的 `sed_dataset`。
- `cess_linked`：`input_path`、`product_path`、`product_row` 和可选 `sed_dataset`。先核对原输入 SHA、行索引、ID 与质量策略，然后读该源的原始 SED。

**一维含噪或已带形态/LSF 展宽的观测光谱不等同于本征谱。** `cess_linked` 利用 CESS 产品关联源和原始谱，而不是把一维噪声或形态展宽再卷积一次。显式数组输入允许用户有意识地保留已有模板展宽；模块不反卷积、也不宣称已得到指定本征分辨率。模板原始波长须覆盖所有 Doppler 节点所需的波段，缺失覆盖会报错。

## 谱级、分光方向与输出

`instrument.type=explicit` 为每个谱级指定 `response.wave_A/efficiency`、`geometry` 和可选 PSF。一般接口接受任意整数谱级，包括 +3。`instrument.type=legacy` 读取指定 `config_path`、`response_directory` 和 `orders`；当前核实的映射为 B=0、A=+1、C=+2、D=-1、E=-2，没有第三阶资源时不会伪造。

legacy 模式强制给出 `detector_to_config_offset`。历史零级迹线拼写问题需 `accept_zero_trace_typo=true` 明确启用；原资源不改动。负效率默认报错，只有设置 `clip_negative_response=true` 才在内存截零并记录数量。响应按完整 photon-to-electron efficiency 使用，不额外乘镜面/QE；这是需要核实的历史约定。

资源若声明 FITS 单位，会把波长转换为 Angstrom，把效率转换为无量纲或 electron/photon；带物理流量单位的 sensitivity 不被当作效率。无 TUNIT 的历史资源明确记录单位假设。各阶响应须由用户提供一致的能量/光子分配；程序不会推断真实谱级间效率预算。场依赖迹线在每个源中心求值并冻结为局部仿射映射，未描述横跨大型延展源的高阶场变化。

`detector.inward_dispersion` 包含 `split_x` 和 `provenance`。源在分界左侧时 +1 级朝 +x，右侧时朝 -x；所有谱级采用同一迹线反射，星系形态与速度场不翻转。恰在分界上选右侧。历史示例用 `round(width*0.4)`；这只是可重现的历史设定，不是已核验的 CSST 分界定标。它按源中心决定域，不解决跨分界延展源的真实光学传递。

`observation.fits` 保存 `SCI`、`SOURCE`、`EXPECTED`、`BACKGROUND`、`VARIANCE`、各 `ORDER_+0/+1/+2` 等图像，以及 JSON `PROVENANCE`。电子数以整次曝光计，方差为 electron²。先叠加所有无噪源及谱级，再抽取一次 `Poisson(source+sky+dark)` 和一次 Gaussian 读噪。`SCI` 包含背景；`EXPECTED/VARIANCE` 是模拟期望，不能自动当成真实观测恢复中已知的量。

## 指向天区和 CESS 星表

`pointing` 明确给出 ICRS `ra_deg/dec_deg`、`pixel_scale_arcsec`、零基 `reference_pixel_xy` 和 `roll_deg`。roll=0 时 +x 向西、+y 向北；roll 是 +y 从北朝东的方位角。当前为理想 TAN WCS，没有真实焦平面畸变。FITS WCS 只映射未色散的参考位置；光谱像元的波长另需源和谱级迹线。

`catalog` 可提供原输入和 CESS 产品路径，并可用 `product_rows` 指定小样本；省略时保留所有产品行的选择记录。必须声明 `re_definition` 为 `circularized` 或 `semi_major`，以及 `pa_frame=detector_ccw_from_x`。前者会将圆化半径除以 sqrt(q) 转为半长轴；历史随机形态不会因此成为实测气体形态。

`detector.source_domain_xy=[xmin,ymin,xmax,ymax]` 是必须显式给出的星表投影域，防止把远离 CCD 的源位置带入未经验证的场依赖多项式。它需要足够包含场外色散流入；过小的域会漏掉污染，因此来源和完整性限制保存在结果中。各源随后按有限 Sérsic、PSF 和各阶谱迹线包围盒求交，中心在 CCD 外但谱进入 CCD 的源会保留。无效行保留 ID/原行/质量标记并跳过。

`catalog.max_sources` 是硬资源上限，超过即报错，不截取前 N 个源。`detector.max_memory_mb` 在分配图像前检查内存估算；`save_order_images=false` 可减少全幅内存。建议先运行 CCD 裁切条带，再根据实际资源运行全幅。有限尾部、输入星表范围和指向本身均不构成天空完整性证明。

## 旋转曲线实验

配置 schema 为 `cess.slitless2d.experiment.v1`。`settings` 给出独立数值精度、噪声重复次数、公共 Vproj/Rt 网格及阈值规则，`cases` 给出 `ab_mag`、`redshift`、`re_arcsec`、`pa_deg`、`vmax_km_s`，可另外设置倾角和受控失配。先导采用平坦 fν 连续谱与固定 rest EW 的单 Hα 线。改变红移保持表观星等和角大小，移动线中心并改变观测 EW，不自动施加宇宙学暗化。

```sh
python -m cess.slitless2d generate experiment.json --output new-run
python -m cess.slitless2d recover --public new-run/public --output new-run/recovery
python -m cess.slitless2d score --truth new-run/private/truth.json \
  --recovery new-run/recovery --output new-run/scores
```

恢复只需 `public/`：公共模板、SCI 和由 SCI 构造的方差代理。`private/` 可以移走。该隔离不是操作系统权限沙箱，生成与拟合仍共享物理模型。实际运行应显式设置解释器、PYTHONPATH 和线程数；上面的相对路径以项目根目录为工作目录。

拟合自由参数是带符号 `Vproj=Vmax sin(i)`、独立 Rt、非负线幅、非负连续谱幅及背景偏移；形态、倾角、波长零点、PSF 和线宽目前固定。采用离散 profile 最小化，不是后验边缘化。Vmax 去投影依赖所给倾角；小于分辨能力的 Rt、覆盖整个搜索域的 profile 和最佳解触界需明确报告。

分别计数：旋转检出、投影速度误差达标、曲线形状达标、两者与检出的联合成功、数值失败和触界。零速校准与零速验证独立；用校准样本 Δχ² 次序统计量设定阈值，并在独立验证样本报告误报比例。不得把 Δχ²=9 固定写成 3σ。成功率的 Wilson 区间只对应固定场景的独立噪声重复；有限参数网格不是 CSST 星系总体抽样。所有计划格、数值门槛失败和完整分母均保留。

平坦速度 profile 没有可解释的唯一估计，其误差记为缺失，不进入误差中位数；仍保留在成功率分母中。中位数另外记录有效分母。固定 Delta chi2 的 profile 集合和曲线包络只是诊断，不能直接称为已校准置信区间。生成阶段目前不支持原位续跑；新运行使用新目录并保留已有失败产品。

## 科学验证要求

单次代码成功只证明产物生成。科学使用还需：源面积分/谱积分/画布与 PSF 尾细化；各谱级流量与坐标检查；真实响应/PSF/LSF 定标；形态和波长先验误差；邻源污染及完整星表；更独立的生成模型；多线、多 roll 与必要的后验推断。代码提供参数化 arctan 曲线，不从单幅图像无条件恢复任意非参数旋转曲线。

方法参考：Outini & Copin (2020), A&A 633 A43, [doi:10.1051/0004-6361/201936318](https://doi.org/10.1051/0004-6361/201936318) 的源平面正向思想；本模块采用的 arctan 形式与 [Danhaive & Tacchella (2025), geko](https://arxiv.org/abs/2510.07369) 一致。前者使用 tanh 曲线且 PA 相对于交叉色散方向，本模块 PA 从 +x 定义，不能直接逐数值对照。HST/JWST 的恢复精度不移植为 CSST 性能。
