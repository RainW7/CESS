# 多色散方向的二维运动学恢复

`cess.slitless2d.rolls.fit_roll_profiles` 将同一星系的独立曝光一起拟合。每次曝光使用自己的二维像元、误差和经过数值验证的 `JointLibrary`。探测器 +x 轴在所选天球切平面的逆时针角为 `roll_deg`，有向天球气体 PA 等于模板中的探测器 PA 加 `roll_deg`。例如，同一天球主轴 PA 为 0°，若两次曝光的探测器 PA 为 0° 与 90°，应分别指定 roll 为 0° 与 −90°。将有向轴转 180° 会翻转速度符号，接口会检查这个约定。

所有曝光共享有符号投影 Vmax、Rt、气体 Re、气体 PA 偏移、相对 PSF x 宽度修正、谱线和连续谱振幅。Gaussian 先验对这一组物理参数计一次。每幅图单独拟合一个常数背景偏移。参考库的电子数按实际与参考曝光时间之比缩放。每次读出的背景、读噪和对角方差应与该次观测对应。配准、相对波长零点、曝光标定、倾角及像元尺度在此接口中给定。

```python
from cess.slitless2d.rolls import RollExposure, fit_roll_profiles, summarize_roll

# science_frames 含已知背景，单位 e/pixel。variance_frames 为每幅图的 e² 方差。
views = [RollExposure(exposure_id=f'visit-{j}', library=libraries[j],
                      science_e=science_frames[j], variance_e2=variance_frames[j],
                      exposure_s=300, background_e=66, roll_deg=angle,
                      pixel_scale_arcsec=0.074)
         for j, angle in enumerate([0, -90])]
profiles = fit_roll_profiles(views)
free_rt = summarize_roll(profiles)
with_rt_prior = summarize_roll(profiles, rt_log_prior_sigma=0.70)
```

`profiles` 保留各个原 Rt 网格点的惩罚目标和求解状态，`background_offsets_e` 给出各访次的背景偏移。`delta_chi2_null` 沿用单方向接口，存储零速和自由旋转的惩罚目标差 ΔQ。需要对每种曝光组合单独用匹配零速图像校准阈值，再用独立零速图像评估误报。关于有限半径、触界和诊断区间，见同目录的联合恢复指南。

命令行示例在 `examples/slitless2d_roll_recovery.py`。从 `/Users/rain/CESS` 运行 `python examples/slitless2d_roll_recovery.py visits.json --index 0 --output new_fit.json`。JSON 键 `visits` 是列表，每项给出 `id`、`library`、`npz`、`science_key`、`exposure_s`、`background_e`、`roll_deg` 和 `pixel_scale_arcsec`。`variance_key` 指向公开方差数组。若用 `read_noise_e` 代替，程序按 `max(SCI-background,0)+background+read_noise_e²` 构造实验使用的方差代理。数据与库路径相对于 manifest 或使用绝对路径。每个 SCI 可以是二维图像，或第一维为试验序号的一组图像。
