# 条件联合运动学恢复

本模块在 `cess.slitless2d.joint` 中独立实现，保留原 `recovery.fit_profile` 和一维生产路径。它用于同一批二维 SCI 的联合模型试验，不是 CSST 仪器定标。

## 参数与观测模型

气体采用源平面 Sérsic 分布和 arctan 旋转曲线：

`V_los(R,phi) = (2/pi) Vmax_projected atan(R/Rt) cos(phi)`。

Vmax_projected 单位 km/s，Rt 与半长轴 Re 的单位为像元。气体 Re、气体 PA 和 PSF 的色散方向标准差可围绕公开先验中心变化；PSF 同时作用于谱线和连续谱。连续谱形态、气体 Sérsic n、轴比、倾角、线宽和系统波长仍固定。因而本实现尚未覆盖任意形态或仪器失配。

允许域：Vmax_projected 为 [-400,400] km/s；气体 Re 比值与 PSF sigma_x 比值为 [2/3,1.5]；PA 偏差为 [-30,30] deg。Rt 使用调用方提供的正值网格，实验保持原有 7 个 Rt 节点。当前模型库的参数域不是通用默认仪器知识。

联合目标函数为固定观测数据方差下的像元 chi-square，加上外部 Gaussian 先验惩罚。ln(gas Re/Re0)、delta PA、ln(PSF sigma_x/sigma_x0) 的示例先验标准差分别为 0.30、20 deg、0.20。线与连续谱振幅非负，背景偏移自由；这三个线性参数解析 profile。零速与旋转模型使用完全相同的干扰参数和惩罚。

`fit_joint_profiles` 在每个 Rt 网格点连续优化速度与干扰参数；正、负速度初值及嵌套零速候选共同防止遗漏普通局部极小值，但不构成全局最优证明。`summarize_joint` 可对已完成的 profile 添加显式 ln(Rt/Re0) 先验，不需要重复拟合。示例 sigma=0.70、中心 Re0。先验收紧的 Rt 必须标为“先验条件下”，不能声称是数据独立测得的 Rt。

如果已选出的最小目标解没有正常收敛，求解器会重新尝试，并在需要时使用有界 SLSQP 备用方法；备用结果必须正常收敛且目标不劣于原解。仍不收敛时保留失败状态，不能丢弃该样本后计算成功率。

## 加速模型与强制数值门槛

`NarrowLine` 用源平面极坐标积分、高斯像元积分和矩阵乘法生成模型；仅支持恒定高斯 PSF、近水平 affine trace（|slope| <=0.005）、sigma_v <=50 km/s。局部 Doppler 位移先于响应与色散。它近似忽略线宽引入的小量 xy 协方差及线宽内部响应变化，不能直接替代生产图像生成器。

`build_library` 以确定性 Chebyshev 插值及 SVD 图像基压缩这一模型。`JointLibrary.validate` 使用未参与建库的公开参数抽样和域角点，与原 `render_component` 比较；不读取 SCI 或注入真值。必须通过验证后 `JointObjective` 才接受该库。门槛、验证振幅上限和适用域存入库 metadata。实际拟合振幅超过验证上限时须追加相应数值审核，不能静默沿用门槛。

方差必须由观测数据或独立误差模型提供；不要输入模拟 truth EXPECTED 作为拟合方差。本次比较沿用 `max(SCI-background,0)+background+read_noise^2` 的公开代理。该代理忽略像元协方差且与观测噪声相关，属于原基线共同的条件假设。

## 最小调用

```python
from cess.slitless2d.joint import build_library, fit_joint_profiles, summarize_joint

library = build_library(public_model)
gate = library.validate()
if not gate['passed']:
    raise RuntimeError('Numerical validation failed')
library.save('joint_library.npz')
profiles = fit_joint_profiles(science_minus_background, variance, library)
free_rt = summarize_joint(profiles, public_model)
prior_rt = summarize_joint(profiles, public_model, rt_log_prior_sigma=0.70)
```

`public_model` 合同与原 `experiment` 的 `public/case_*/model.json` 相同；必须显式提供谱线、连续谱、仪器、位置、ROI、采样和 Rt 网格。模型库可在相同公开条件的不同亮度及噪声重复间复用。

## 解释结果

- profile 是干扰参数最小化，不是 Bayesian 后验边缘化；给定 delta chi-square 的区间是诊断集，未经覆盖率校准。
- 新拟合器不计算完整 Vmax profile 区间；输出中的全域占位不能用作置信区间或覆盖率统计。
- 低曲线 RMS 不等于 Rt 已被测得。并列报告 Vmax、Rt 的触界/全域情况与有限半径 V(2Re0) 的误差。
- 检测阈值应由独立零速校准集合针对每个方法重新计算，随后在另一批零速图像上报告误报率。噪声重复是给定条件下的试验单位，不代表独立星系总体。
- 原始基线、SCI、拟合输出、失败、计算成本及先验敏感性都需要保留。局部测试和数值验证不能替代真实仪器校准。

为兼容原评分接口，联合结果的 `delta_chi2_null` 字段存放零速与旋转的**惩罚目标差 delta Q**，包含两模型各自最小化后的 Gaussian 先验项；它不是原始像元 chi-square 差。`chi2_min` 才是最佳模型的原始像元项，`penalized_min` 是总目标。必须重新用联合方法的零速样本校准检测阈值，不能直接使用传统 chi-square 分布或 v1 阈值。

已有验证模型库时，可运行 `examples/slitless2d_joint_recovery.py`，显式指定 `--library`、`--observations`、`--index` 与新的 `--output`。它接受原试验的公开 SCI/variance NPZ；默认不加 Rt 先验。`--rt-log-prior-sigma 0.70` 启用可选 Rt 惩罚。单幅拟合只输出 profile 与估计，不在缺少独立零速阈值时宣称旋转检出。
