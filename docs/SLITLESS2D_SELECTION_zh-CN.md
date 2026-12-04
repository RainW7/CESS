# 条件二维场景中的迹线候选源

`cess.slitless2d.selection.select_trace_candidates` 使用明确给定的静态
Gaussian 源、Gaussian PSF、单一 affine trace 和响应，对探测器画布生成
**保守候选集**。它只决定哪些已提供坐标的源值得进一步模拟，不读取星表、
判定科学质量或计算真实 CSST 的 WCS/仪器几何。

输入坐标是未色散参考位置 `(x,y)`，单位 pixel，整数为像元中心；形状是
`(ny,nx)`，原点是 `image[0,0]` 的整数全局 `(x,y)`。输入 `(N,2)` 行序
不变：`candidate` 为可能相交，`outside` 为 kσ 有限核的包围盒不相交，
`unprojectable` 为坐标含非有限值，`no_trace` 为响应与有效 beam 的
dx 范围无正宽交集。全零响应明确报错。调用方须保留未投影和质量异常源，
不能静默当作没有污染。

算法先把具有正效率的分段线性响应波长区间保守包络起来，与 `dx_range`
相交；若有多个响应区间，区间之间的零效率部分也可能保留为假阳性。用
affine 轨迹两端的 dx、dy 构造矩形包围盒，两个方向分别扩张
`k_sigma * max_lambda(sqrt(sigma_source**2 + sigma_PSF(lambda)**2))`，
与探测器真实像元外边界相交即为候选。PSF 的幂律在正波长上单调，因此
端点足以确定最大宽度。半开 beam 端点被保守包含；倾斜迹线的矩形角点
可能产生额外候选。

源与 PSF 的 Gaussian 尾部实际无限延伸。对单个符合上述模型的源，在任何
波长，超出 kσ 矩形的归一化概率至多为 `4 * Phi(-k)`；默认 k=6 对应约
3.95×10⁻⁹。它是**单源相对概率上界**，不是所有漏选源的电子数上界；
极亮源、其他目录、坐标不可投影源或错误的形态/几何都可能增加实际遗漏。
适当时须进一步估算源亮度、扩张范围和残余污染，不能把此条件候选集叫作
完整星表或真实 CCD 成像。

```python
import numpy as np
from cess.slitless2d import LinearGeometry, Response, IntrinsicGaussian, GaussianOptics
from cess.slitless2d.selection import select_trace_candidates

sources = np.array([[-10., 5.], [-100., 5.], [np.nan, 0.]])
selection = select_trace_candidates(
    sources, (10, 10), origin_xy=(0, 0),
    geometry=LinearGeometry(100., 1.),
    response=Response([110., 120.], [1., 1.]),
    intrinsic=IntrinsicGaussian(.2, .2), optics=GaussianOptics(.8, .8), k_sigma=6.)
# status: candidate, outside, unprojectable
```

不能把某一位置单独拟合/读取的 `source_xy_detector` 锚定几何批量用于
其他位置；函数将明确拒绝。场依赖 trace、不同源形态或源相关 PSF 必须
分组或逐源提供并另行验证。本函数不生成 flux，也不调用现有一维模拟。
