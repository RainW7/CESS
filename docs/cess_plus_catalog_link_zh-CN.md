# 原始 BayeSED 与 CESS 产品的有界关联

`cess.slitless2d.catalog_link.link_product(raw_path, product_path)` 对一个原始文件和一个 CESS simulation 产品建立只读关联，支持显式 schema 2.5/3.0。它不连接服务器、不投影天空坐标、不读取模拟的一维光谱充当本征谱。

首次关联流式计算原始文件的完整 SHA256，与产品记录的 `input_sha256` 比对；缺失或不匹配报错。全量检查产品 `input_row_indices` 的范围和唯一性，并分块按原始行核对 ID，要求 ID dtype 相同。不同原始行的重复 ID 允许存在，以行号区分。产品可以是原始文件的子集或分片，关联成功不代表覆盖整个原始星表；零行产品不能定义关联并予以拒绝。产品的文件 stat 在关联前后检查，但不是产品文件内容 SHA，无法替代完整性清单或对活动写入的锁定。仅对已完成且不再变化的产品使用。`source_rows`、`ids`、`data_mask`、`quality_flags` 维持产品行顺序，不删除或修补原始行。

只接受质量标记符合当前 `cess.input-quality.v1` 元数据及 mask=1/flags=0、mask=2/flags非零契约的产品；缺失字段、未知标记或策略不符时拒绝猜测。`linked.spectrum(product_row)` 对有效行从原文件读取经该行 ID 核对的光谱，对 mask=2 返回 `None`。这是保守复用一维产品质量决定；flag 256 指一维波段谱支持不足，不表示原始 SED 损坏，也不单独判断二维模型可用性。读取前后检查两个文件的 stat；这些检查不是文件系统锁。

可以显式传入 `allow_1d_support_only=True`，仅对质量标记**恰好为 256** 的行尝试读取原始光谱；包含其他位的混合标记仍一律跳过。例外实际触发时必须提供目标响应的 `required_observed_range_aa=(min_A, max_A)`，否则报错；这里只检查观测系原生波长端点覆盖，不验证 LSF padding、窄线采样或最终物理有效性。默认不启用，产品行、mask 和标记都不会改变。返回光谱的 provenance 保留产品 revision 和原标记，并记录例外是否实际应用。原始输入适配器的数值质量检查仍会执行；二维模型的响应、形态和采样仍需另外验证。此选项不建立 D5 一维支持，也不将既有 D4 光谱转换成 D5。

关联只对同一对象计算一次原始文件 SHA，不在逐源读取时重新哈希。原始光谱按 `best_fit/wavelength_rest` 的 μm 和 `best_fit/z` 移动波长，保留输入 fnu 的 μJy 归一；多 `spec_*` 必须显式传入 `sed_dataset`。ID、行和输入 SHA 相符也不能证明所选光谱分量与历史一维运行选择一致，应分别记录并核实。`Spectrum.provenance` 保存源选片和该产品的身份及质量状态；产品路径和 stat 不等于产品全文哈希。

## 调用

工作目录 `/Users/rain/CESS`，使用环境解释器时设 `PYTHONPATH=/Users/rain/CESS/src`：

```python
from cess.slitless2d.catalog_link import link_product

linked = link_product('/absolute/original.hdf5', '/absolute/simulation.hdf5')
for product_row in range(len(linked.source_rows)):
    spectrum = linked.spectrum(product_row, sed_dataset='best_fit/spec_example')
    if spectrum is None:
        # Record linked.source_rows[product_row], linked.ids[product_row],
        # linked.data_mask[product_row], linked.quality_flags[product_row].
        continue
    # supply independently defined source morphology, optics and geometry
```

`spec_example` 是需要替换的占位符；只有唯一 `spec_*` 时可省略。原始 source 文件哈希每次创建新关联对象都需要重新计算；批量读取应复用对象。无法使用任意 CCD 星表替代实际天空到探测器 WCS、谱级映射、PSF 及完整源选择。

例如在已知二维响应范围为 7950–8050 Å 时，可调用 `linked.spectrum(product_row, allow_1d_support_only=True, required_observed_range_aa=(7950., 8050.))`；必须记录实际筛选策略，且不要把历史一维 mask 的数量当成二维可用源的科学分母。

## 本轮本地检查（2026-10-30）

本地 1058 MzLS 原始输入 `/Users/rain/emulator/CESS_input/seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10.hdf5` 与 `/Users/rain/emulator/CESS_output_all/CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10_23492.hdf5` 关联时，实际计算原始输入 SHA256 `e621c2c7d5185ed54c7bc557f8cd74f456362429186f0b8752ee06494d5d743a`，与产品 provenance 相同；全部 23492 行 ID 按源行匹配。23488 行 mask=1，4 行 mask=2/flag=64（原始行 10476–10479）；第一行 ID `12091566` 成功读取 2079 点，第一条被标记行为 `None`。产品记录的 revision 是 `20261024-D4`，不是已核验的 D5/Gravity 产品。此只读验证不确认科学模型、产品的完整文件身份、其他文件或服务器状态。

用户确认本地 1058 样本整体内容和数据可用于 D5 研究；这里保留产品原始 D4 身份，且任何需要 D5 配置的光谱或观测量仍须按 D5 条件单独生成。该产品没有只含 256 标记的行，因此本选项的行为由可控合成样本验证，不可误称从本样本验证了 flag 256 的真实情况。
