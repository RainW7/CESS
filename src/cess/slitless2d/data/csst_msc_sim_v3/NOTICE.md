# Attribution & Provenance Notice (`csst_msc_sim_v3`)

All instrument configuration, throughput, focal-plane geometry, optical field distortion, and sky background files in this directory are adapted from the official **CSST Main Survey Camera Simulator (`csst-sims/csst_msc_sim`)**, developed and maintained by the **CSST Simulation Team (National Astronomical Observatories, Chinese Academy of Sciences / CSST Science Data System)**.

## Upstream Source

- **Repository**: `https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim`
- **Reference / Release**: `release_v3.0`
- **Commit**: `e1da914c38585589d57f3e21aa7a9517b8cebb6a` (2026-07-10)
- **Machine-Readable Inventory**: [`PROVENANCE.json`](PROVENANCE.json)

## Included Files

| Path | Count | Description |
| --- | ---: | --- |
| `sls_conf/CSST_{GU,GV,GI}{1..8}.conf` | 24 | aXe-format grating trace and dispersion polynomial configs across all 12 spectroscopic CCDs (2 gratings per chip) |
| `sls_conf/{GU,GV,GI}{1..8}.Throughput.{-2,-1,0,1,2}st.fits` | 120 | Per-grating multi-order (`-2, -1, 0, +1, +2`) spectral throughput tables |
| `ccd/chip_definition.json` | 1 | 12-chip spectroscopic focal-plane layout and coordinate definitions |
| `field_distortion/FieldDistModel_v2.0.pickle` | 1 | High-order optical field distortion model (v2.0) |
| `field_distortion/FieldDistModelGlobal_mainFP_v1.0.pickle` | 1 | Global main focal-plane optical distortion model (v1.0) |
| `sky_emiss_hubble_50_50_A.dat` | 1 | Sky background emission spectrum template |

## Citation & Acknowledgments

We gratefully acknowledge the **CSST Simulation Team** for developing `csst_msc_sim` and making these CSST slitless instrument models available to the community. These files retain their original upstream rights and conditions. If you use CESS 2D slitless simulations in academic publications, please also cite the CSST slitless simulation reference paper:

- Zhang et al., *Mock Observations for the CSST Mission: Main Surveys – the Slitless Spectroscopy Simulation*, [arXiv:2511.06917](https://arxiv.org/abs/2511.06917).
