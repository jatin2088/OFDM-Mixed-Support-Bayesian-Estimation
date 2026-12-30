# Evidence-Guided Mixed-Support Bayesian Channel Estimation for OFDM under Unknown Narrowband Interference

This repository accompanies *Evidence-Guided Mixed-Support Bayesian Channel Estimation for OFDM under Unknown Narrowband Interference*. It includes the original simulations, fixed trial-level records, model-selection histories, locally trained checkpoints, benchmark timings, and provenance. The repository root contains the simulation scripts and result folders. All observations are synthetic simulations, including the matched 3GPP TDL profile experiments; no private or measured user data are included. The manuscript itself is not included.

## Start with the stored records

From the repository root, verify the archive contents with Python 3.11 or later.

```sh
python verify_checksums.py
```

`CONTENTS_SHA256.txt` covers all other archive files. `SOURCE_ARCHIVES_SHA256.txt` records the hashes of the input archives. The original manifests are retained at their archived paths; the repository checksum manifest covers the files published here. `benchmark2026/torch_install.log` remains in the original input archive and is unnecessary for reproduction.

Install NumPy, SciPy, pandas, and Matplotlib to recompute the paper statistics and figures directly from the archived paired records.

```sh
python -m pip install numpy scipy pandas matplotlib
python manuscript_checks/recompute_evidence.py . --figures rebuild/figures --metrics rebuild/metrics
python manuscript_checks/method_figure.py rebuild/figures/support_schematic.pdf
```

The confirmation metrics are ratios of sums within each (arm, SNR) cell. The main contrast is the unweighted mean of the dB differences in the 21 non-clean cells. The paired bootstrap resamples the trial indices jointly across methods within each cell, using 2,000 draws with analysis seed `907199` for the expanded comparator table. The earlier analysis used seed `881019`. SNR or channel profile reweighting would change the contrast. The scripts under `manuscript_checks/` are supplementary verification and figure tools. They preserve the original recorded inputs.

To check neural and classical comparator errors against the stored trial-level values without fitting new weights, install CPU PyTorch and run the read-only replay. The original training log records Python 3.12 and PyTorch 2.8.0+cpu in a Linux environment. Floating-point differences may occur across CPU libraries. `weights_only=True` loads the included model states on the CPU.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python manuscript_checks/replay_comparators.py .
```

## Trial sets and archived files

| Stage | Generator seed | Count | Source and outputs |
| --- | ---: | ---: | --- |
| Interval-only feasibility | 4032 | 6,750 | `run.py`, `development/` |
| Restricted hybrid feasibility | 824810 | 10,800 | `hybrid.py`, `hybrid_evaluation/` |
| Adaptive development and final refinement | 710109 | 4,320 distinct | `adaptive.py`, `adaptive_v2.py`, `adaptive_development/`, `adaptive_v2_development/` |
| Locked confirmation | 95528471 | 9,600 | `adaptive_v2_confirmation/` |
| Model training and validation | 2026123001, 2026123002 | 19,200, 3,840 | `benchmark2026/`, optimization seeds 901 and 907 |
| Exact posterior audit | confirmation subset | 144 | `adaptive_v2_confirmation/exact_reference.csv` |
| Bounded cache comparison | 385280 | 240 | `lazy_cache_benchmark.csv` |
| Matched-profile TDL-A/B/C | 2659011 | 2,880 | `external_profile/`, `tdl_evaluation/` |
| Fractional-frequency leakage | 3928701 | 1,440 | `fractional_audit/` |

The two adaptive development directories describe different estimators evaluated on the same simulated draws. The comparators in `benchmark2026/` use the same 9,600 locked draws as the primary confirmation. Every error row can be matched by arm, SNR, trial and energy. The separate waveform experiment and the matched-profile experiment have their own trial sets.

## Full replay using the original simulation scripts

Run the following in a working copy. These programs write to the matching result directories. The saved input data and timings in the archived copy can then serve as immutable comparison records. Set `OPENBLAS_NUM_THREADS=2` before starting NumPy if your build links OpenBLAS.

```sh
python run.py
python hybrid.py
python adaptive.py
python adaptive_v2.py
python adaptive_v2.py confirm
python profile_eval.py
python lazy_cache.py
python adaptive_analysis.py
python plot_tdl.py
python fractional_audit/run_audit.py
```

The early alternatives were retained after their development gates failed. The final development stage passed and was followed once by the reserved confirmation. The exact bank allocates about 606 MB for persistent arrays at each active SNR, and the process requires additional memory. The cache runtime results are observations from the original software run and depend on the local CPU, library and system conditions.

The commands below reproduce the original comparator training and analysis. The fitting scripts are optional for verification from the stored model states and write replacement copies of model states and result files to the working directory.

```sh
python benchmark2026/harmonized.py
python benchmark2026/physics_residual.py
cd benchmark2026
python analyze.py
```

## Provenance and rights

The TDL files are byte-identical to the NVIDIA Sionna V16.1 profile tables at commit `6498239a72267ee25edb600e5b826b0531971d7f`. The profiles are used as data tables. The simulation builds its own delay steering and channel draws. The corporate copyright and Apache 2.0 text are in `external_profile/`. [Pinned Sionna profile files](https://github.com/NVlabs/sionna/tree/6498239a72267ee25edb600e5b826b0531971d7f/src/sionna/phy/channel/tr38901/models/v16_1) · [ETSI TR 138 901 V16.1.0](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf)

The Catak-family CNN adaptation uses widths and kernels established from the published implementation. Its repository and MIT notice are recorded in `benchmark2026/source_audit.md` and `benchmark2026/qkd_license.txt`. The state files in this archive were fitted on the common synthetic training set for this study. The training protocol and model class implementations define each adaptation. [Pinned upstream notebook](https://github.com/ocatak/qkd-fl-wireless-security/blob/6581aace27b5f30f25a99290ab2396fb4610facd/QKD_FL_ChannelEstimation_Pairwise.ipynb)

The original code, synthetic trial records and locally trained checkpoints are provided for verification of the study. Third-party files retain their original license notices. No additional license grant is made here for original materials.
