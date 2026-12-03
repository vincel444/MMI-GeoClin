# MMI-GeoClin

Experiment code for *Geometry–Clinical Evidence Fusion on Diagnosis-Preserving Contrastive Embeddings for Open-World ECG Classification*.

MMI-GeoClin builds on the open-world ECG framework of Zhou et al. (Neural Networks 179, 2024, 106551) and changes two things:

- **Stage 1** adds a symmetric two-view InfoNCE term (λ = 0.3, τ = 0.2) on diagnosis-preserving views. The two views differ only by additive noise (σ = 0.01 × per-lead s.d.) and a circular time shift (δ = 0.02 s). Amplitude scaling and baseline wander are excluded because they change lead voltages and ST displacement.
- **Stage 2** rejects a record when the fused score 17·e_loc + 5·e_geo + 15·e_clin exceeds a validation-quantile threshold (α = 0.09):
  - e_loc is the nearest-prototype deviation.
  - e_geo is the inter-prototype position, from d₁/d₂ and the mean prototype distance.
  - e_clin is a kNN distance (k = 2) in a 27-dimensional voltage-feature space.

## Setup

The scripts in `mmi_geoclin/` run on top of the original repository and use its `dataset.py`, `resnet.py`, `utils.py` and `loss_func.py`. We do not redistribute those files.

```bash
git clone https://github.com/betterzhou/Open_World_ECG_Classification.git  Open_World_ECG_Classification-main
cp mmi_geoclin/* Open_World_ECG_Classification-main/
cd Open_World_ECG_Classification-main
pip install -r ../requirements.txt
```

The data are the preprocessed CPSC2018, PTB-XL and Georgia folders released with the original framework (`CPSC18_szhou_all`, `PTB_szhou_all`, `Georgia_szhou_all` and the `*_label_all.csv` files). PTB-XL is used at 500 Hz exactly as preprocessed there. Set `DATA=/path/to/that/folder`.

The scripts use the original setting names: CPSC18 = CPSC18-L, CPSC18-STE = CPSC18-S, PTB = PTB-XL, Georgia = Georgia.

## Running the experiments

All commands run from the root of the original repository, with `export PY=python DATA=/path/to/data`.

**1. Train, build the voltage features and evaluate, one seed at a time** (GPU):

```bash
for s in 2 3; do STEPS="E" SEED4=$s bash run_remaining.sh; done
```

For each seed this does the following:

- It trains two configurations on all four settings:
  - `nommi` is the original framework re-run on our splits. It gives rows B, L, G, C and S of the paper.
  - `weak` is MMI-GeoClin Stage 1. It gives rows M and F.
- Each run saves the encoder, the frozen split (`*_label_stage1.csv`) and the train/valid/test embeddings (`*_emb.npz`).
- It builds the voltage features from the known training records (`make_roles.py`, then `add_voltage.py`).
- It runs Stage 2 with the ablation rows and the Georgia duplicate-aware check (`run_3_geo_clinical.py`), noise robustness and timing (`run_4_noise.py`), and the prototype geometry (`run_5_geometry.py`).

Training uses the batch sizes of the original framework: 100 for CPSC18 and CPSC18-STE, 300 for PTB and Georgia.

**2. Training times, Stage 2 sensitivity and the OpenMax baseline** (CPU):

```bash
STEPS="D" bash run_remaining.sh     # train_time.csv from the training logs
SEEDS="2 3" bash run_table3.sh      # *_sensitivity.csv and *_openmax.csv
```

Once the voltage features of a seed exist, two shortcuts are available:

- `STEPS="A B C" SEEDS="2 3" bash run_remaining.sh` re-runs only the evaluations from the saved embeddings.
- `CONFIGS="nommi weak" SEEDS="2 3" bash run_seeds23.sh` retrains without rebuilding the features.

**3. Stage 1 screening on the development seed 1** (GPU). Run step 1 with `SEED4=1` first. This builds the seed-1 voltage features and gives the λ = 0 reference rows of Table S1. Then:

```bash
EXTRA="--data_path $DATA/" DATASETS="PTB CPSC18-STE" bash run_mmi_sweep.sh     # writes mmi_sweep_summary.csv
```

Each seed draws its own stratified record-level split with the ratios of the original code. Seed 1 was used to choose parameters and is not part of the reported results.

**Defaults differ from the paper.** The defaults inside `run_1_train_mmi.py` belong to an earlier exploratory version, in which amplitude scaling, baseline wander and an energy margin are switched on. The paper configurations are the `nommi` and `weak` entries in `run_remaining.sh` and `run_seeds23.sh`, which switch those off. Always train through these scripts, or pass the same flags.

## Where each result comes from

| Paper item | Script | Result files |
|---|---|---|
| Table 1: split sizes | `run_1_train_mmi.py` (frozen split per seed) | `OpenMax_*/*_label_stage1.csv` |
| Table 2: B, F | `run_3_geo_clinical.py` (`paper_rule`, `final` rows) | `*_geo_clinical.csv` |
| Table 2: Energy, MLS | `run_2_energy_mls.py` | `*_energy_mls.csv` |
| Table 2: OpenMax | `run_6_sensitivity_openmax.py --only openmax` (`run_table3.sh`) | `*_openmax.csv` |
| Table 3(a), Table S1 | `run_mmi_sweep.sh` (seed 1) | `mmi_sweep_summary.csv` |
| Table 3(b), Fig. 5 | `run_6_sensitivity_openmax.py --only sens` (`run_table3.sh`) | `*_sensitivity.csv` |
| Table 4, Fig. 8 | `run_4_noise.py` (σ = 0 rows; also the `abl_*` rows of `run_3`) | `*_noise.csv` |
| Table S2 | as Table 2 | as Table 2 |
| Figs. 3 and 4 | `perturb()` in `run_1_train_mmi.py`, `voltage_features.py` | – |
| Fig. 6 (RQ3) | `run_4_noise.py` (timing rows), `run_remaining.sh` `STEPS="D"` | `*_noise.csv`, `train_time.csv` |
| Fig. 7 (RQ4) | `run_4_noise.py` | `*_noise.csv` |
| RQ6: Georgia, duplicate-aware | `run_3_geo_clinical.py --dedup 1` | `*_geo_clinical_dedup.csv` |
| Fig. 9 and the AUROCs in Sections 1 and 5.9 (RQ7) | `run_5_geometry.py` | `*_geometry.csv.gz`, `*_geometry_auroc.csv` |

The baselines of Table 2 marked † are quoted from Table 3 of Zhou et al. (2024) and were not re-run.

## Notes

- `run_2_energy_mls.py` also contains an energy/MLS fusion search from an earlier version. In the paper it is used only for the post-hoc Energy and MLS baselines and for the shared `Scorer` class.
- The OpenMax baseline is an adaptation to the prototype space:
  - The class prototype plays the role of the mean activation vector.
  - A Weibull model is fitted to the 20 largest training distances per class.
  - The unknown probability is the Weibull CDF of the distance to the nearest prototype.
- `voltage_features.py` can also be run on raw PTB-XL records (`wfdb` mode, needs `pip install wfdb`). This was a consistency check and is not part of the method.
- Comments in the scripts are partly in Chinese. Command-line help (`-h`) lists every option.

## Citation

The citation for this paper will be added here once available.

If you use this code, please also cite Zhou et al. (2024), on whose framework and preprocessing this work depends:

```bib
@article{zhou2024openecg,
  title={Open-world electrocardiogram classification via domain knowledge-driven contrastive learning},
  author={Zhou, Shuang and Huang, Xiao and Liu, Ninghao and Zhang, Wen and Zhang, Yuan-Ting and Chung, Fu-Lai},
  journal={Neural Networks},
  volume={179},
  pages={106551},
  year={2024},
  publisher={Elsevier}
}
```

## License

MIT. See [LICENSE](LICENSE). This code is a derivative of the MIT-licensed framework of Zhou et al. (2024); the original copyright notice is retained in the LICENSE file. The ECG datasets are not redistributed here and are subject to their own licenses.
