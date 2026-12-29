# CondSiteProto: Condition-Aware Site Prototypes for Multi-Condition Prediction of Protein Variant Effects

**Authors** — Zongrui Cheng, Haoxin Wu, and Dengming Ming

Reproduction code, fixed splits, and experiment configurations for the CondSiteProto benchmarks. The processed datasets are included in `data/`.

## Setup

Create the environment with `conda env create -f environment.yml` and activate it with `conda activate condsiteproto`. CPU training is supported. For GPU training, use a PyTorch 2.8.0 build compatible with your CUDA driver.

The data preparation script caches frozen wild-type residue embeddings for subsequent runs. Download the weights used by `esm==3.2.3` from the [ESM-C 600M v0 checkpoint page](https://huggingface.co/biohub/esmc-600m-2024-12/blob/main/data/weights/esmc_600m_2024_12_v0.pth).

## Run

From the repository root, run the following for the 30% KRAS configuration in Table 2. Select another configuration under `configs/` for the corresponding experiment.

```sh
python scripts/prepare_data.py --dataset kras --weights esmc_600m_2024_12_v0.pth --cache-dir cache
python scripts/train.py --config configs/table2_main/kras_id_d128_proto.yaml --cache-dir cache --device cpu
python scripts/evaluate.py --runs-dir runs
```

Training runs the configured seeds and five folds by default. Use `--seed` and `--fold` for one job and `--allow-partial` to evaluate incomplete runs. For a one-epoch check with an existing cache, add `--smoke` to the training command and evaluate with `--runs-dir smoke-runs --allow-smoke`.

Use `configs/table2_main/` for the main benchmarks and the regular-split results in Table 3. The RamR unseen-pair configurations for Table 3 are in `configs/table3_unseen_pairs/`. The KRAS encoding and width comparisons and the RamR MMoE models from Sections S4 and S6 are in `configs/si_controls/`.

The main RamR and KRAS configurations select weights separately on the single- and double-mutant validation sets. The KRAS 1% configurations are under `configs/kras_1pct/`. To use one of the additional matched draws, set `draw_seed` to 81013, 83047, or 87071 and give the configuration a distinct `experiment` name.

## Licensing and Data Sources

- **Code** is licensed under MIT. Parts of the training and evaluation pipeline build on Cheng, Wu, and Ming (2026). [License](LICENSE), [paper](https://doi.org/10.34133/csbj.0144).

- **Datasets** retain their upstream licenses. RamR and DAOx use CC BY 4.0, KRAS uses CC0 1.0, NorA uses MIT (Copyright © 2025 Raman lab), and APH(3′)-II uses CC BY-NC 3.0. See [data sources](data/sources.csv) and [file checksums](data/processed/SHA256SUMS.txt).
