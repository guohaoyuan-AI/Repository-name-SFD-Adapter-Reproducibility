
# SFD-Adapter Reproducibility Repository

This repository provides the source code, processed evaluation records, experiment configurations, statistical summaries, and supporting materials for the following research paper:

**Frequency-Stability-Oriented Adapter Tuning for Efficient Vision Transformer Adaptation under Image Corruptions**

**Authors:**
- Baofeng Hui
- Haoyuan Guo
- Haohan Ma

## 1. Repository Overview

This repository supports the reproducibility of the SFD-Adapter method and the experimental analyses reported in the manuscript.

The repository contains the original experimental materials as well as the additional experiments and statistical analyses conducted during the 2026 manuscript revision.

For the revised experiments, please refer to the `revision_2026/` directory.

The revision release includes processed results, paired evaluation records, training logs, experiment configurations, statistical reports, source-code snapshots, and supporting scripts.

## 2. Repository Structure

```text
SFD-Adapter-Reproducibility/
├── code/
├── configs/
├── docs/
├── figures/
├── processed_records/
├── raw_records/
├── scripts/
├── revision_2026/
│   ├── README.md
│   └── SFD_Adapter_Revision_Public_Release_20261129.zip
├── CITATION.cff
├── LICENSE
├── MANIFEST.txt
├── README.md
└── requirements.txt
```

### Main directories

- `code/`: SFD-Adapter implementation and supporting experimental code.
- `configs/`: Default configuration and sensitivity-analysis settings.
- `processed_records/`: Processed evaluation records, sensitivity results, efficiency measurements, and diagnostic summaries.
- `raw_records/`: Supporting experimental logs and historical comparison records.
- `scripts/`: Table and figure generation scripts.
- `figures/`: Supporting figures.
- `docs/`: Data availability, code availability, and reproducibility notes.
- `revision_2026/`: Public release of the additional experiments and analyses conducted during manuscript revision.

Please consult `revision_2026/README.md` for the scope and interpretation of the revision release.

## 3. Revision Experimental Scope

The 2026 revision release documents the following experiments:

- Matched ImageNet-100 G1/G2/G3 experiments and paired evaluation.
- ImageNet-1K G1/G2/G3 experiments using 100 training images per class.
- K0 StandardAdapter versus G2 SFD-Adapter method-level comparison.
- Alpha and frequency-loss-weight sensitivity analyses.
- Paired statistical analyses, including bootstrap confidence intervals and McNemar tests.
- Parameter, MAC, and efficiency analyses.
- Supporting frequency-stability diagnostic records.

### Important experimental qualifications

1. ImageNet-1K experiments use 100 training images per class and all 50,000 official validation images for evaluation. They do not represent full-data ImageNet-1K training.
2. The official validation set was used for best-checkpoint selection. Paired statistical analyses are therefore conditional on the selected checkpoints and validation set.
3. The revision experiments use one training seed. Per-image paired evaluation does not establish cross-seed reproducibility.
4. K0 StandardAdapter versus G2 is a method-level comparison, not a single-factor architectural ablation.
5. Alpha sensitivity uses eight attention heads, whereas the main revision setting uses four attention heads.
6. Historical comparisons retain their original experimental protocol limitations.
7. LFER, SpecDist, and FeatureSim are empirical diagnostic measures, not theoretical guarantees of corruption robustness.

## 4. Data Availability

The repository provides processed evaluation records, statistical summaries, configuration files, and supporting materials used in the reported analyses.

The original ImageNet-derived datasets are not redistributed because of dataset licensing restrictions. Users should obtain the datasets from their official sources under the applicable licensing terms.

The revision release also provides per-sample evaluation records with original source-image paths removed.

## 5. Code and Checkpoint Availability

The repository provides SFD-Adapter-related source code, experimental implementation snapshots, evaluation scripts, and table/figure generation scripts.

Some scripts may require adjustment of local dataset, checkpoint, and input/output paths before execution.

Trained model checkpoints and pretrained backbone weights are not included in the public release. They must be obtained or regenerated under the relevant licensing conditions.

The revision package README provides additional information about the included materials and experimental configurations.

## 6. Default Configuration

The main frequency-stability-oriented setting uses:

- Alpha: 0.5
- Frequency-loss weight: 0.5
- Full-spectrum log-amplitude frequency consistency loss
- No hand-designed spectral mask
- No FFT operation during classification inference

The default configuration is provided in:

`configs/sfd_adapter_default.yaml`

## 7. Reproducibility

Processed records are provided to support inspection and reproduction of the reported tables and figures.

The scripts and configuration files serve as supporting reproducibility materials. Users should consult the corresponding documentation and configure local paths, datasets, and pretrained weights before running the experiments.

For the additional revision experiments, start with:

`revision_2026/README.md`

## 8. Citation

If you use this repository or its processed experimental records, please cite the associated manuscript:

Baofeng Hui, Haoyuan Guo, and Haohan Ma.

"Frequency-Stability-Oriented Adapter Tuning for Efficient Vision Transformer Adaptation under Image Corruptions."

Please refer to `CITATION.cff` for the repository citation metadata. Bibliographic information can be updated when the manuscript is formally published.

## 9. License

The repository code is distributed under the MIT License. This license does not grant redistribution rights for the original ImageNet-derived datasets or third-party pretrained model weights.
