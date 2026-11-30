SFD-Adapter Revision Results and Reproducibility Package
Release date: 2026-11-29

This package supplements the existing SFD-Adapter reproducibility repository with the completed revision experiments and their supporting records. It contains processed results, per-sample paired evaluation outputs (with source image paths removed), training logs, experiment configurations, reports, and the scripts/source snapshots used for the revision experiments.
Scope
- Original HiLoAdapter architecture only. CLS-Patch Fusion/R1 results are excluded.
- ImageNet-100 G1/G2/G3 matched experiments and paired evaluation.
- ImageNet-1K 100-shot-per-class G1/G2/G3 experiments (100,000 training images total), not full-data ImageNet-1K training.
- K0 StandardAdapter versus G2 method-level comparison.
- Alpha/Lambda sensitivity records and historical PEFT comparison records.
- E4 operator-level MAC/parameter complexity estimate.
Main contents
- tables/: final manuscript-oriented result tables and statistical summaries.
- experiments/imagenet100/: G1/G2/G3 epoch logs, configuration, paired predictions/diagnostics, and report.
- experiments/imagenet1k_100shot/: G1/G2/G3 epoch logs, configuration, paired predictions/diagnostics, statistics, and report.
- experiments/k0_standardadapter/: K0 training log, configuration, paired K0-vs-G2 outputs, and report.
- experiments/sensitivity/: alpha/lambda epoch logs and selected-epoch summaries.
- experiments/efficiency/: E4 complexity outputs and script.
- source/ and scripts/: implementation snapshot and experiment runners.
- SHA256SUMS.txt: SHA-256 checksums for all files in this release, excluding the checksum file itself.
Data and checkpoint restrictions
Original ImageNet-derived images are not redistributed. The per-sample files retain sample order/index and labels/predictions/diagnostics but omit source image paths. Trained checkpoints and pretrained backbone weights are not included; they must be obtained or regenerated under the relevant dataset/model licensing terms.
Interpretation notes
1. ImageNet-1K experiments use 100 images per class for training and all 50,000 official validation images for evaluation. This is not full ImageNet-1K training.
2. The official validation set was used for best-checkpoint selection. Paired tests and bootstrap intervals are therefore conditional/exploratory on the selected checkpoints and this validation set, not independent test-set confirmation.
3. Experiments use one training seed; per-image paired inference does not quantify training-seed variability.
4. K0 StandardAdapter versus G2 SFD is a method-level comparison that changes both adapter design and training objective; it is not a single-factor architecture ablation.
5. Alpha sensitivity uses 8 attention heads, while the main revision setting uses 4 heads.
6. Historical ImageNet-100-C/PEFT and efficiency records retain their original protocol limitations; do not interpret them as fully protocol-matched with every new experiment.
7. Throughput is hardware/implementation dependent. E4 reports operator-level MAC estimates and uses 2 FLOPs per MAC for the displayed estimate.
8. LFER, SpecDist, and FeatureSim are empirical diagnostic measures, not theoretical robustness guarantees. Training-log aggregation and per-sample evaluation aggregation are kept distinct.
9. Checkpoint-selection metrics and final paired re-evaluation records are both retained where applicable; use the field definitions in the reports and JSON summaries.
Reproducing the analyses
The result tables can be inspected directly. Scripts are provided as reproducibility references and accept configurable local paths (see scripts/README.md). Users must obtain the required datasets and pretrained weights independently.
