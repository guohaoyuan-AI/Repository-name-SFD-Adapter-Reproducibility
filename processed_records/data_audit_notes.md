# Data audit notes for SFD-Adapter revision

Generated: 2026-06-07 11:56:39

## 1. Files generated in `01_data/processed`

- `main_comparison_extended.csv`
- `alpha_sensitivity_final.csv`
- `lambda_sensitivity_final.csv`
- `efficiency_final.csv`
- `diagnostic_dynamics_final.csv`
- `source_mapping.md`
- `data_audit_notes.md`

## 2. Main audit conclusions

1. The uploaded files are sufficient to generate the processed tables above. No model weights or datasets are needed for this processing step.
2. The expanded main comparison must include AdaptFormer and SSF. In the uploaded supplementary results, SSF has the highest ImageNet-100-C mean accuracy, so the revised paper must not claim SFD-Adapter is the highest-accuracy or dominant robustness method.
3. SFD-Adapter can still be positioned as a frequency-stability-oriented PEFT design because its diagnostic indicators are stronger than AdaptFormer/SSF in the processed main table.
4. `FeatureSim` in the uploaded code is clean-noisy flattened cosine similarity, not CKA. The manuscript formula should be changed accordingly.
5. The uploaded code implements full-spectrum frequency consistency: rFFT2 + orthogonal normalization + clamping + log amplitude + MSE. There is no high-pass mask in the aligned implementation. The paper should not use `M_high` unless an explicit mask-design experiment is later added.
6. Alpha sensitivity does not prove alpha=0.5 is optimal. It supports alpha=0.5 as a balanced default.
7. Lambda sensitivity supports lambda=0.5 as a stability-oriented default: it gives the lowest SpecDist and highest FeatureSim among the uploaded lambda sweep rows. Lambda=2.0 gives the highest clean/noisy accuracy and LFER, but not the best SpecDist/FeatureSim.

## 3. Strict comparability notes

- Original main results and aligned supplementary results are merged for the purpose of manuscript-level comparison, but the paper should explicitly report their sources.
- AdaptFormer/SSF do not have uploaded ImageNet-Sketch or ImageNet-R results; those cells are left blank in `main_comparison_extended.csv`.
- Original efficiency rows do not report batch size/device in the CSV, whereas AdaptFormer/SSF rows report batch_size=128 and device=cuda. Throughput should be interpreted cautiously.
- The main SFD row uses the original main experiment's efficiency and parameter count: 0.115776M trainable params. The alpha/lambda sensitivity rows use an aligned SFD implementation with 0.192676M trainable params. Do not mix these as if they were the same implementation configuration.
- Baseline SpecDist and FeatureSim are unavailable in the uploaded CSV files. Baseline LFER is taken from the uploaded manuscript table, not from a CSV.

## 4. Recommended manuscript narrative

Use this framing:

> SFD-Adapter is not necessarily the highest ImageNet-100-C mean accuracy method, but provides a frequency-stability-oriented PEFT design that maintains competitive robustness and efficiency while substantially improving low-frequency energy retention and clean-noisy feature consistency diagnostics.

Avoid these claims:

- SOTA robustness
- Pareto optimality
- dominance
- proof or strict proof
- mathematical or white-box guarantee
- physical mechanism/physical defense as if theoretically established
- high-pass mask loss / `M_high`

## 5. Recommended defaults based on processed tables

- `alpha = 0.5`: balanced default, not strict optimum.
- `lambda = 0.5`: stability-oriented default due to lowest SpecDist and highest FeatureSim.

## 6. Minimum local folder contents needed to regenerate

Place these under your local `01_data/raw/paper_revision_pack/`:

- `tables/MAIN_TABLE_AdaptFormer_SSF_aligned.csv`
- `tables/imagenet100c_s3_aligned.csv`
- `tables/efficiency_aligned.csv`
- `tables/summary_sensitivity_alpha_aligned.csv`
- `tables/summary_sensitivity_lambda_aligned.csv`
- `logs/AdaptFormer_best_log.csv`
- `logs/SSF_best_log.csv`
- `logs/SFD_alpha_0.5_log.csv`
- `logs/SFD_lambda_0.5_log.csv`
- `old_main_results/table2_imagenet_c_full.csv`
- `old_main_results/table3_efficiency.csv`
- `old_main_results/table4_ood_generalization.csv`
- `old_main_results/VPT_unified_log.csv`
- `old_main_results/LoRA_Rank8_unified_log.csv`
- `old_main_results/DoRA_Aligned_unified_log.csv`
- `old_main_results/HiLo_Ours_log.csv`
- `code/run_aligned_imagenet100_experiments.py`
- `code/losses.py`

For table generation only, the code files are used for audit consistency rather than numeric aggregation.
