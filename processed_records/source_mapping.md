# Source mapping for SFD revision processed tables

## Original main-result files
- `old_main_results/table2_imagenet_c_full.csv`: ImageNet-100-C per-corruption and mean accuracy for Baseline, VPT, LoRA, DoRA, and HiLo/SFD.
- `old_main_results/table3_efficiency.csv`: total params, trainable params, GFLOPs, throughput for Baseline, VPT, LoRA, DoRA, and HiLo/SFD.
- `old_main_results/table4_ood_generalization.csv`: ImageNet-R and ImageNet-Sketch for Baseline, VPT, LoRA, DoRA, and HiLo/SFD.
- `old_main_results/*_unified_log.csv`: epoch-wise noisy validation accuracy, LFER, SpecDist, and FeatureSim for VPT, LoRA, DoRA, and HiLo/SFD.

## Supplementary aligned files
- `tables/MAIN_TABLE_AdaptFormer_SSF_aligned.csv`: clean/noisy ImageNet-100 accuracy, ImageNet-100-C mean, diagnostics, throughput, GFLOPs, params for AdaptFormer and SSF.
- `tables/imagenet100c_s3_aligned.csv`: ImageNet-100-C severity-3 per-corruption accuracy for AdaptFormer and SSF.
- `tables/efficiency_aligned.csv`: efficiency for AdaptFormer and SSF; records `batch_size=128` and `device=cuda`.
- `tables/summary_sensitivity_alpha_aligned.csv`: SFD alpha sensitivity, alpha in {0.125,0.25,0.375,0.5,0.625,0.75,0.875} with lambda=0.5.
- `tables/summary_sensitivity_lambda_aligned.csv`: SFD lambda sensitivity, lambda in {0,0.1,0.5,1,2} with alpha=0.5.

## Code consistency files
- `code/run_aligned_imagenet100_experiments.py`: defines `FrequencyProbe` and `FullSpectrumFrequencyConsistencyLoss`.
- `code/losses.py`: frequency consistency loss uses rFFT2, orthogonal normalization, clamped amplitudes, log scaling, and full-spectrum MSE/L1 depending on config.
