# Reproducibility notes

## Experimental settings

The paper combines an original main comparison setting and an aligned supplementary setting.

- Baseline, VPT, LoRA, DoRA, and SFD-Adapter follow the original main comparison setting.
- AdaptFormer and SSF are reported from aligned supplementary experiments using the same ViT-Base backbone and ImageNet-100/ImageNet-100-C evaluation protocol whenever supported by available records.
- Throughput values should be interpreted as implementation-dependent efficiency measurements.

## Frequency consistency

The final SFD-Adapter objective uses a full-spectrum log-amplitude frequency consistency loss. It does not use a hand-designed high-frequency spectral mask. FFT operations are used only for training-time diagnostics/loss computation and are not introduced at inference time.

## Sensitivity settings

- Alpha sweep: [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
- Lambda sweep: [0, 0.1, 0.5, 1, 2]

The default alpha=0.5 is a balanced default rather than a strict optimum. The default lambda_freq=0.5 is a stability-oriented setting based on SpecDist and FeatureSim trade-offs.
