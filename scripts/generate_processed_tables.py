from pathlib import Path
import csv, re, zipfile, shutil, math
from datetime import datetime

ROOT = Path('01_data/raw/paper_revision_pack')
OUT = Path('01_data/processed')
OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(path, fieldnames, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

def fnum(x):
    if x is None or x == '':
        return ''
    try:
        return f"{float(x):.12g}"
    except Exception:
        return str(x)

def get(row, *names):
    for n in names:
        if n in row:
            return row[n]
    return ''

def best_by(rows, key):
    return max(rows, key=lambda r: float(r.get(key, '-inf') or '-inf'))

old = ROOT/'old_main_results'
tables = ROOT/'tables'
logs = ROOT/'logs'

old_c = {r['Method']: r for r in read_csv(old/'table2_imagenet_c_full.csv')}
old_eff = {r['Method']: r for r in read_csv(old/'table3_efficiency.csv')}
old_ood = {r['Method']: r for r in read_csv(old/'table4_ood_generalization.csv')}
new_main = {r['method']: r for r in read_csv(tables/'MAIN_TABLE_AdaptFormer_SSF_aligned.csv')}
new_eff = {r['method']: r for r in read_csv(tables/'efficiency_aligned.csv')}

# Diagnostic values for original methods: select the epoch with highest noisy validation accuracy, matching the paper's chosen diagnostic snapshots.
log_map = {
    'VPT': old/'VPT_unified_log.csv',
    'LoRA': old/'LoRA_Rank8_unified_log.csv',
    'DoRA': old/'DoRA_Aligned_unified_log.csv',
    'SFD-Adapter': old/'HiLo_Ours_log.csv',
}
old_key = {'VPT': 'VPT', 'LoRA': 'LoRA', 'DoRA': 'DoRA', 'SFD-Adapter': 'HiLo (Ours)'}
old_diag = {}
for method, path in log_map.items():
    rows = read_csv(path)
    b = best_by(rows, 'val_acc_noisy')
    old_diag[method] = b

# LFER for baseline only appears in manuscript table; no SpecDist/FeatureSim baseline file was uploaded.
baseline_lfer_from_tex = '0.891'

main_rows = []
# Baseline
r_c = old_c['Baseline']; r_eff = old_eff['Baseline']; r_ood = old_ood['Baseline']
main_rows.append({
    'method': 'Baseline',
    'method_group': 'Frozen ViT + trainable head',
    'imagenet100c_mean_acc': fnum(r_c['Mean_Acc']),
    'imagenet_sketch_acc': fnum(r_ood['ImageNet-Sketch']),
    'imagenet_r_acc': fnum(r_ood['ImageNet-R']),
    'lfer': baseline_lfer_from_tex,
    'spec_dist': '',
    'feature_sim': '',
    'throughput_images_s': fnum(r_eff['Throughput (imgs/sec)']),
    'gflops': fnum(r_eff['GFLOPs']),
    'total_params_m': fnum(r_eff['Total Params (M)']),
    'trainable_params_m': fnum(r_eff['Trainable Params (M)']),
    'diagnostic_selector': 'reported LFER in uploaded manuscript Table main_results; no uploaded baseline SpecDist/FeatureSim CSV',
    'robustness_source': 'old_main_results/table2_imagenet_c_full.csv',
    'diagnostic_source': 'SFD_Adapter_de_strong_narrative(1).tex table main_results',
    'efficiency_source': 'old_main_results/table3_efficiency.csv',
    'comparability_note': 'Old main-result baseline; SpecDist and FeatureSim are unavailable in current uploaded CSV files.'
})

for method in ['VPT','LoRA','DoRA','SFD-Adapter']:
    key = old_key[method]
    r_c = old_c[key]; r_eff = old_eff[key]; r_ood = old_ood[key]; rd = old_diag[method]
    main_rows.append({
        'method': method,
        'method_group': 'Original main experiment PEFT baseline' if method != 'SFD-Adapter' else 'Original main experiment proposed method',
        'imagenet100c_mean_acc': fnum(r_c['Mean_Acc']),
        'imagenet_sketch_acc': fnum(r_ood['ImageNet-Sketch']),
        'imagenet_r_acc': fnum(r_ood['ImageNet-R']),
        'lfer': fnum(rd['lfer']),
        'spec_dist': fnum(rd['spec_dist']),
        'feature_sim': fnum(rd['feat_sim']),
        'throughput_images_s': fnum(r_eff['Throughput (imgs/sec)']),
        'gflops': fnum(r_eff['GFLOPs']),
        'total_params_m': fnum(r_eff['Total Params (M)']),
        'trainable_params_m': fnum(r_eff['Trainable Params (M)']),
        'diagnostic_selector': f"epoch {rd['epoch']} selected by maximum val_acc_noisy in {Path(log_map[method]).name}",
        'robustness_source': 'old_main_results/table2_imagenet_c_full.csv',
        'diagnostic_source': f"old_main_results/{Path(log_map[method]).name}",
        'efficiency_source': 'old_main_results/table3_efficiency.csv',
        'comparability_note': 'Original main experiment. Diagnostic values are selected from the best noisy-validation epoch in the uploaded unified log.' + (' Main SFD row uses 0.115776M trainable params; sensitivity rows use aligned SFD implementation with 0.192676M trainable params.' if method == 'SFD-Adapter' else '')
    })

for method in ['AdaptFormer','SSF']:
    rm = new_main[method]; reff = new_eff[method]
    main_rows.append({
        'method': method,
        'method_group': 'Aligned supplementary PEFT baseline',
        'imagenet100c_mean_acc': fnum(rm['imagenet_c_mean']),
        'imagenet_sketch_acc': '',
        'imagenet_r_acc': '',
        'lfer': fnum(rm['lfer']),
        'spec_dist': fnum(rm['spec_dist']),
        'feature_sim': fnum(rm['feat_sim']),
        'throughput_images_s': fnum(reff['throughput_images_s']),
        'gflops': fnum(reff['gflops_thop_rough']),
        'total_params_m': fnum(reff['total_params_m']),
        'trainable_params_m': fnum(reff['trainable_params_m']),
        'diagnostic_selector': f"epoch {rm['epoch']} from MAIN_TABLE_AdaptFormer_SSF_aligned.csv",
        'robustness_source': 'tables/imagenet100c_s3_aligned.csv and tables/MAIN_TABLE_AdaptFormer_SSF_aligned.csv',
        'diagnostic_source': 'tables/MAIN_TABLE_AdaptFormer_SSF_aligned.csv',
        'efficiency_source': 'tables/efficiency_aligned.csv',
        'comparability_note': 'Supplementary aligned experiment. ImageNet-Sketch/ImageNet-R are not available in current uploaded files. Throughput has batch_size=128 in efficiency_aligned.csv.'
    })

main_fields = ['method','method_group','imagenet100c_mean_acc','imagenet_sketch_acc','imagenet_r_acc','lfer','spec_dist','feature_sim','throughput_images_s','gflops','total_params_m','trainable_params_m','diagnostic_selector','robustness_source','diagnostic_source','efficiency_source','comparability_note']
write_csv(OUT/'main_comparison_extended.csv', main_fields, main_rows)

# Alpha sensitivity
alpha_raw = read_csv(tables/'summary_sensitivity_alpha_aligned.csv')
# determine best values for notes
best_noisy = max(alpha_raw, key=lambda r: float(r['imagenet100_noisy_acc']))
best_clean = max(alpha_raw, key=lambda r: float(r['imagenet100_clean_acc']))
best_lfer = max(alpha_raw, key=lambda r: float(r['lfer']))
best_spec = min(alpha_raw, key=lambda r: float(r['spec_dist']))
best_feat = max(alpha_raw, key=lambda r: float(r['feat_sim']))
alpha_rows = []
for r in sorted(alpha_raw, key=lambda r: float(r['alpha'])):
    notes = []
    if r['alpha'] == '0.5': notes.append('balanced default candidate; not strict optimum')
    if r is best_noisy: notes.append('highest noisy acc')
    if r is best_clean: notes.append('highest clean acc')
    if r is best_lfer: notes.append('highest LFER')
    if r is best_spec: notes.append('lowest SpecDist')
    if r is best_feat: notes.append('highest FeatureSim')
    alpha_rows.append({
        'method': r['method'], 'alpha': fnum(r['alpha']), 'lambda_freq': fnum(r['lambda_freq']), 'epoch': r['epoch'],
        'clean_acc': fnum(r['imagenet100_clean_acc']), 'noisy_acc': fnum(r['imagenet100_noisy_acc']),
        'lfer': fnum(r['lfer']), 'spec_dist': fnum(r['spec_dist']), 'feature_sim': fnum(r['feat_sim']),
        'total_params_m': fnum(r['total_params_m']), 'trainable_params_m': fnum(r['trainable_params_m']),
        'lfer_low_ratio': fnum(r['lfer_low_ratio']), 'num_heads': r['num_heads'],
        'source_file': 'tables/summary_sensitivity_alpha_aligned.csv',
        'interpretation_note': '; '.join(notes)
    })
alpha_fields = ['method','alpha','lambda_freq','epoch','clean_acc','noisy_acc','lfer','spec_dist','feature_sim','total_params_m','trainable_params_m','lfer_low_ratio','num_heads','source_file','interpretation_note']
write_csv(OUT/'alpha_sensitivity_final.csv', alpha_fields, alpha_rows)

# Lambda sensitivity
lam_raw = read_csv(tables/'summary_sensitivity_lambda_aligned.csv')
best_noisy_l = max(lam_raw, key=lambda r: float(r['imagenet100_noisy_acc']))
best_clean_l = max(lam_raw, key=lambda r: float(r['imagenet100_clean_acc']))
best_lfer_l = max(lam_raw, key=lambda r: float(r['lfer']))
best_spec_l = min(lam_raw, key=lambda r: float(r['spec_dist']))
best_feat_l = max(lam_raw, key=lambda r: float(r['feat_sim']))
lam_rows = []
for r in sorted(lam_raw, key=lambda r: float(r['lambda_freq'])):
    notes = []
    if r['lambda_freq'] == '0.0': notes.append('no frequency consistency; stability diagnostics drop strongly')
    if r['lambda_freq'] == '0.5': notes.append('recommended stability-oriented default; lowest SpecDist and highest FeatureSim')
    if r is best_noisy_l: notes.append('highest noisy acc')
    if r is best_clean_l: notes.append('highest clean acc')
    if r is best_lfer_l: notes.append('highest LFER')
    if r is best_spec_l: notes.append('lowest SpecDist')
    if r is best_feat_l: notes.append('highest FeatureSim')
    lam_rows.append({
        'method': r['method'], 'lambda_freq': fnum(r['lambda_freq']), 'alpha': fnum(r['alpha']), 'epoch': r['epoch'],
        'clean_acc': fnum(r['imagenet100_clean_acc']), 'noisy_acc': fnum(r['imagenet100_noisy_acc']),
        'lfer': fnum(r['lfer']), 'spec_dist': fnum(r['spec_dist']), 'feature_sim': fnum(r['feat_sim']),
        'total_params_m': fnum(r['total_params_m']), 'trainable_params_m': fnum(r['trainable_params_m']),
        'lfer_low_ratio': fnum(r['lfer_low_ratio']), 'num_heads': r['num_heads'],
        'source_file': 'tables/summary_sensitivity_lambda_aligned.csv',
        'interpretation_note': '; '.join(notes)
    })
lam_fields = ['method','lambda_freq','alpha','epoch','clean_acc','noisy_acc','lfer','spec_dist','feature_sim','total_params_m','trainable_params_m','lfer_low_ratio','num_heads','source_file','interpretation_note']
write_csv(OUT/'lambda_sensitivity_final.csv', lam_fields, lam_rows)

# Efficiency final
# Existing + supplementary rows, with explicit known/unknown batch sizes.
eff_rows = []
for key in ['Baseline','VPT','LoRA','DoRA','HiLo (Ours)']:
    r = old_eff[key]
    eff_rows.append({
        'method': 'SFD-Adapter' if key == 'HiLo (Ours)' else key,
        'source_group': 'old_main_results',
        'total_params_m': fnum(r['Total Params (M)']),
        'trainable_params_m': fnum(r['Trainable Params (M)']),
        'gflops': fnum(r['GFLOPs']),
        'throughput_images_s': fnum(r['Throughput (imgs/sec)']),
        'batch_size': '',
        'device': '',
        'source_file': 'old_main_results/table3_efficiency.csv',
        'comparability_note': 'Batch size/device not included in this CSV; compare cautiously with aligned supplementary throughput.'
    })
for key in ['AdaptFormer','SSF']:
    r = new_eff[key]
    eff_rows.append({
        'method': key,
        'source_group': 'aligned_supplement',
        'total_params_m': fnum(r['total_params_m']),
        'trainable_params_m': fnum(r['trainable_params_m']),
        'gflops': fnum(r['gflops_thop_rough']),
        'throughput_images_s': fnum(r['throughput_images_s']),
        'batch_size': r['batch_size'],
        'device': r['device'],
        'source_file': 'tables/efficiency_aligned.csv',
        'comparability_note': 'Batch size=128 and device=cuda are recorded for this supplementary run.'
    })
eff_fields = ['method','source_group','total_params_m','trainable_params_m','gflops','throughput_images_s','batch_size','device','source_file','comparability_note']
write_csv(OUT/'efficiency_final.csv', eff_fields, eff_rows)

# Diagnostic dynamics final: all available epoch logs for original main methods + supplementary baselines + selected SFD alpha/lambda default logs.
dyn_rows = []
def add_log(method, source_group, path, selector_note):
    for r in read_csv(path):
        dyn_rows.append({
            'method': method,
            'source_group': source_group,
            'epoch': r.get('epoch',''),
            'loss': fnum(r.get('loss','')),
            'ce_loss': fnum(r.get('ce_loss','')),
            'freq_loss': fnum(r.get('freq_loss','')),
            'lambda_freq': fnum(r.get('lambda_freq','')),
            'alpha': fnum(r.get('alpha','')),
            'val_acc_noisy_or_imagenet100_noisy_acc': fnum(r.get('val_acc_noisy', r.get('imagenet100_noisy_acc',''))),
            'imagenet100_clean_acc': fnum(r.get('imagenet100_clean_acc','')),
            'lfer': fnum(r.get('lfer','')),
            'spec_dist': fnum(r.get('spec_dist','')),
            'feature_sim': fnum(r.get('feat_sim','')),
            'source_file': str(path.relative_to(ROOT)),
            'selector_note': selector_note,
        })

add_log('VPT', 'old_main_results', old/'VPT_unified_log.csv', 'original unified log; use for dynamics plots')
add_log('LoRA', 'old_main_results', old/'LoRA_Rank8_unified_log.csv', 'original unified log; use for dynamics plots')
add_log('DoRA', 'old_main_results', old/'DoRA_Aligned_unified_log.csv', 'original unified log; use for dynamics plots')
add_log('SFD-Adapter-old-main', 'old_main_results', old/'HiLo_Ours_log.csv', 'original unified SFD/HiLo log; main-table diagnostics selected by maximum noisy validation accuracy')
add_log('AdaptFormer', 'aligned_supplement', logs/'AdaptFormer_best_log.csv', 'supplementary baseline log')
add_log('SSF', 'aligned_supplement', logs/'SSF_best_log.csv', 'supplementary baseline log')
add_log('SFD-alpha-0.5', 'aligned_supplement', logs/'SFD_alpha_0.5_log.csv', 'alpha sweep default-configuration log')
add_log('SFD-lambda-0.5', 'aligned_supplement', logs/'SFD_lambda_0.5_log.csv', 'lambda sweep recommended default log')

dyn_fields = ['method','source_group','epoch','loss','ce_loss','freq_loss','lambda_freq','alpha','val_acc_noisy_or_imagenet100_noisy_acc','imagenet100_clean_acc','lfer','spec_dist','feature_sim','source_file','selector_note']
write_csv(OUT/'diagnostic_dynamics_final.csv', dyn_fields, dyn_rows)

# Source mapping and audit notes
source_mapping = """# Source mapping for SFD revision processed tables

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
"""
(OUT/'source_mapping.md').write_text(source_mapping, encoding='utf-8')

notes = f"""# Data audit notes for SFD-Adapter revision

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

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
"""
(OUT/'data_audit_notes.md').write_text(notes, encoding='utf-8')

# include local regeneration script with relative paths
regen = Path('/mnt/data/generate_sfd_processed.py').read_text(encoding='utf-8')
regen = regen.replace("ROOT = Path('01_data/raw/paper_revision_pack')", "ROOT = Path('01_data/raw/paper_revision_pack')")
regen = regen.replace("OUT = Path('01_data/processed')", "OUT = Path('01_data/processed')")
(OUT/'generate_processed_tables.py').write_text(regen, encoding='utf-8')

# zip final bundle
zip_path = Path('/mnt/data/SFD_processed_tables.zip')
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, arcname=f"01_data/processed/{p.name}")
print(f"Wrote {OUT} and {zip_path}")
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size)
