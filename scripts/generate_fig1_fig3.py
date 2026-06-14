import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

base = Path(r"D:/文献阅读与写作/论文投稿/图像鲁棒性研究方案/论文图片/HILO修改与重投/第四次投稿/SFD实验补充重投/01_data/processed")
out = Path(r"D:/文献阅读与写作/论文投稿/图像鲁棒性研究方案/论文图片/HILO修改与重投/第四次投稿/SFD实验补充重投/03_figures/pdf")
out.mkdir(parents=True, exist_ok=True)

main_df = pd.read_csv(base / "main_comparison_extended.csv")
dyn_df = pd.read_csv(base / "diagnostic_dynamics_final.csv")

fig1_df = main_df[["method", "imagenet100c_mean_acc", "lfer", "feature_sim", "spec_dist", "throughput_images_s"]].copy()
fig1_df = fig1_df.dropna(subset=["imagenet100c_mean_acc", "lfer"])
throughput = fig1_df["throughput_images_s"].fillna(fig1_df["throughput_images_s"].median())
sizes = 80 + (throughput - throughput.min()) / (throughput.max() - throughput.min() + 1e-9) * 320

plt.figure(figsize=(8.6, 6.6))
plt.scatter(fig1_df["imagenet100c_mean_acc"], fig1_df["lfer"], s=sizes, alpha=0.75)
for _, row in fig1_df.iterrows():
    x = row["imagenet100c_mean_acc"]
    y = row["lfer"]
    label = row["method"]
    if label == "SFD-Adapter":
        xytext = (8, 6)
    elif label == "SSF":
        xytext = (6, -10)
    elif label == "AdaptFormer":
        xytext = (6, 6)
    elif label == "Baseline":
        xytext = (-38, -4)
    else:
        xytext = (6, -2)
    plt.annotate(label, (x, y), textcoords="offset points", xytext=xytext, fontsize=9)
plt.xlabel("ImageNet-100-C Mean Accuracy (%)")
plt.ylabel("LFER")
plt.title("Figure 1. Robustness--Efficiency--Stability Trade-off")
plt.grid(True, alpha=0.3)
rep_values = [330, 360, 395]
rep_sizes = 80 + (np.array(rep_values) - throughput.min()) / (throughput.max() - throughput.min() + 1e-9) * 320
handles = [plt.scatter([], [], s=s, alpha=0.75) for s in rep_sizes]
labels = [f"{v} img/s" for v in rep_values]
legend1 = plt.legend(handles, labels, title="Throughput", loc="lower right", frameon=True)
plt.gca().add_artist(legend1)
plt.tight_layout()
plt.savefig(out / "fig1_tradeoff_overview.pdf", bbox_inches="tight")
plt.close()

keep_methods = ["VPT", "DoRA", "AdaptFormer", "SSF", "SFD-lambda-0.5"]
plot_df = dyn_df[dyn_df["method"].isin(keep_methods)].copy()
name_map = {"SFD-lambda-0.5": "SFD-Adapter", "VPT": "VPT", "DoRA": "DoRA", "AdaptFormer": "AdaptFormer", "SSF": "SSF"}
plot_df["plot_method"] = plot_df["method"].map(name_map)
order = ["VPT", "DoRA", "AdaptFormer", "SSF", "SFD-Adapter"]
metric_specs = [("lfer", "LFER", "Figure 3a. LFER Dynamics During Fine-tuning", "fig3a_lfer_dynamics"), ("spec_dist", "SpecDist", "Figure 3b. SpecDist Dynamics During Fine-tuning", "fig3b_specdist_dynamics"), ("feature_sim", "FeatureSim", "Figure 3c. FeatureSim Dynamics During Fine-tuning", "fig3c_featuresim_dynamics")]
for metric, ylabel, title, stem in metric_specs:
    plt.figure(figsize=(8.6, 6.0))
    for method in order:
        sub = plot_df[plot_df["plot_method"] == method].sort_values("epoch")
        plt.plot(sub["epoch"], sub[metric], marker="o", linewidth=1.8, markersize=3.8, label=method)
    plt.xlabel("Fine-tuning Epochs")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close()
