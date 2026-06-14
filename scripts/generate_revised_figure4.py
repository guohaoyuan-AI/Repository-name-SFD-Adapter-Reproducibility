import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(r"D:/文献阅读与写作/论文投稿/图像鲁棒性研究方案/论文图片/HILO修改与重投/第四次投稿/SFD实验补充重投/01_data/processed")
out = Path(r"D:/文献阅读与写作/论文投稿/图像鲁棒性研究方案/论文图片/HILO修改与重投/第四次投稿/SFD实验补充重投/03_figures/pdf")
out.mkdir(parents=True, exist_ok=True)

alpha_df = pd.read_csv(base / "alpha_sensitivity_final.csv").sort_values("alpha")
lambda_df = pd.read_csv(base / "lambda_sensitivity_final.csv").sort_values("lambda_freq")

plt.figure(figsize=(7.6, 5.2))
plt.plot(alpha_df["alpha"], alpha_df["noisy_acc"], marker="o", linewidth=1.8, label="Noisy accuracy")
plt.axvline(0.5, linestyle="--", linewidth=1.2, label=r"Default $\alpha=0.5$")
plt.xlabel(r"Capacity allocation ratio $\alpha$")
plt.ylabel("Noisy accuracy (%)")
plt.title(r"Figure 4a. Sensitivity to $\alpha$")
plt.grid(True, alpha=0.3)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(out / "fig4a_alpha_sensitivity.pdf", bbox_inches="tight")
plt.close()

plt.figure(figsize=(7.6, 5.2))
plt.plot(lambda_df["lambda_freq"], lambda_df["feature_sim"], marker="o", linewidth=1.8, label="FeatureSim")
plt.axvline(0.5, linestyle="--", linewidth=1.2, label=r"Default $\lambda=0.5$")
plt.xlabel(r"Frequency consistency weight $\lambda$")
plt.ylabel("FeatureSim")
plt.title(r"Figure 4b. Sensitivity to $\lambda$")
plt.grid(True, alpha=0.3)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(out / "fig4b_lambda_sensitivity.pdf", bbox_inches="tight")
plt.close()
