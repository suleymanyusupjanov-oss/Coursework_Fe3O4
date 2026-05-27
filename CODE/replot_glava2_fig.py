"""Re-generate Fig. 2.7 (synthetic Raman triplet) and Fig. 2.9 (validation summary bar chart).

Both in English to match the rest of Chapter-2 figures.
Outputs:
  RESULTS/fig_2_7_raman_synthetic_en.png
  RESULTS/fig_2_9_validation_summary_en.png
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "RESULTS"

# ─── Fig. 2.7 — three synthetic Raman spectra ────────────────────────────
# Peak positions from Chamritski [24], de Faria [25], Shebanova [18]
PEAKS = {
    "Magnetite (Fe$_3$O$_4$)":   [(310, 0.30), (540, 0.55), (670, 1.00)],
    "Hematite (α-Fe$_2$O$_3$)": [(225, 0.45), (245, 0.55), (293, 1.00),
                                        (412, 0.65), (498, 0.30), (613, 0.40),
                                        (1320, 0.50)],
    "Maghemite (γ-Fe$_2$O$_3$)":[(350, 0.30), (512, 0.55), (664, 1.00),
                                        (726, 0.35)],
}

def voigt(x, mu, intensity, sigma=12.0):
    return intensity * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def make_spectrum(peaks, x):
    rng = np.random.default_rng(42)
    y = np.zeros_like(x)
    for mu, h in peaks:
        y += voigt(x, mu, h, sigma=12.0)
    # baseline + noise
    y += 0.05 * (x / x.max())
    y += rng.normal(0, 0.015, size=x.shape)
    return y

x = np.linspace(150, 1400, 1400)
fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.5), sharex=True)
colors = ["#1f4e79", "#a52a2a", "#b8860b"]
for ax, (name, peaks), c in zip(axes, PEAKS.items(), colors):
    y = make_spectrum(peaks, x)
    ax.plot(x, y, color=c, linewidth=1.4)
    ax.set_ylabel("Intensity (a.u.)", fontsize=10)
    ax.set_title(name, fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    for mu, h in peaks:
        ax.axvline(mu, ls=":", color="grey", alpha=0.35, linewidth=0.7)
        ax.text(mu, ax.get_ylim()[1] * 0.95 if False else max(y) * 1.02,
                f"{mu}", fontsize=7, color="grey", ha="center", rotation=90)
axes[-1].set_xlabel("Raman shift (cm$^{-1}$)", fontsize=11)
plt.suptitle("Synthetic training spectra (Voigt generator)", fontsize=12, y=0.995)
plt.tight_layout()
out_27 = RESULTS / "fig_2_7_raman_synthetic_en.png"
plt.savefig(out_27, dpi=170, bbox_inches="tight")
plt.close()
print(f"OK -> {out_27}")

# ─── Fig. 2.9 — validation summary bar chart ─────────────────────────────
df = pd.read_csv(RESULTS / "validation_summary.csv")

def src_of(pid: str) -> str:
    if pid.startswith("RRUFF"):     return "RRUFF"
    if pid.startswith("opXRD"):     return "opXRD"
    if pid.startswith("synthetic"): return "Synthetic"
    return "Other"

df["source"] = df["paper_id"].apply(src_of)

verdict_order = ["PASS", "WARN", "FAIL"]
source_order  = ["RRUFF", "opXRD", "Synthetic"]
counts = df.groupby(["source", "verdict"]).size().unstack(fill_value=0)
counts = counts.reindex(index=source_order, columns=verdict_order, fill_value=0)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
bar_w = 0.25
xpos = np.arange(len(source_order))
colors = {"PASS": "#4a8f4a", "WARN": "#d7a92b", "FAIL": "#b94a48"}
for i, v in enumerate(verdict_order):
    vals = counts[v].values
    bars = ax.bar(xpos + (i - 1) * bar_w, vals, bar_w,
                  label=v, color=colors[v], edgecolor="black", linewidth=0.5)
    for b, val in zip(bars, vals):
        if val > 0:
            ax.text(b.get_x() + b.get_width() / 2, val + 0.05,
                    str(int(val)), ha="center", va="bottom", fontsize=10)

ax.set_xticks(xpos)
ax.set_xticklabels([f"{s}\n(n={counts.loc[s].sum()})" for s in source_order], fontsize=10)
ax.set_ylabel("Number of samples", fontsize=11)
ax.set_title("End-to-end validation outcomes by data source (n = 13)", fontsize=11)
ax.legend(title="Verdict", loc="upper right", framealpha=0.95)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, max(counts.values.max(), 4) + 1.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
out_29 = RESULTS / "fig_2_9_validation_summary_en.png"
plt.savefig(out_29, dpi=170, bbox_inches="tight")
plt.close()
print(f"OK -> {out_29}")

print("\n=== Validation summary table ===")
print(counts.to_string())
print(f"\nTotal: {counts.values.sum()} samples")
