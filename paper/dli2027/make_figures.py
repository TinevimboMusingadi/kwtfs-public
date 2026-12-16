"""Figures for the v4 paper, from docs/data/v4_results.json only."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "docs/data/v4_results.json"))
OUT = ROOT / "paper/dli2027/figures"
SIZES = ["1.7B", "4B", "8B"]
C = {"sft": "#7f7f7f", "e2": "#1f77b4", "e3b": "#d62728"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})

# Figure 1: validation accuracy and tokens by GRPO step.
fig, ax = plt.subplots(2, 3, figsize=(6.8, 3.6), sharex=True)
for j, s in enumerate(SIZES):
    sel = D["r1_stopping"][s]["select"]
    sft = sel["sft"]["val_v4"]
    for arm, lab in [("e2", "Outcome"), ("e3b", "Regret")]:
        cur = sel[arm]["curve"]["val_v4"]
        st = sorted(int(k) for k in cur)
        m = [cur[str(k)]["acc_mean"] for k in st]
        sd = [cur[str(k)]["acc_sd"] for k in st]
        tk = [cur[str(k)]["tokens_mean"] for k in st]
        ax[0, j].plot(st, m, "o-", color=C[arm], ms=3, lw=1.2, label=lab)
        ax[0, j].fill_between(st, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)],
                              color=C[arm], alpha=0.15, lw=0)
        ax[1, j].plot(st, tk, "o-", color=C[arm], ms=3, lw=1.2)
    ax[0, j].axhline(sft["acc"], ls="--", color=C["sft"], lw=1, label="SFT start")
    ax[1, j].axhline(sft["tokens"], ls="--", color=C["sft"], lw=1)
    ax[0, j].set_title(f"Qwen3-{s}")
    ax[1, j].set_xlabel("GRPO step")
    ax[0, j].set_xticks([25, 50, 75, 100, 125, 150])
ax[0, 0].set_ylabel("Val-B accuracy")
ax[1, 0].set_ylabel("tokens / question")
ax[0, 0].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "val_curves.pdf")

# Figure 2: test accuracy at the validated step, per split, with seeds.
SPL = [("test", "Test-A"), ("ood", "OOD-A"), ("ood_hard", "Hard OOD"),
       ("test_v4", "Test-B"), ("ood_v4", "OOD-B")]
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.4), sharey=True)
for j, s in enumerate(SIZES):
    t = D["r1_stopping"][s]["test"]
    for i, (k, lab) in enumerate(SPL):
        r = t[k]
        ax[j].bar(i - 0.27, r["sft"]["acc"], 0.25, color=C["sft"], label="SFT" if i == 0 else None)
        for off, arm, name in [(0, "e2", "Outcome"), (0.27, "e3b", "Regret")]:
            ax[j].bar(i + off, r[arm]["acc_mean"], 0.25, color=C[arm], alpha=0.85,
                      label=name if i == 0 else None)
            ax[j].scatter([i + off] * len(r[arm]["per_seed"]), r[arm]["per_seed"], s=4,
                          color="k", zorder=3)
    ax[j].set_xticks(range(len(SPL)))
    ax[j].set_xticklabels([l for _, l in SPL], rotation=35, ha="right")
    ax[j].set_title(f"Qwen3-{s}, step 25")
    ax[j].set_ylim(0.4, 1.0)
ax[0].set_ylabel("test accuracy (auto)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=3)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / "test_step25.pdf")

# Figure 3: accuracy against tokens on the v3 test split.
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.2), sharey=True)
for j, s in enumerate(SIZES):
    t = D["r1_stopping"][s]["test"]["test"]
    cot = D[s]["test"]["per_model"]["sft"]["cot"]
    ax[j].scatter(t["sft"]["tokens"], t["sft"]["acc"], color=C["sft"], marker="s", s=22, label="SFT auto")
    ax[j].scatter(cot["tokens"], cot["acc"], color=C["sft"], marker="^", s=22, label="SFT forced reasoning")
    for arm, name in [("e2", "Outcome, step 25"), ("e3b", "Regret, step 25")]:
        ax[j].errorbar(t[arm]["tokens_mean"], t[arm]["acc_mean"], yerr=t[arm]["acc_sd"], fmt="o",
                       color=C[arm], ms=4, capsize=2, label=name)
    ax[j].set_title(f"Qwen3-{s}")
    ax[j].set_xlabel("tokens / question")
ax[0].set_ylabel("Test-A accuracy")
ax[0].legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "acc_tokens.pdf")
print("ok")
