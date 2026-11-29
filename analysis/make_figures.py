import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon.config import ROOT

DATA = ROOT / "docs" / "data"
OUT = ROOT / "paper" / "figures"
ORDER = ["assemblee", "senat", "uk_commons", "us_congress", "italy"]
COLORS = {"assemblee": "#2a78d6", "senat": "#eb6834", "uk_commons": "#1baf7a", "us_congress": "#eda100", "italy": "#e87ba4"}
SHORT = {"assemblee": "FR Assembly", "senat": "FR Senate", "uk_commons": "UK Commons", "us_congress": "US Congress",
         "italy": "IT Parliament"}

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#7a7974",
    "axes.grid": True, "grid.color": "#e9e7e2", "grid.linewidth": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
})


def load(name: str):
    return json.loads((DATA / f"{name}.json").read_text())


def fig_parliaments() -> None:
    eff = load("parliaments")["effects"]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), sharey=True)
    for ax, emotion in zip(axes, ["valence", "arousal"]):
        rows = {r["source"]: r for r in eff[emotion]}
        rows["uk_commons"] = {"raw_effect": 0.0, "adjusted_effect": 0.0, "adjusted_se": 0.0}
        for i, s in enumerate(ORDER):
            r = rows[s]
            ax.plot([r["raw_effect"], r["adjusted_effect"]], [i, i], color="#b9b7b0", lw=1, zorder=1)
            ax.scatter(r["raw_effect"], i, s=16, facecolors="white", edgecolors=COLORS[s], lw=1.1, zorder=2)
            ax.errorbar(r["adjusted_effect"], i, xerr=1.96 * r["adjusted_se"], fmt="o", ms=4, color=COLORS[s], zorder=3)
        ax.axvline(0, color="#7a7974", lw=0.7)
        ax.set_title(emotion)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("gap to UK Commons")
    axes[0].set_yticks(range(len(ORDER)), [SHORT[s] for s in ORDER])
    axes[0].invert_yaxis()
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "parliaments.pdf")
    plt.close(fig)


def fig_trends() -> None:
    tr = load("trends")["arousal"]
    fig, ax = plt.subplots(figsize=(3.45, 1.6))
    for s in ORDER:
        r = sorted([d for d in tr if d["source"] == s], key=lambda d: d["year"])
        if not r:
            continue
        x = [d["year"] for d in r]
        m = [d["mean"] for d in r]
        c = [d["ci95"] for d in r]
        ax.fill_between(x, [a - b for a, b in zip(m, c)], [a + b for a, b in zip(m, c)], color=COLORS[s], alpha=0.18, lw=0)
        ax.plot(x, m, color=COLORS[s], label=SHORT[s])
    ax.set_ylabel("mean arousal")
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.32), handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "trends.pdf")
    plt.close(fig)


def fig_transcription() -> None:
    tr = {r["source"]: r for r in load("parliaments")["transcription"]}
    fig, ax = plt.subplots(figsize=(1.7, 1.25))
    vals = [100 * tr[s]["exclamation_share"] for s in ORDER]
    ax.barh(range(len(ORDER)), vals, color=[COLORS[s] for s in ORDER], height=0.65)
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=6)
    ax.set_yticks(range(len(ORDER)), [SHORT[s] for s in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("% speeches with '!'")
    ax.set_xlim(0, max(vals) * 1.35)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "transcription.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_parliaments()
    fig_trends()
    fig_transcription()
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
