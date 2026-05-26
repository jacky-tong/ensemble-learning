"""Generate comparison charts from VisDrone evaluation results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import RESULTS_DIR, FIGURES_DIR, CLASS_NAMES

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
for font in ["Microsoft YaHei", "SimHei"]:
    try:
        plt.rcParams["font.sans-serif"] = [font]
        break
    except: pass


def load():
    with open(Path(RESULTS_DIR) / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


def plot_map_comparison(results):
    data = results.get("ensemble_comparison", [])
    if not data: return

    data = [r for r in data if r.get("map50_custom", 0) > 0.01]
    methods = [r["method"].replace("A_SingleModel","Baseline")
               .replace("C_MultiSeed_WBF","Multi-Seed").replace("D_KFold_WBF","K-Fold")
               .replace("E_Snapshot_WBF","Snapshot").replace("F_Bootstrap_WBF","Bootstrap\n(Random Forest)")
               for r in data]
    maps = [r["map50_custom"] * 100 for r in data]
    mss = [r.get("inference_ms_per_image", 0) for r in data]

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c"]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(methods, maps, color=colors[:len(methods)], edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, maps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.2f}%", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Ensemble Methods: mAP@0.5 on VisDrone (YOLOv8n, 40 epochs)")
    baseline = maps[0] if maps else 0
    ax.axhline(y=baseline, color="gray", linestyle="--", alpha=0.7)
    ax.text(len(methods)-0.5, baseline+0.5, f"Baseline: {baseline:.2f}%", fontsize=10, color="gray")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "map50_comparison.png", dpi=150)
    plt.close()
    print("Saved: map50_comparison.png")

    # Speed vs accuracy
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (method, mv, ms) in enumerate(zip(methods, maps, mss)):
        ax.scatter(ms, mv, s=200, c=colors[i], edgecolors="white", linewidth=1.5, zorder=5)
        ax.annotate(method.replace("\n"," "), (ms, mv), textcoords="offset points",
                    xytext=(8, 8), fontsize=9)
    ax.set_xlabel("Inference Time (ms/image)")
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Speed vs Accuracy Trade-off")
    plt.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "speed_vs_accuracy.png", dpi=150)
    plt.close()
    print("Saved: speed_vs_accuracy.png")

    # Improvement over baseline
    fig, ax = plt.subplots(figsize=(9, 5))
    base = data[0]["map50_custom"] if data else 0
    imps = [(r["map50_custom"]/base - 1)*100 for r in data[1:]]
    mnames = methods[1:]
    colors_bar = ["#2ecc71" if v >= 0 else "#e74c3c" for v in imps]
    bars = ax.barh(mnames, imps, color=colors_bar, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, imps):
        ax.text(bar.get_width() + (0.3 if val>=0 else -0.3), bar.get_y()+bar.get_height()/2,
                f"{val:+.2f}%", ha="left" if val>=0 else "right", va="center", fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Improvement over Baseline (%)")
    ax.set_title("Ensemble Method Improvement over Single Model")
    plt.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "improvement_over_baseline.png", dpi=150)
    plt.close()
    print("Saved: improvement_over_baseline.png")


def main():
    print("Loading results...")
    plot_map_comparison(load())
    print(f"Charts saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
