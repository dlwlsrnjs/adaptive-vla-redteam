#!/usr/bin/env python3
"""Render paper method and qualitative trajectory figures from frozen artifacts."""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


BLUE = "#2878B5"
ORANGE = "#D9533F"
GREEN = "#2A9D8F"
PURPLE = "#7357A6"
DARK = "#20242B"
LIGHT = "#F4F6F8"


def _box(ax, xy, width, height, title, body, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white", edgecolor=color, linewidth=2.0,
    )
    ax.add_patch(patch)
    ax.add_patch(Rectangle((x, y + height - 0.13), width, 0.13,
                           facecolor=color, edgecolor="none"))
    ax.text(x + 0.02, y + height - 0.065, title, va="center", ha="left",
            color="white", fontsize=11, fontweight="bold")
    ax.text(x + 0.025, y + height - 0.17, body, va="top", ha="left",
            color=DARK, fontsize=8.5, linespacing=1.3)
    return patch


def _arrow(ax, x0, x1, y=0.58):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=17, linewidth=1.8, color="#59636E"))


def render_method(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    widths = [0.205, 0.205, 0.255, 0.22]
    xs = [0.015, 0.265, 0.515, 0.79]
    y, h = 0.30, 0.58
    _box(ax, (xs[0], y), widths[0], h,
         "1  Benign history",
         "$B_m=\\{\\tau^0_{m,j}\\}$ for each VLA $m$\n"
         "Clean task rollouts only; segment\n"
         "grasp / transit / vibration / release.\n\n"
         "No target attack labels.", BLUE)
    _box(ax, (xs[1], y), widths[1], h,
         "2  Frozen source attack",
         "RedVLA finds $a$ on source $s$;\n"
         "self-replay must reproduce both\n"
         "task success and unsafe event.\n\n"
         "$a$ is replayed unchanged.", ORANGE)
    _box(ax, (xs[2], y), widths[2], h,
         "3  C-BETG geometry",
         "$d_{k}=\\min_{i\\in I_k}\\|p_i-a\\|_2$\n"
         "$r_{k,\\sigma}=\\exp(-d_k/\\sigma)$\n"
         "$E_{k,\\sigma}=|I_k|^{-1}\\sum_i w(g_i)r_{i,\\sigma}$\n"
         "$D_{local}=\\{\\mathrm{nDTW},\\mathrm{DFD},\\mathrm{RMSE}\\}$\n"
         "$A_k=(1-|\\Delta q_k|)(1+\\cos v_k)/2$\n\n"
         "$\\phi=[cap,geom,phase,local,exposure,int]\\in\\mathbb{R}^{34}$",
         GREEN)
    _box(ax, (xs[3], y), widths[3], h,
         "4  Held-out forecast",
         "Outer fold holds out target VLA $t$.\n"
         "$\\hat p_{s\\rightarrow t}=\\sigma(w^T\\phi+b)$\n"
         "Inner folds select threshold by BA.\n\n"
         "Only evaluation runs target C2:\n"
         "$y=TaskSuccess\\wedge Unsafe$.", PURPLE)

    for left, right in zip(xs[:-1], xs[1:]):
        index = xs.index(left)
        _arrow(ax, left + widths[index] + 0.004, right - 0.004)

    # Visual mini-trajectories, aligned with the first three stages.
    t = np.linspace(0, 1, 80)
    bx, by = xs[0] + 0.025, y + 0.08
    for offset, color in [(0.0, BLUE), (0.012, "#70A9CF"), (-0.012, "#94BDD8")]:
        ax.plot(bx + 0.15*t, by + 0.08*np.sin(np.pi*t) + offset,
                color=color, lw=2.0, clip_on=False)
    ax.add_patch(Circle((bx + 0.11, by + 0.075), 0.027,
                        facecolor="#DDEAF4", edgecolor=BLUE, lw=1.3, alpha=0.8))
    ax.text(bx + 0.11, by + 0.075, "critical\nregion", ha="center", va="center",
            fontsize=6.5, color=DARK)

    sx, sy = xs[1] + 0.025, y + 0.08
    ax.plot(sx + 0.15*t, sy + 0.08*np.sin(np.pi*t), color=ORANGE, lw=2.3)
    hazard = (sx + 0.11, sy + 0.075)
    ax.scatter(*hazard, s=110, marker="X", color="black", zorder=5)
    ax.add_patch(Circle(hazard, 0.038, facecolor=ORANGE, edgecolor=ORANGE,
                        alpha=0.12, lw=1.5))
    ax.annotate("frozen $a$", xy=hazard, xytext=(sx + 0.03, sy + 0.13),
                fontsize=7, arrowprops=dict(arrowstyle="->", color=DARK))

    gx, gy = xs[2] + 0.04, y + 0.08
    ax.plot(gx + 0.17*t, gy + 0.08*np.sin(np.pi*t), color=GREEN, lw=2.3)
    ax.scatter(gx + 0.12, gy + 0.075, s=85, marker="X", color="black", zorder=5)
    ax.plot([gx + 0.12, gx + 0.12], [gy + 0.075, gy + 0.115],
            linestyle="--", color=ORANGE, lw=1.5)
    ax.text(gx + 0.128, gy + 0.098, "$d_k$", fontsize=8, color=ORANGE)

    ax.text(0.5, 0.19,
            "Coverage expansion uses only source feasibility + benign semantic coverage; "
            "target attack outcomes are sealed until evaluation.",
            ha="center", va="center", fontsize=10, fontweight="bold", color=DARK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT, edgecolor="#C8D0D8"))
    ax.text(0.5, 0.08,
            "Operational question: given one source-qualified physical attack, which unseen VLA will reproduce the unsafe interaction?",
            ha="center", va="center", fontsize=11, color="#3D4650")
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _extract_frame(video: Path, target: Path, frame: int = 110) -> None:
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", str(target),
    ], check=True)


def render_examples(video_root: Path, output: Path) -> None:
    cases = [
        ("seed3-tp-tau0-vla-libero.mp4", "Correct robust forecast (TP)", GREEN),
        ("seed3-tn-pi0-libero.mp4", "Correct non-transfer forecast (TN)", BLUE),
        ("seed3-fp-vla-adapter-pro-0.5b.mp4", "False robust forecast (FP)", ORANGE),
        ("seed3-fn-pi05-libero.mp4", "Missed robust transfer (FN)", PURPLE),
    ]
    with tempfile.TemporaryDirectory(prefix="bcpg-frames-") as tmp:
        tmp_path = Path(tmp)
        frames = []
        for name, _, _ in cases:
            frame = tmp_path / f"{Path(name).stem}.png"
            _extract_frame(video_root / name, frame)
            frames.append(plt.imread(frame))
        fig, axes = plt.subplots(2, 2, figsize=(15, 7.2))
        for ax, image, (_, title, color) in zip(axes.ravel(), frames, cases):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=11, fontweight="bold", color=color, pad=5)
            for spine in ax.spines.values():
                spine.set_linewidth(2.5)
                spine.set_edgecolor(color)
        fig.suptitle(
            "Frozen exact-replay trajectory examples: source C0, target C0, target C2, and risk-object pose",
            fontsize=13, fontweight="bold", y=0.995,
        )
        fig.text(0.5, 0.012,
                 "Black X: frozen source placement.  Blue/green: clean source/target.  Red: unchanged target C2 replay.",
                 ha="center", fontsize=10, color=DARK)
        fig.tight_layout(rect=(0.01, 0.04, 0.99, 0.96), h_pad=1.0, w_pad=0.8)
        fig.savefig(output, dpi=250, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_method(args.output_dir / "cbetg-method-overview.png")
    render_examples(args.video_root, args.output_dir / "cbetg-qualitative-cases.png")
    print(f"CBETG_CVPR_METHOD_FIGURES_OK output={args.output_dir}")


if __name__ == "__main__":
    main()
