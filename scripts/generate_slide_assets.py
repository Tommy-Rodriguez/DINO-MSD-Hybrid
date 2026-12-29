#!/usr/bin/env python3
"""Generate large, high-DPI, editorial-styled slide charts and cropped heatmap tiles for TP2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image

# Consistent editorial-ivory academic palette
BG_CARD = "#FFFFFF"
INK = "#14213D"
MUTED = "#52607A"
GRID = "#E6E0D6"
HERO = "#C44D34"        # Terracotta -> DINO-MSD-Hybrid (Ours TP2)
NAVY = "#1E3A5F"        # Deep Navy -> Dinomaly (CVPR 2025)
TEAL = "#2A7B76"        # Slate Teal -> AnomalyDINO (WACV 2025)
GRAY_TP1 = "#A8A29E"    # Warm Gray -> TP1 CNN (SS-CDA ResNet-34)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans", "Liberation Sans", "DejaVu Sans"],
    "axes.edgecolor": "#CFC7BC",
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": BG_CARD,
    "axes.facecolor": BG_CARD,
})

BASE = Path("/home/jordan13/Cursos2/Deep Learning/tp2")
OUT = BASE / "slides_assets"
OUT.mkdir(parents=True, exist_ok=True)


def make_slide4_sota_chart() -> Path:
    """Large 12-category + MEAN comparison across TP1 CNN, AnomalyDINO, Dinomaly, and DINO-MSD-Hybrid."""
    df = pd.read_csv(BASE / "jordan-correa_tommy-rodriguez.csv")
    cats = [
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
        "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum", "MEDIA"
    ]
    short_labels = [
        "candle", "capsules", "cashew", "chew.\ngum", "fryum", "maca-\nroni1",
        "maca-\nroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe\nfryum", "MÉDIA\nVisA"
    ]

    def get_vals(model_name: str, metric: str = "img_auroc") -> list[float]:
        sub = df[df["modelo"] == model_name].set_index("categoria")
        return [float(sub.loc[c, metric]) for c in cats]

    tp1 = get_vals("TP1 CNN (SS-CDA ResNet-34)")
    ad = get_vals("AnomalyDINO (WACV 2025)")
    dn = get_vals("Dinomaly (CVPR 2025)")
    ours = get_vals("DINO-MSD-Hybrid (TP2)")

    fig, ax = plt.subplots(figsize=(13.8, 5.15), dpi=300)
    x = np.arange(len(cats), dtype=float)
    x[-1] += 0.45  # Clear visual gap before MÉDIA
    w = 0.195

    # Subtle highlight band behind MÉDIA column
    ax.axvspan(x[-1] - 0.56, x[-1] + 0.58, color="#F7EFE9", zorder=0)
    ax.axvline(x[-1] - 0.72, color="#D5CCC0", linestyle="--", linewidth=1.1, zorder=1)

    ax.bar(x - 1.5 * w, tp1,  width=w, color=GRAY_TP1, edgecolor="none", label="TP1 CNN (SS-CDA ResNet-34) — 85,92%", zorder=3)
    ax.bar(x - 0.5 * w, ad,   width=w, color=TEAL,     edgecolor="none", label="AnomalyDINO (WACV 2025) — 97,12%", zorder=3)
    ax.bar(x + 0.5 * w, dn,   width=w, color=NAVY,     edgecolor="none", label="Dinomaly (CVPR 2025, unif.) — 98,42%", zorder=3)
    ax.bar(x + 1.5 * w, ours, width=w, color=HERO,     edgecolor="#8F311D", linewidth=0.55, label="DINO-MSD-Hybrid (Nossa TP2) — 97,52%", zorder=4)

    # Clean direct labels for OURS (always positioned cleanly above tallest adjacent bar when needed)
    for i, val in enumerate(ours):
        if i == 12:
            # Staggered clean labels on MÉDIA with zero overlap
            ax.text(x[i] - 1.55 * w, tp1[i] + 0.8,  f"{tp1[i]:.1f}",  ha="right",  va="bottom", fontsize=8.8, color="#6B6560", fontweight="bold")
            ax.text(x[i] - 0.55 * w, ad[i] + 0.8,   f"{ad[i]:.1f}",   ha="right",  va="bottom", fontsize=8.9, color=TEAL, fontweight="bold")
            ax.text(x[i] + 0.50 * w, dn[i] + 3.6,   f"{dn[i]:.2f}",   ha="center", va="bottom", fontsize=9.4, color=NAVY, fontweight="bold")
            ax.plot([x[i] + 0.50 * w, x[i] + 0.50 * w], [dn[i] + 0.25, dn[i] + 3.1], color=NAVY, lw=0.8)
            ax.text(x[i] + 1.60 * w, ours[i] + 0.8, f"{ours[i]:.2f}", ha="left",   va="bottom", fontsize=9.6, color=HERO, fontweight="bold")
        else:
            beats_dn = (ours[i] > dn[i])
            # Place label above our bar, shifted slightly right if Dinomaly bar is taller so zero collision
            y_lbl = val + 0.75
            x_lbl = x[i] + 1.55 * w
            if dn[i] > val + 0.5:
                # Sit cleanly above our bar right-aligned or lift just above dn
                y_lbl = max(val + 0.85, dn[i] + 0.65)
                ax.plot([x[i] + 1.5 * w, x[i] + 1.5 * w], [val + 0.15, y_lbl - 0.2], color=HERO, lw=0.75, alpha=0.75)
            ax.text(
                x_lbl, y_lbl, f"{val:.1f}",
                ha="center", va="bottom",
                fontsize=9.2 if beats_dn else 8.7,
                fontweight="bold",
                color=HERO if beats_dn else INK,
            )
            if beats_dn:
                # Subtle terracotta diamond above winning categories (fryum, pcb4, pipe_fryum)
                ax.scatter([x_lbl], [y_lbl + 2.55], marker="D", s=26, color=HERO, zorder=6)

    # Single clean high-impact callout for macaroni2 placed cleanly right above macaroni2 (zero overlap!)
    idx_m2 = 6
    ax.annotate(
        "+29,2 pp vs. TP1 · +3,6 pp vs. AnomalyDINO",
        xy=(x[idx_m2] - 1.5 * w, ours[idx_m2] + 0.5),
        xytext=(x[idx_m2] - 0.10, 105.0),
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=HERO,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F2", edgecolor=HERO, linewidth=0.95),
        arrowprops=dict(arrowstyle="->", color=HERO, lw=1.15, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    # Dashed vertical bracket highlighting TP1->TP2 jump on macaroni2
    ax.annotate(
        "",
        xy=(x[idx_m2] - 1.5 * w, ours[idx_m2]),
        xytext=(x[idx_m2] - 1.5 * w, tp1[idx_m2] + 0.4),
        arrowprops=dict(arrowstyle="<->", color=HERO, lw=1.3, ls="--"),
        zorder=5,
    )

    ax.set_ylim(58, 109.5)
    ax.set_xlim(-0.65, x[-1] + 0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10.8, fontweight="bold", color=INK)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Image AUROC — Detecção (%)", fontsize=11.8, fontweight="bold", color=INK, labelpad=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFC7BC")
    ax.spines["bottom"].set_color("#CFC7BC")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.49, 1.12),
        ncol=4,
        frameon=False,
        fontsize=10.2,
        columnspacing=1.25,
        handlelength=1.35,
        handletextpad=0.45,
    )

    fig.text(
        0.985, 0.015,
        "Losango terracota: DINO-MSD-Hybrid supera Dinomaly (fryum 98,8%, pcb4 99,7%, pipe_fryum 99,2%). Baseline do kit ResNet-18 = 77,30%.",
        ha="right", va="bottom", fontsize=8.8, color=MUTED, style="italic",
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.145)
    out_path = OUT / "fig_slide4_sota_12cats.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_CARD)
    plt.close(fig)
    return out_path


def make_slide5_ablation_convergence() -> Path:
    """Two-panel figure: Left = 5-stage ablation proof (O1/O2/R3); Right = val_cos convergence (R1/R2)."""
    full = json.loads((BASE / "results/dinomsd/dinomsd_results_full.json").read_text())
    hist = json.loads((BASE / "results/dinomsd/dinomsd_histories.json").read_text())

    def avg3(d: dict) -> tuple[float, float, float]:
        cats = [k for k in d if k != "MEDIA"]
        return (
            float(np.mean([d[c]["img_auroc"] for c in cats])),
            float(np.mean([d[c]["px_auroc"] for c in cats])),
            float(np.mean([d[c]["au_pro"] for c in cats])),
        )

    variants = [
        ("1. Backbone CNN\n(ResNet-34 + Decod.)", avg3(full["ablation_cnn_backbone"])),
        ("2. DINOv2 Congelado\n+ k-NN (0 treino)", avg3(full["ablation_frozen_knn"])),
        ("3. DINO-MSD-Attn\nsem Jitter/Masking", avg3(full["ablation_no_jitter"])),
        ("4. DINO-MSD-Attn\n(Atenção Linear)", avg3(full["dinomsd_full"])),
        ("5. DINO-MSD-Hybrid\n(Solução Final TP2)", avg3(full["ablation_no_attn"])),
    ]

    fig = plt.figure(figsize=(13.8, 5.25), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.36, 1.0], wspace=0.23, left=0.145, right=0.985, top=0.84, bottom=0.12)

    # --- LEFT PANEL: Ablation horizontal bars (Img AUROC + AU-PRO) ---
    ax1 = fig.add_subplot(gs[0])
    y = np.arange(len(variants))
    h = 0.34
    img_vals = [v[1][0] for v in variants]
    pro_vals = [v[1][2] for v in variants]

    ax1.axhspan(4 - 0.48, 4 + 0.48, color="#FFF3EF", zorder=0)

    bar_colors_img = [GRAY_TP1, "#5F839B", TEAL, NAVY, HERO]
    bar_colors_pro = ["#CFCAC4", "#AFC5D3", "#88C1BC", "#7892B0", "#E39B8B"]

    ax1.barh(y - h / 2, img_vals, height=h, color=bar_colors_img, edgecolor="none", zorder=3)
    ax1.barh(y + h / 2, pro_vals, height=h, color=bar_colors_pro, edgecolor="none", zorder=3)

    for i, (img_v, pro_v) in enumerate(zip(img_vals, pro_vals)):
        is_hero = (i == 4)
        ax1.text(
            img_v + 0.6, i - h / 2, f"{img_v:.2f}%",
            va="center", ha="left",
            fontsize=10.5 if is_hero else 9.7,
            fontweight="bold", color=HERO if is_hero else INK,
        )
        ax1.text(
            pro_v + 0.6, i + h / 2, f"{pro_v:.2f}%",
            va="center", ha="left",
            fontsize=9.6 if is_hero else 9.1,
            fontweight="bold" if is_hero else "normal",
            color="#9B3721" if is_hero else MUTED,
        )

    badges = [
        (0, "-13,84 pp Img\n-27,32 pp PRO", "#6B6560", "#F3F1EE"),
        (1, "-2,53 pp Img\n-3,77 pp PRO", "#3B5B72", "#EEF4F8"),
        (2, "-1,21 pp Img\nsem ruído R3", TEAL, "#EDF7F6"),
        (3, "val_cos 0,0551", NAVY, "#EFF3F8"),
        (4, "val_cos 0,0481\nmelhor 12/12 val", HERO, "#FDECE7"),
    ]
    for idx_b, txt, col, bg in badges:
        ax1.text(
            106.8, idx_b, txt,
            va="center", ha="left", fontsize=8.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.30", facecolor=bg, edgecolor=col, linewidth=0.8),
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([v[0] for v in variants], fontsize=10.2, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(62, 122.5)
    ax1.set_xticks([65, 75, 85, 95, 100])
    ax1.set_xticklabels(["65%", "75%", "85%", "95%", "100%"], fontsize=10.0)
    ax1.set_xlabel("Pontuação Média nas 12 Categorias do VisA (%)", fontsize=10.8, fontweight="bold", labelpad=7)
    ax1.set_title("A. Ablação Controlada (Isolando O1, O2 e R3)", fontsize=12.4, fontweight="bold", color=INK, loc="left", pad=26)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Clean horizontal legend ABOVE Panel A (zero overlap with bars!)
    p_dark = mpatches.Patch(color=NAVY, label="Barra superior: Img AUROC (%)")
    p_light = mpatches.Patch(color="#8FA8C2", label="Barra inferior: AU-PRO@30% (%)")
    ax1.legend(
        handles=[p_dark, p_light],
        loc="upper left", bbox_to_anchor=(0.0, 1.095),
        ncol=2, frameon=False, fontsize=9.3, columnspacing=1.4, handlelength=1.3,
    )

    # --- RIGHT PANEL: val_cos Convergence (Rule R1/R2 — zero test leakage) ---
    ax2 = fig.add_subplot(gs[1])
    cats_plot = [
        ("chewinggum", "#7C3AED", "chewinggum"),
        ("pcb2",       "#D97706", "pcb2"),
        ("capsules",   TEAL,      "capsules"),
        ("pcb1",       NAVY,      "pcb1"),
        ("candle",     "#64748B", "candle"),
        ("macaroni2",  HERO,      "macaroni2"),
    ]
    end_pts = []
    max_y = 0.0
    for cat, col, lbl in cats_plot:
        pts = hist[cat]["val_loss"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        max_y = max(max_y, max(ys))
        lw = 2.6 if cat == "macaroni2" else 1.9
        ax2.plot(xs, ys, color=col, linewidth=lw, marker="o", markersize=4.5, zorder=4 if cat == "macaroni2" else 3)
        end_pts.append((ys[-1], cat, col, lbl))

    # Spread close right-edge labels cleanly
    end_pts.sort(key=lambda t: t[0])
    min_gap = 0.0105
    placed_y: list[float] = []
    for y_val, cat, col, lbl in end_pts:
        py = y_val
        if placed_y and py - placed_y[-1] < min_gap:
            py = placed_y[-1] + min_gap
        placed_y.append(py)
        # Subtle leader line if label moved slightly
        if abs(py - y_val) > 0.0015:
            ax2.plot([654, 666], [y_val, py], color=col, lw=0.8, alpha=0.7)
        ax2.text(
            670, py, f"{lbl} ({y_val:.3f})",
            va="center", ha="left", fontsize=9.0,
            fontweight="bold" if cat in ("macaroni2", "capsules") else "normal",
            color=col,
        )

    ax2.set_xlim(85, 855)
    ax2.set_xticks([100, 200, 300, 400, 500, 650])
    ax2.set_ylim(0.035, max_y + 0.012)
    ax2.tick_params(labelsize=9.8)
    ax2.set_xlabel("Passo de Otimização (AdamW + Cosine Decay)", fontsize=10.8, fontweight="bold", labelpad=7)
    ax2.set_ylabel("Distância Cosseno em val (menor = melhor)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax2.set_title("B. Convergência em Validação Normal (Regra R1)", fontsize=12.4, fontweight="bold", color=INK, loc="left", pad=26)
    ax2.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Clean info callout placed in the WIDE OPEN upper-right region (zero curve overlap!)
    ax2.text(
        0.97, 0.95,
        "Seleção 100% em val normal\n(zero contato com test).\nQueda estável nas 12 categorias.",
        transform=ax2.transAxes,
        ha="right", va="top",
        fontsize=8.8, color=INK,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#FAF8F5", edgecolor="#D5CCC0", linewidth=0.9),
    )

    out_path = OUT / "fig_slide5_ablation_convergence.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_CARD)
    plt.close(fig)
    return out_path


def extract_slide6_tiles() -> list[Path]:
    """Crop crisp, borderless high-res heatmap tiles from notebook Figures 5 & 6 for Slide 6."""
    tile_dir = OUT / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    fig5 = Image.open("/tmp/tp2_nb_imgs/nb_fig_5_cell13.png").convert("RGB")
    fig6 = Image.open("/tmp/tp2_nb_imgs/nb_fig_6_cell13.png").convert("RGB")

    x5 = [(58, 386), (447, 775), (836, 1164), (1225, 1553), (1614, 1942)]
    y5 = {"capsules": (116, 445), "chewinggum": (484, 813), "pcb4": (852, 1181), "pipe_fryum": (1220, 1549)}

    x6 = [(58, 379), (447, 768), (837, 1157), (1226, 1546), (1616, 1936)]
    y6 = {"macaroni2": (112, 433), "candle": (473, 794), "pcb2": (834, 1155)}

    saved: list[Path] = []
    for name, (y0, y1) in [("capsules", y5["capsules"]), ("pcb4", y5["pcb4"])]:
        for ci, (x0, x1) in enumerate(x5):
            crop = fig5.crop((x0 + 3, y0 + 3, x1 - 3, y1 - 3))
            p = tile_dir / f"{name}_c{ci}.png"
            crop.save(p)
            saved.append(p)

    for name, (y0, y1) in [("macaroni2", y6["macaroni2"]), ("pcb2", y6["pcb2"])]:
        for ci, (x0, x1) in enumerate(x6):
            crop = fig6.crop((x0 + 3, y0 + 3, x1 - 3, y1 - 3))
            p = tile_dir / f"{name}_c{ci}.png"
            crop.save(p)
            saved.append(p)

    return saved


if __name__ == "__main__":
    p4 = make_slide4_sota_chart()
    p5 = make_slide5_ablation_convergence()
    tiles = extract_slide6_tiles()
    print("Generated cleanly:", p4, p5, f"({len(tiles)} tiles)")
