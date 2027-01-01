"""
ver_resultados.py — Visor rápido de resultados de DINO-MSD-Hybrid (sin necesidad de GPU)

Autores: Jordan Rivaldo Correa García & Tommy Rodríguez Zavaleta (DECOM/UFOP, 2026)

Uso:
    python ver_resultados.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "jordan-correa_tommy-rodriguez.csv"
NB_PATH = ROOT / "jordan-correa_tommy-rodriguez.ipynb"
DINOMSD_JSON = ROOT / "results" / "dinomsd" / "dinomsd_results.json"


def load_ablation_summary():
    if not NB_PATH.exists():
        return []
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][11]["source"])
    start = src.index("{")
    data, _ = json.JSONDecoder().raw_decode(src, start)
    labels = [
        ("ablation_cnn_backbone", "1. CNN Backbone (ResNet-34 + mismo decod.)"),
        ("ablation_frozen_knn", "2. DINOv2 congelado + k-NN (0 treino)"),
        ("ablation_no_jitter", "3. DINO-MSD-Attn sin Jitter/Masking"),
        ("dinomsd_attn", "4. DINO-MSD-Attn (use_attention=True, 25.99M)"),
        ("dinomsd_hybrid_ref", "5. DINO-MSD-Hybrid (LocalConvMLP, use_attention=False, 21.30M)"),
    ]
    out = []
    for key, label in labels:
        if key in data:
            vals = list(data[key].values())
            out.append((
                label,
                sum(c["img_auroc"] for c in vals) / len(vals),
                sum(c["px_auroc"] for c in vals) / len(vals),
                sum(c["au_pro"] for c in vals) / len(vals),
            ))
    return out


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"No se encontró {CSV_PATH}")

    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8")))

    print("=" * 88)
    print(" DINO-MSD-Hybrid — Detección y Localización de Anomalías (VisA: 12 categorías, 10,821 imgs)")
    print(" Coautores: Jordan Rivaldo Correa García & Tommy Rodríguez Zavaleta (DECOM/UFOP, 2026)")
    print("=" * 88)

    # 1. Comparación global (MEDIA)
    print("\n1) COMPARACIÓN GLOBAL (PROMEDIO EN 12 CATEGORÍAS DEL BENCHMARK VisA)")
    print(f"{'Modelo':<34} | {'Img AUROC':>10} | {'Px AUROC':>10} | {'AU-PRO':>8} | {'Velocidad (L4)':<16}")
    print("-" * 88)
    speeds = {
        "DINO-MSD-Hybrid (TP2)": "~16.5 ms/img",
        "Dinomaly (CVPR 2025)": "35.6 ms/img (5k)",
        "AnomalyDINO (WACV 2025)": "105.8 ms/img",
        "TP1 CNN (SS-CDA ResNet-34)": "~18.0 ms/img",
        "Baseline Kit (ResNet-18)": "—",
    }
    for r in rows:
        if r["categoria"] == "MEDIA":
            m = r["modelo"]
            print(
                f"{m:<34} | {float(r['img_auroc']):>9.2f}% | "
                f"{float(r['px_auroc']):>9.2f}% | {float(r['au_pro']):>7.2f}% | {speeds.get(m, '—'):<16}"
            )

    # 2. Estudio de Ablación (5 variantes)
    abl = load_ablation_summary()
    if abl:
        print("\n2) ESTUDIO DE ABLACIÓN CAUSAL (5 VARIANTES — LIDERADO POR TOMMY RODRÍGUEZ)")
        print(f"{'Variante':<62} | {'Img':>7} | {'Px':>7} | {'PRO':>7}")
        print("-" * 92)
        for label, img, px, pro in abl:
            print(f"{label:<62} | {img:>6.2f}% | {px:>6.2f}% | {pro:>6.2f}%")

    # 3. Detalle por categoría
    print("\n3) DETALLE POR CATEGORÍA — DINO-MSD-Hybrid (use_attention=False, LocalConvMLP)")
    print(f"{'Categoría':<16} | {'Img AUROC':>10} | {'Px AUROC':>10} | {'AU-PRO':>8}")
    print("-" * 54)
    for r in rows:
        if r["modelo"] == "DINO-MSD-Hybrid (TP2)":
            tag = ">>> MEDIA <<<" if r["categoria"] == "MEDIA" else r["categoria"]
            if r["categoria"] == "MEDIA":
                print("-" * 54)
            print(
                f"{tag:<16} | {float(r['img_auroc']):>9.2f}% | "
                f"{float(r['px_auroc']):>9.2f}% | {float(r['au_pro']):>7.2f}%"
            )

    # 4. Arquitectura verificada
    if DINOMSD_JSON.exists():
        data = json.loads(DINOMSD_JSON.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        params = data.get("params", {})
        print("\n4) ARQUITECTURA Y RENDIMIENTO VERIFICADO")
        print(f"  • Backbone congelado              : DINOv2 ViT-B/14-reg ({params.get('backbone_dinov2_b14_reg', 0):,} params)")
        print(f"  • Decodificador final (Hybrid)    : LocalConvMLP, use_attention=False ({params.get('no_attn_trainable', 0):,} params)")
        print(f"  • Variante ablación (Attn Lineal) : use_attention=True ({params.get('dino_msd_trainable', 0):,} params -> 96.51% Img AUROC)")
        print(f"  • Hardware / velocidad            : {data.get('gpu', 'NVIDIA L4')} (~16.5 ms/img; ~6.4x vs AnomalyDINO, ~2.2x vs Dinomaly)")
        print(f"  • Dinomaly baseline               : entrenado 5,000 iteraciones unificadas (checkpoint intermedio oficial)")
        print(f"  • Resolución / protocolo          : {cfg.get('img_size', 448)}x{cfg.get('img_size', 448)} px | {cfg.get('steps', 650)} pasos | seed={cfg.get('seed', 42)}")

    print("\nTip: Abre 'jordan-correa_tommy-rodriguez.ipynb' para ver el notebook completo con los 6 gráficos.\n")


if __name__ == "__main__":
    main()
