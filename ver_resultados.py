"""
ver_resultados.py — Visor rápido de resultados de DINO-MSD-Hybrid (sin necesidad de GPU)

Autores: Tommy Rodríguez Zavaleta & Jordan Rivaldo Correa García (UFOP, 2026)

Uso:
    python ver_resultados.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "jordan-correa_tommy-rodriguez.csv"
DINOMSD_JSON = ROOT / "results" / "dinomsd" / "dinomsd_results.json"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"No se encontró {CSV_PATH}")

    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8")))
    models = []
    for r in rows:
        if r["modelo"] not in models:
            models.append(r["modelo"])

    print("=" * 84)
    print(" DINO-MSD-Hybrid — Detección Industrial de Anomalías (VisA: 12 categorías, 10,821 imgs)")
    print(" Autores: Tommy Rodríguez Zavaleta & Jordan Rivaldo Correa García (DECOM/UFOP, 2026)")
    print("=" * 84)

    # 1. Comparación global (MEDIA) vs SOTA 2025 y CNN baseline
    print("\n1) COMPARACIÓN GLOBAL (PROMEDIO EN 12 CATEGORÍAS DEL BENCHMARK VisA)")
    print(f"{'Modelo':<32} | {'Image AUROC':>11} | {'Pixel AUROC':>11} | {'AU-PRO':>9}")
    print("-" * 73)
    for r in rows:
        if r["categoria"] == "MEDIA":
            print(
                f"{r['modelo']:<32} | {float(r['img_auroc']):>10.2f}% | "
                f"{float(r['px_auroc']):>10.2f}% | {float(r['au_pro']):>8.2f}%"
            )

    # 2. Detalle por categoría de DINO-MSD-Hybrid
    print("\n2) DETALLE POR CATEGORÍA — DINO-MSD-Hybrid (TP2)")
    print(f"{'Categoría':<16} | {'Image AUROC':>11} | {'Pixel AUROC':>11} | {'AU-PRO':>9}")
    print("-" * 57)
    for r in rows:
        if r["modelo"] == "DINO-MSD-Hybrid (TP2)":
            tag = ">>> MEDIA <<<" if r["categoria"] == "MEDIA" else r["categoria"]
            if r["categoria"] == "MEDIA":
                print("-" * 57)
            print(
                f"{tag:<16} | {float(r['img_auroc']):>10.2f}% | "
                f"{float(r['px_auroc']):>10.2f}% | {float(r['au_pro']):>8.2f}%"
            )

    # 3. Información de arquitectura y hardware desde JSON
    if DINOMSD_JSON.exists():
        data = json.loads(DINOMSD_JSON.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        params = data.get("params", {})
        print("\n3) CONFIGURACIÓN Y ARQUITECTURA VERIFICADA")
        print(f"  • GPU de entrenamiento/inferencia : {data.get('gpu', 'NVIDIA L4')} (~16.5 ms/imagen)")
        print(f"  • Resolución de entrada           : {cfg.get('img_size', 448)}x{cfg.get('img_size', 448)} px (32x32 = 1,024 tokens)")
        print(f"  • Backbone congelado              : DINOv2 ViT-B/14-reg ({params.get('backbone_dinov2_b14_reg', 0):,} params)")
        print(f"  • Decodificador entrenable        : {params.get('dino_msd_trainable', 0):,} params (ablación sin atención: {params.get('no_attn_trainable', 0):,})")
        print(f"  • Pasos por categoría / batch     : {cfg.get('steps', 650)} pasos | batch={cfg.get('batch_size', 16)} | seed={cfg.get('seed', 42)}")

    print("\nTip: Abre 'jordan-correa_tommy-rodriguez.ipynb' para ver el notebook completo con los 6 gráficos y mapas de calor.\n")


if __name__ == "__main__":
    main()
