"""
eval_anomalydino_kit.py
Lê os escores e mapas de distância de patches gerados pelo código oficial do AnomalyDINO,
realinha-os na ORDEM EXATA de tp1_utils.AnomalyDataset(..., split='test'), salva
anomalydino_<cat>_scores.npy e anomalydino_<cat>_maps.npy, e avalia oficialmente via tp1_utils.
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", type=str, required=True)
    parser.add_argument("--symlinks_dir", type=str, required=True)
    parser.add_argument("--results_dir", type=str, required=True, help="Diretório results_VisA/... gerado pelo AnomalyDINO")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, args.raiz)
    import tp1_utils as U

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.symlinks_dir, "test_manifest.json")) as f:
        manifest = json.load(f)

    # Lê measurements_seed={seed}.csv produzido pelo AnomalyDINO
    scores_by_cat = {}
    times_by_cat = {}
    meas_csv = os.path.join(args.results_dir, f"measurements_seed={args.seed}.csv")
    with open(meas_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = row["Object"]
            sample = row["Sample"]  # ex: "bad/0000_001.JPG" ou "good/0100_0001.JPG"
            scores_by_cat.setdefault(cat, {})[sample] = float(row["Anomaly_Score"])
            times_by_cat.setdefault(cat, []).append((float(row["MemoryBank_Time"]), float(row["Inference_Time"])))

    amaps_root = os.path.join(args.results_dir, f"anomaly_maps/seed={args.seed}")

    resultados = {}
    summary_times = {}
    for cat in U.CATEGORIAS["visa"]:
        ds = U.AnomalyDataset(args.raiz, "visa", cat, split="test", transform=U.transformacao_padrao(256))
        cat_man = manifest[cat]
        assert len(ds) == len(cat_man), f"Tamanho divergente em {cat}: {len(ds)} vs {len(cat_man)}"

        n = len(ds)
        rotulos = np.zeros(n, dtype=np.int64)
        mascaras = np.zeros((n, U.EVAL_SIZE, U.EVAL_SIZE), dtype=np.uint8)
        escores = np.zeros(n, dtype=np.float64)
        raw_maps = np.zeros((n, U.EVAL_SIZE, U.EVAL_SIZE), dtype=np.float32)

        for i, entry in enumerate(cat_man):
            assert entry["idx"] == i
            a = ds.amostras[i]
            assert int(a.rotulo) == entry["label"]
            rotulos[i] = int(a.rotulo)
            mascaras[i] = U.carregar_mascara(a.mascara, U.EVAL_SIZE)

            rel_key = entry["rel_key"]
            assert rel_key in scores_by_cat[cat], f"Chave ausente: {cat} {rel_key}"
            escores[i] = scores_by_cat[cat][rel_key]

            npy_path = os.path.join(amaps_root, cat, "test", entry["subdir"], entry["stem"] + ".npy")
            assert os.path.exists(npy_path), f"Mapa ausente: {npy_path}"
            d_masked = np.load(npy_path).astype(np.float32)
            # Pós-processamento oficial do AnomalyDINO (src/utils.py: dists2map) na resolução oficial 256x256
            d_resized = cv2.resize(d_masked, (U.EVAL_SIZE, U.EVAL_SIZE), interpolation=cv2.INTER_LINEAR)
            d_smooth = gaussian_filter(d_resized, sigma=4)
            raw_maps[i] = d_smooth

        mapas_eval = U.mapa_para_eval(raw_maps)
        res = U.avaliar_categoria(rotulos, escores, mascaras, mapas_eval)
        resultados[cat] = res

        # Salva artefatos oficiais (float16 para mapas reduzindo tamanho do zip mantendo precisão)
        np.save(os.path.join(args.out_dir, f"anomalydino_{cat}_scores.npy"), escores.astype(np.float32))
        np.save(os.path.join(args.out_dir, f"anomalydino_{cat}_maps.npy"), mapas_eval.astype(np.float16))

        mb_t = times_by_cat[cat][0][0]
        inf_t = float(np.mean([t[1] for t in times_by_cat[cat]]))
        summary_times[cat] = {"memory_bank_sec": round(mb_t, 3), "inference_ms_per_img": round(inf_t * 1000.0, 2)}
        print(f"AnomalyDINO | {cat:12s} | img={res['img_auroc']:6.2f} | px={res['px_auroc']:6.2f} | pro={res['au_pro']:6.2f} | mb={mb_t:.1f}s inf={inf_t*1000:.1f}ms")

    tab = U.avaliar_dataset(resultados, "visa")
    U.salvar_submissao([tab], os.path.join(args.out_dir, "anomalydino_visa.csv"))
    with open(os.path.join(args.out_dir, "anomalydino_results.json"), "w") as f:
        json.dump({"resultados": resultados, "tempos": summary_times}, f, indent=2)


if __name__ == "__main__":
    main()
