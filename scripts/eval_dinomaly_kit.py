"""
eval_dinomaly_kit.py
Lê os escores, mapas e caminhos salvos pelo código oficial do Dinomaly,
realinha-os na ORDEM EXATA de tp1_utils.AnomalyDataset(..., split='test'),
reposiciona o recorte central (448 -> 392) no quadro completo via U.mapa_para_eval,
salva dinomaly_<cat>_scores.npy e dinomaly_<cat>_maps.npy e avalia oficialmente via tp1_utils.
"""

import argparse
import json
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", type=str, required=True)
    parser.add_argument("--symlinks_dir", type=str, required=True)
    parser.add_argument("--raw_dir", type=str, required=True, help="Diretório --export_dir gerado pelo dinomaly_visa_uni.py")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--crop_size", type=int, default=392)
    args = parser.parse_args()

    sys.path.insert(0, args.raiz)
    import tp1_utils as U

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.symlinks_dir, "test_manifest.json")) as f:
        manifest = json.load(f)

    resultados = {}
    for cat in U.CATEGORIAS["visa"]:
        ds = U.AnomalyDataset(args.raiz, "visa", cat, split="test", transform=U.transformacao_padrao(256))
        cat_man = manifest[cat]
        n = len(ds)

        raw_scores = np.load(os.path.join(args.raw_dir, f"dinomaly_{cat}_raw_scores.npy"))
        raw_maps = np.load(os.path.join(args.raw_dir, f"dinomaly_{cat}_raw_maps.npy")).astype(np.float32)
        with open(os.path.join(args.raw_dir, f"dinomaly_{cat}_paths.json")) as f:
            raw_paths = json.load(f)

        assert len(raw_paths) == n, f"Contagem divergente em {cat}: {len(raw_paths)} vs {n}"

        # Mapeia cada imagem exportada pelo Dinomaly para o índice exato de tp1_utils
        idx_to_pos = {}
        for pos, p in enumerate(raw_paths):
            fname = os.path.basename(p)
            idx = int(fname.split("_")[0])
            idx_to_pos[idx] = pos
        assert len(idx_to_pos) == n, f"Índices duplicados ou ausentes em {cat}"

        order = [idx_to_pos[i] for i in range(n)]
        escores = raw_scores[order].astype(np.float64)
        maps_ordered = raw_maps[order]

        rotulos = np.array([int(a.rotulo) for a in ds.amostras], dtype=np.int64)
        mascaras = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in ds.amostras], axis=0)

        # Reposiciona o recorte central 392x392 dentro de 448x448 -> 256x256 (função oficial do kit)
        mapas_eval = U.mapa_para_eval(maps_ordered, tamanho_entrada=args.image_size, recorte=args.crop_size)
        res = U.avaliar_categoria(rotulos, escores, mascaras, mapas_eval)
        resultados[cat] = res

        np.save(os.path.join(args.out_dir, f"dinomaly_{cat}_scores.npy"), escores.astype(np.float32))
        np.save(os.path.join(args.out_dir, f"dinomaly_{cat}_maps.npy"), mapas_eval.astype(np.float16))
        print(f"Dinomaly    | {cat:12s} | img={res['img_auroc']:6.2f} | px={res['px_auroc']:6.2f} | pro={res['au_pro']:6.2f}")

    tab = U.avaliar_dataset(resultados, "visa")
    U.salvar_submissao([tab], os.path.join(args.out_dir, "dinomaly_visa.csv"))
    with open(os.path.join(args.out_dir, "dinomaly_results.json"), "w") as f:
        json.dump({"resultados": resultados}, f, indent=2)


if __name__ == "__main__":
    main()
