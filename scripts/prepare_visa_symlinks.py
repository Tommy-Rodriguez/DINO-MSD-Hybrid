"""
prepare_visa_symlinks.py
Monta a estrutura de pastas estilo MVTec-AD (train/good, test/{good,bad}, ground_truth/bad)
via links simbólicos EXCLUSIVAMENTE a partir das divisões oficiais de tp1_utils.listar_amostras.

Garante:
- Protocolo one-class estrito (R1/R2): apenas split 'train' em train/good.
- Rastreabilidade exata da ordem de `tp1_utils.AnomalyDataset(..., split='test')`
  via prefixo numérico `{idx:04d}_` no nome dos links simbólicos e manifesto JSON.
"""

import argparse
import json
import os
import shutil
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", type=str, required=True, help="Diretório RAIZ contendo visa/ e tp1_utils.py")
    parser.add_argument("--out_dir", type=str, required=True, help="Diretório de saída no formato MVTec-AD")
    parser.add_argument("--train_split", type=str, default="train", choices=["train", "train_full"])
    args = parser.parse_args()

    sys.path.insert(0, args.raiz)
    import tp1_utils as U

    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {}
    for cat in U.CATEGORIAS["visa"]:
        tr_samples = U.listar_amostras(args.raiz, "visa", cat, args.train_split)
        va_samples = U.listar_amostras(args.raiz, "visa", cat, "val")
        te_samples = U.listar_amostras(args.raiz, "visa", cat, "test")

        # Verificação de zero vazamento entre splits
        tr_paths = {os.path.abspath(a.imagem) for a in tr_samples}
        te_paths = {os.path.abspath(a.imagem) for a in te_samples}
        assert tr_paths.isdisjoint(te_paths), f"Vazamento detectado em {cat}!"
        if args.train_split == "train":
            va_paths = {os.path.abspath(a.imagem) for a in va_samples}
            assert tr_paths.isdisjoint(va_paths), f"Overlap train/val em {cat}!"

        d_tr = os.path.join(args.out_dir, cat, "train", "good")
        d_te_g = os.path.join(args.out_dir, cat, "test", "good")
        d_te_b = os.path.join(args.out_dir, cat, "test", "bad")
        d_gt_b = os.path.join(args.out_dir, cat, "ground_truth", "bad")
        for d in (d_tr, d_te_g, d_te_b, d_gt_b):
            os.makedirs(d, exist_ok=True)

        for idx, a in enumerate(tr_samples):
            assert a.rotulo == 0, f"Amostra anômala no treino de {cat}!"
            ext = os.path.splitext(a.imagem)[1]
            dst = os.path.join(d_tr, f"{idx:04d}_{os.path.basename(a.imagem)}")
            os.symlink(os.path.abspath(a.imagem), dst)

        cat_manifest = []
        for idx, a in enumerate(te_samples):
            stem = f"{idx:04d}_{os.path.splitext(os.path.basename(a.imagem))[0]}"
            ext = os.path.splitext(a.imagem)[1]
            subdir = "good" if a.rotulo == 0 else "bad"
            dst_img = os.path.join(args.out_dir, cat, "test", subdir, stem + ext)
            os.symlink(os.path.abspath(a.imagem), dst_img)
            dst_mask = None
            if a.rotulo == 1:
                assert a.mascara is not None and os.path.exists(a.mascara), f"Máscara ausente: {a.imagem}"
                dst_mask = os.path.join(d_gt_b, stem + ".png")
                os.symlink(os.path.abspath(a.mascara), dst_mask)
            cat_manifest.append({
                "idx": idx,
                "label": int(a.rotulo),
                "subdir": subdir,
                "stem": stem,
                "rel_key": f"{subdir}/{stem}{ext}",
                "orig_image": os.path.abspath(a.imagem),
                "orig_mask": os.path.abspath(a.mascara) if a.mascara else None,
            })

        manifest[cat] = cat_manifest
        n_good = sum(1 for x in te_samples if x.rotulo == 0)
        n_bad = sum(1 for x in te_samples if x.rotulo == 1)
        print(f"[OK] {cat:12s}: train={len(tr_samples):4d}, val={len(va_samples):3d}, test={len(te_samples):3d} (good={n_good}, bad={n_bad})")

    with open(os.path.join(args.out_dir, "test_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Estrutura MVTec-AD gerada com sucesso em {args.out_dir}")


if __name__ == "__main__":
    main()
