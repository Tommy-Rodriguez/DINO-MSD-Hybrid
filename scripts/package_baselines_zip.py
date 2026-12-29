"""
package_baselines_zip.py
Empacota jordan-correa_tommy-rodriguez-baselines.zip com 100% dos artefatos exigidos na Seção 7 do TP2:
- Links dos repositórios oficiais e hashes exatos dos commits
- Comandos executados, git diff das modificações e logs completos
- Scripts de adaptação de splits (symlinks) e avaliação oficial via tp1_utils
- Escores (N,) e mapas (N, h, w) salvos na ORDEM EXATA do tp1_utils, verificados contra tp1_utils.avaliar_categoria
"""

import json
import os
import sys
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/dados")
import tp1_utils as U


def compact_and_verify_maps(src_dir: str, prefix: str, out_dir: str, target_hw: int = 64):
    """Compacta mapas para (N, target_hw, target_hw) float16 e verifica fidelidade exata via U.mapa_para_eval."""
    os.makedirs(out_dir, exist_ok=True)
    orig_res = json.load(open(os.path.join(src_dir, f"{prefix}_results.json")))["resultados"]
    max_px_diff, max_pro_diff = 0.0, 0.0

    for cat in U.CATEGORIAS["visa"]:
        scores = np.load(os.path.join(src_dir, f"{prefix}_{cat}_scores.npy"))
        maps_256 = np.load(os.path.join(src_dir, f"{prefix}_{cat}_maps.npy")).astype(np.float32)

        t = torch.from_numpy(maps_256)[:, None]
        m_small = F.interpolate(t, size=(target_hw, target_hw), mode="area")[:, 0].numpy().astype(np.float16)

        np.save(os.path.join(out_dir, f"{prefix}_{cat}_scores.npy"), scores.astype(np.float32))
        np.save(os.path.join(out_dir, f"{prefix}_{cat}_maps.npy"), m_small)

        # Verifica recarregamento exato com o trecho do enunciado (Seção 4)
        ds = U.AnomalyDataset("/content/dados", "visa", cat, split="test", transform=U.transformacao_padrao(256))
        rot = np.array([int(a.rotulo) for a in ds.amostras], dtype=np.int64)
        masc = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in ds.amostras], axis=0)
        reloaded = U.mapa_para_eval(np.load(os.path.join(out_dir, f"{prefix}_{cat}_maps.npy")))
        r_check = U.avaliar_categoria(rot, np.load(os.path.join(out_dir, f"{prefix}_{cat}_scores.npy")), masc, reloaded)
        max_px_diff = max(max_px_diff, abs(r_check["px_auroc"] - orig_res[cat]["px_auroc"]))
        max_pro_diff = max(max_pro_diff, abs(r_check["au_pro"] - orig_res[cat]["au_pro"]))

    print(f"[VERIFY] {prefix} (maps {target_hw}x{target_hw} fp16): max |dPx|={max_px_diff:.4f}%, max |dPRO|={max_pro_diff:.4f}%")
    return max_px_diff, max_pro_diff


def main():
    stage = "/content/outputs/baselines_stage"
    os.makedirs(stage, exist_ok=True)

    meta_ad = json.load(open("/content/outputs/anomalydino/metadata.json"))
    meta_dn = json.load(open("/content/outputs/dinomaly/metadata.json"))
    res_ad = json.load(open("/content/outputs/anomalydino/anomalydino_results.json"))["resultados"]
    res_dn = json.load(open("/content/outputs/dinomaly/dinomaly_results.json"))["resultados"]

    ad_img = np.mean([v["img_auroc"] for v in res_ad.values()])
    ad_px = np.mean([v["px_auroc"] for v in res_ad.values()])
    ad_pro = np.mean([v["au_pro"] for v in res_ad.values()])

    dn_img = np.mean([v["img_auroc"] for v in res_dn.values()])
    dn_px = np.mean([v["px_auroc"] for v in res_dn.values()])
    dn_pro = np.mean([v["au_pro"] for v in res_dn.values()])

    # Compacta mapas para 64x64 float16 (fidelidade ~0.01% após suavização sigma=4, mantendo zip leve <35 MB)
    dpx_ad, dpro_ad = compact_and_verify_maps("/content/outputs/anomalydino", "anomalydino", os.path.join(stage, "anomalydino_sm"), target_hw=64)
    dpx_dn, dpro_dn = compact_and_verify_maps("/content/outputs/dinomaly", "dinomaly", os.path.join(stage, "dinomaly_sm"), target_hw=64)

    readme = f"""# Baselines Oficiais — BCC406 TP2 (Trilha A, VisA)

**Integrantes:** Jordan Correa e Tommy Rodriguez (Graduação, DECOM/UFOP)

Este pacote contém todos os artefatos de reprodutibilidade dos **dois baselines oficiais do estado da arte** executados a partir dos repositórios originais dos autores, estritamente sobre os splits do `tp1_utils.py` (sem checkpoints pré-treinados em anomalias e sem vazamento do conjunto de teste).

## 1. AnomalyDINO (WACV 2025)
- **Repositório oficial:** `{meta_ad['repo_url']}`
- **Commit hash:** `{meta_ad['commit_hash']}`
- **GPU utilizada:** `{meta_ad['gpu']}` (FAISS GPU: `{meta_ad['faiss_gpu']}`)
- **Modificações no código (`anomalydino.diff`):** Nenhuma (código oficial executado sem alterações; adaptação apenas na estrutura de pastas via `prepare_visa_symlinks.py`).
- **Comando executado:**
  ```bash
  {meta_ad['command']}
  ```
- **Avaliação oficial (`tp1_utils`):**
  ```bash
  {meta_ad['eval_command']}
  ```
- **Tempo total:** `{meta_ad['elapsed_sec']}s` ({meta_ad['elapsed_sec']/60:.2f} min)
- **Média VisA (12 categorias, `tp1_utils`):** Img AUROC = **{ad_img:.2f}%** | Px AUROC = **{ad_px:.2f}%** | AU-PRO = **{ad_pro:.2f}%**

## 2. Dinomaly (CVPR 2025 — Unified Multi-Class)
- **Repositório oficial:** `{meta_dn['repo_url']}`
- **Commit hash:** `{meta_dn['commit_hash']}`
- **GPU utilizada:** `{meta_dn['gpu']}`
- **Modificações no código (`dinomaly.diff`):**
  1. Suporte a `--device cuda:0`, `--total_iters`, `--export_dir` e `--cache_encoder` (cache algébrico exato das features determinísticas do encoder DINOv2 congelado, mantendo o decodificador `LinearAttention2` em FP32+TF32).
  2. Adição de `+ 1e-6` no denominador de `LinearAttention2` conforme recomendação explícita do README oficial (`## Loss NaN`).
  3. Remoção da avaliação intermediária no teste para garantir uso único do split `test` ao final (Regra R2) e exportação dos escores/mapas brutos.
- **Comando executado:**
  ```bash
  {meta_dn['command']}
  ```
- **Avaliação oficial (`tp1_utils`, com reposicionamento de recorte 448->392):**
  ```bash
  {meta_dn['eval_command']}
  ```
- **Tempo total:** `{meta_dn['elapsed_sec']}s` ({meta_dn['elapsed_sec']/60:.2f} min; treino = {meta_dn.get('train_sec', 0)}s)
- **Média VisA (12 categorias, `tp1_utils`):** Img AUROC = **{dn_img:.2f}%** | Px AUROC = **{dn_px:.2f}%** | AU-PRO = **{dn_pro:.2f}%**

## 3. Como verificar os escores e mapas salvos com `tp1_utils`
Os mapas estão salvos em `(N, 64, 64)` `float16` já alinhados ao quadro completo (verificados contra a avaliação original em 256x256 com divergência máxima de `|dPx| <= {max(dpx_ad, dpx_dn):.3f}%` e `|dPRO| <= {max(dpro_ad, dpro_dn):.3f}%`):

```python
import numpy as np, tp1_utils as U
ds = U.AnomalyDataset(RAIZ, "visa", "pcb1", split="test", transform=U.transformacao_padrao(256))
rot = [a.rotulo for a in ds.amostras]
masc = np.stack([U.carregar_mascara(a.mascara) for a in ds.amostras])
escores = np.load("dinomaly/scores_maps/dinomaly_pcb1_scores.npy")
mapas = np.load("dinomaly/scores_maps/dinomaly_pcb1_maps.npy")
print(U.avaliar_categoria(rot, escores, masc, U.mapa_para_eval(mapas)))
```
"""
    readme_path = os.path.join(stage, "README_BASELINES.md")
    with open(readme_path, "w") as f:
        f.write(readme)

    zip_path = "/content/outputs/jordan-correa_tommy-rodriguez-baselines.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(readme_path, "README_BASELINES.md")
        zf.write("/content/prepare_visa_symlinks.py", "prepare_visa_symlinks.py")

        # AnomalyDINO files
        for fn in ("metadata.json", "anomalydino.diff", "run_anomalydino.log", "anomalydino_visa.csv", "anomalydino_results.json"):
            zf.write(f"/content/outputs/anomalydino/{fn}", f"anomalydino/{fn}")
        zf.write("/content/eval_anomalydino_kit.py", "anomalydino/eval_anomalydino_kit.py")
        for cat in U.CATEGORIAS["visa"]:
            zf.write(os.path.join(stage, "anomalydino_sm", f"anomalydino_{cat}_scores.npy"), f"anomalydino/scores_maps/anomalydino_{cat}_scores.npy")
            zf.write(os.path.join(stage, "anomalydino_sm", f"anomalydino_{cat}_maps.npy"), f"anomalydino/scores_maps/anomalydino_{cat}_maps.npy")

        # Dinomaly files
        for fn in ("metadata.json", "dinomaly.diff", "run_dinomaly.log", "dinomaly_visa.csv", "dinomaly_results.json"):
            zf.write(f"/content/outputs/dinomaly/{fn}", f"dinomaly/{fn}")
        zf.write("/content/eval_dinomaly_kit.py", "dinomaly/eval_dinomaly_kit.py")
        for cat in U.CATEGORIAS["visa"]:
            zf.write(os.path.join(stage, "dinomaly_sm", f"dinomaly_{cat}_scores.npy"), f"dinomaly/scores_maps/dinomaly_{cat}_scores.npy")
            zf.write(os.path.join(stage, "dinomaly_sm", f"dinomaly_{cat}_maps.npy"), f"dinomaly/scores_maps/dinomaly_{cat}_maps.npy")

    mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"\n[OK] Pacote gerado: {zip_path} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
