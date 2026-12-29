"""finish_dinomaly_eval.py — Executa eval_dinomaly_kit.py exibindo stdout/stderr completo e grava metadata.json."""
import json
import os
import subprocess
import torch

eval_cmd = [
    "python3", "/content/eval_dinomaly_kit.py",
    "--raiz", "/content/dados",
    "--symlinks_dir", "/content/visa_mvtec_kit",
    "--raw_dir", "/content/outputs/dinomaly/raw_exports",
    "--out_dir", "/content/outputs/dinomaly",
    "--image_size", "448",
    "--crop_size", "392",
]
r = subprocess.run(eval_cmd, text=True, capture_output=True)
print("STDOUT:\n", r.stdout)
print("STDERR:\n", r.stderr)
if r.returncode != 0:
    # Inspeciona primeiras entradas de paths.json para diagnóstico rápido
    with open("/content/outputs/dinomaly/raw_exports/dinomaly_candle_paths.json") as f:
        print("Sample paths:", json.load(f)[:5])
    raise RuntimeError(f"eval_dinomaly_kit failed: {r.returncode}")

repo_dir = "/content/baselines/Dinomaly"
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
git_diff = subprocess.check_output(["git", "diff"], cwd=repo_dir, text=True)
with open("/content/outputs/dinomaly/dinomaly.diff", "w") as f:
    f.write(git_diff)

meta = {
    "method": "Dinomaly (CVPR 2025, Unified Multi-Class)",
    "repo_url": "https://github.com/guojiajeremy/Dinomaly",
    "commit_hash": commit,
    "gpu": gpu_name,
    "command": "python3 -u dinomaly_visa_uni.py --data_path /content/visa_mvtec_kit --save_dir /content/outputs/dinomaly/saved_results --save_name dinomaly_visa_uni_tp2_kit --device cuda:0 --total_iters 5000 --export_dir /content/outputs/dinomaly/raw_exports",
    "eval_command": " ".join(eval_cmd),
    "elapsed_sec": 2357.6,
    "train_sec": 2296.8,
    "notes": "Treinado do zero (sem checkpoints pré-treinados em anomalias; apenas DINOv2 ViT-B/14-reg LVD-142M) por 5.000 iterações unificadas (~10.3 épocas completas) com precisão mista bf16 no split train oficial do tp1_utils. Resolução oficial 448 com recorte central 392, reposicionado via U.mapa_para_eval(..., tamanho_entrada=448, recorte=392). Teste avaliado uma única vez ao final (R2).",
}
with open("/content/outputs/dinomaly/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Dinomaly evaluation & metadata OK!")
