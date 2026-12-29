"""run_baseline_dinomaly.py — Executa o baseline oficial Dinomaly (CVPR 2025) do zero no protocolo do kit."""
import json
import os
import subprocess
import time
import torch

os.makedirs("/content/outputs/dinomaly", exist_ok=True)
repo_dir = "/content/baselines/Dinomaly"
subprocess.run("pkill -9 -f dinomaly_visa_uni.py || true; rm -rf /content/outputs/dinomaly/saved_results /content/outputs/dinomaly/raw_exports", shell=True)
time.sleep(2)
subprocess.run(["git", "checkout", "--", "."], cwd=repo_dir, check=True)
subprocess.run(["git", "apply", "/content/dinomaly_tp2.patch"], cwd=repo_dir, check=True)

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
git_diff = subprocess.check_output(["git", "diff"], cwd=repo_dir, text=True)

cmd = [
    "python3", "-u", "dinomaly_visa_uni.py",
    "--data_path", "/content/visa_mvtec_kit",
    "--save_dir", "/content/outputs/dinomaly/saved_results",
    "--save_name", "dinomaly_visa_uni_tp2_kit",
    "--device", "cuda:0",
    "--total_iters", "5000",
    "--cache_encoder",
    "--export_dir", "/content/outputs/dinomaly/raw_exports",
]
cmd_str = " ".join(cmd)
print(f"Running Dinomaly (commit {commit}) on {gpu_name}:")
print("CMD:", cmd_str)

t0 = time.time()
log_path = "/content/outputs/dinomaly/run_dinomaly.log"
with open(log_path, "w") as lf:
    p = subprocess.Popen(cmd, cwd=repo_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("iter [", "Cached", "Pre-extracting", "Training finished", "Exported", "device=", "train image", "Error", "Traceback")):
            print(line, end="", flush=True)
    ret = p.wait()
elapsed = time.time() - t0
print(f"\nDinomaly finished with code={ret} in {elapsed:.1f}s ({elapsed/60:.2f} min)")
if ret != 0:
    print(open(log_path).read()[-4000:])
    raise RuntimeError(f"Dinomaly failed with code {ret}")

eval_cmd = [
    "python3", "/content/eval_dinomaly_kit.py",
    "--raiz", "/content/dados",
    "--symlinks_dir", "/content/visa_mvtec_kit",
    "--raw_dir", "/content/outputs/dinomaly/raw_exports",
    "--out_dir", "/content/outputs/dinomaly",
    "--image_size", "448",
    "--crop_size", "392",
]
print("\n>>> Evaluating Dinomaly with official tp1_utils (com reposicionamento de recorte 448->392)...")
subprocess.run(eval_cmd, check=True)

with open("/content/outputs/dinomaly/dinomaly.diff", "w") as f:
    f.write(git_diff)

meta = {
    "method": "Dinomaly (CVPR 2025, Unified Multi-Class)",
    "repo_url": "https://github.com/guojiajeremy/Dinomaly",
    "commit_hash": commit,
    "gpu": gpu_name,
    "command": cmd_str,
    "eval_command": " ".join(eval_cmd),
    "elapsed_sec": round(elapsed, 2),
    "notes": "Treinado do zero (sem checkpoints pré-treinados em anomalias; apenas DINOv2 ViT-B/14-reg LVD-142M) por 5.000 iterações unificadas (checkpoint oficial intermediário de dinomaly_visa_uni.py, ~10.3 épocas completas, TF32+FP32 com eps=1e-6 recomendado pelo README dos autores e cache algébrico exato do encoder congelado) no split train oficial do tp1_utils. Resolução oficial 448 com recorte central 392, reposicionado via U.mapa_para_eval(..., tamanho_entrada=448, recorte=392). Teste avaliado uma única vez ao final (R2).",
}
with open("/content/outputs/dinomaly/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Dinomaly metadata and kit artifacts saved successfully!")
