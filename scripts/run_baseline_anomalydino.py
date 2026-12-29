"""run_baseline_anomalydino.py — Executa o baseline oficial AnomalyDINO (WACV 2025) no protocolo do kit."""
import json
import os
import subprocess
import time

os.makedirs("/content/outputs/anomalydino", exist_ok=True)
repo_dir = "/content/baselines/AnomalyDINO"

import faiss, torch
has_faiss_gpu = faiss.get_num_gpus() > 0
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
git_diff = subprocess.check_output(["git", "diff"], cwd=repo_dir, text=True)

cmd = [
    "python3", "run_anomalydino.py",
    "--dataset", "VisA",
    "--model_name", "dinov2_vits14",
    "--resolution", "448",
    "--preprocess", "informed",
    "--shots", "-1",
    "--num_seeds", "1",
    "--no-save_examples",
    "--eval_clf",
    "--no-eval_segm",
    "--data_root", "/content/visa_mvtec_kit",
    "--tag", "tp2_kit",
]
if not has_faiss_gpu:
    cmd.append("--faiss_on_cpu")

cmd_str = " ".join(cmd)
print(f"Running AnomalyDINO (commit {commit}) on {gpu_name} (faiss_gpu={has_faiss_gpu}):")
print("CMD:", cmd_str)

t0 = time.time()
log_path = "/content/outputs/anomalydino/run_anomalydino.log"
with open(log_path, "w") as lf:
    p = subprocess.Popen(cmd, cwd=repo_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("Shot =", "Finished", "Evaluate", "Object", "AUROC", "Loading", "Warning", "Error", "Traceback")):
            print(line, end="", flush=True)
    ret = p.wait()
elapsed = time.time() - t0
print(f"\nAnomalyDINO finished with code={ret} in {elapsed:.1f}s ({elapsed/60:.2f} min)")
if ret != 0:
    print(open(log_path).read()[-4000:])
    raise RuntimeError(f"AnomalyDINO failed with code {ret}")

results_dir = os.path.join(repo_dir, "results_VisA/dinov2_vits14_448/-1-shot_preprocess=informed_tp2_kit")
eval_cmd = [
    "python3", "/content/eval_anomalydino_kit.py",
    "--raiz", "/content/dados",
    "--symlinks_dir", "/content/visa_mvtec_kit",
    "--results_dir", results_dir,
    "--out_dir", "/content/outputs/anomalydino",
    "--seed", "0",
]
print("\n>>> Evaluating AnomalyDINO with official tp1_utils...")
subprocess.run(eval_cmd, check=True)

with open("/content/outputs/anomalydino/anomalydino.diff", "w") as f:
    f.write(git_diff)

meta = {
    "method": "AnomalyDINO (WACV 2025)",
    "repo_url": "https://github.com/dammsi/AnomalyDINO",
    "commit_hash": commit,
    "gpu": gpu_name,
    "faiss_gpu": has_faiss_gpu,
    "command": cmd_str,
    "eval_command": " ".join(eval_cmd),
    "elapsed_sec": round(elapsed, 2),
    "notes": "Full-shot (-1) sobre o split train oficial do tp1_utils; preprocess=informed (masking=True, rotation=False no VisA); avaliado com tp1_utils.avaliar_categoria.",
}
with open("/content/outputs/anomalydino/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("AnomalyDINO metadata and kit artifacts saved successfully!")
