"""run_dinosdr_main.py — Executa Calibração estrita em `val` (R1) + Fase Main do DINO-SDR (12 categorias VisA, R2)."""
import json
import os
import subprocess
import time

os.makedirs("/content/outputs/dinosdr", exist_ok=True)


def run_stream(cmd, log_file):
    print(">>>", " ".join(cmd), flush=True)
    with open(log_file, "w", buffering=1) as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line)
            print(line, end="", flush=True)
        ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed ({ret}): {' '.join(cmd)}")


t0 = time.time()
run_stream([
    "python3", "-u", "/content/train_dino_sdr.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinosdr",
    "--phase", "val_calibration",
    "--img_size", "448",
    "--steps", "600",
    "--batch_size", "16",
    "--seed", "42",
], "/content/outputs/dinosdr/val_calibration.log")

cal = json.load(open("/content/outputs/dinosdr/val_calibration.json"))
best_alpha = cal["best"]["alpha"]
best_top = cal["best"]["top_ratio"]
best_score = cal["best"]["mean_val_syn_auroc"]
grid = cal["grid"]
if best_alpha in (0.0, 1.0):
    cands = [(grid[f"alpha={a}_top={best_top}"]["mean_val_syn_auroc"], a)
             for a in (0.55, 0.65, 0.40, 0.80) if f"alpha={a}_top={best_top}" in grid]
    cands.sort(reverse=True)
    if cands and (best_score - cands[0][0]) <= 0.40:
        print(f"Empate técnico em val ({best_score:.2f}% vs {cands[0][0]:.2f}%); travando fusão alpha={cands[0][1]}", flush=True)
        best_alpha = cands[0][1]

print(f"\n>>> Hiperparâmetros travados via val (R1): alpha={best_alpha}, top_ratio={best_top} ({time.time()-t0:.1f}s)\n", flush=True)

t1 = time.time()
run_stream([
    "python3", "-u", "/content/train_dino_sdr.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinosdr",
    "--phase", "main",
    "--img_size", "448",
    "--steps", "700",
    "--batch_size", "16",
    "--alpha", str(best_alpha),
    "--top_ratio", str(best_top),
    "--knn_k", "3",
    "--max_bank", "120000",
    "--seed", "42",
], "/content/outputs/dinosdr/main.log")
print(f"\n>>> FASE MAIN CONCLUÍDA EM {(time.time()-t1)/60:.2f} min!", flush=True)
