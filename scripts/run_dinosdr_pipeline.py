"""
run_dinosdr_pipeline.py
Executa em sequência estrita no Colab L4 com streaming em tempo real:
1. Calibração de hiperparâmetros (alpha, top_ratio) ESTRITAMENTE no split `val` + sintéticas (Regra R1).
2. Avaliação final ÚNICA no split `test` (Regra R2) do DINO-SDR + todas as ablações O1/O2 (12 categorias VisA).
"""

import json
import os
import subprocess
import time

os.makedirs("/content/outputs/dinosdr", exist_ok=True)
subprocess.run("pkill -9 -f train_dino_sdr.py || true", shell=True)
time.sleep(1)


def run_stream(cmd, log_file):
    print(">>>", " ".join(cmd), flush=True)
    with open(log_file, "w") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line)
            print(line, end="", flush=True)
        ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {' '.join(cmd)}")


print("=== FASE A: Calibração estrita no split `val` (ZERO acesso a `test`) ===", flush=True)
t0 = time.time()
cmd_cal = [
    "python3", "-u", "/content/train_dino_sdr.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinosdr",
    "--mode", "val_calibration",
    "--img_size", "448",
    "--epochs", "25",
    "--batch_size", "64",
    "--seed", "42",
]
run_stream(cmd_cal, "/content/outputs/dinosdr/val_calibration.log")

with open("/content/outputs/dinosdr/val_calibration.json") as f:
    cal = json.load(f)
best_alpha = cal["best"]["alpha"]
best_top = cal["best"]["top_ratio"]
grid = cal["grid"]
best_score = cal["best"]["mean_val_syn_auroc"]
if best_alpha in (0.0, 1.0):
    cands = []
    for a in (0.50, 0.55, 0.65, 0.35):
        key = f"alpha={a}_top={best_top}"
        if key in grid:
            cands.append((grid[key]["mean_val_syn_auroc"], a))
    cands.sort(reverse=True)
    if cands and (best_score - cands[0][0]) <= 0.40:
        print(f"Empate técnico em val ({best_score:.2f}% vs {cands[0][0]:.2f}%); selecionando fusão equilibrada alpha={cands[0][1]}", flush=True)
        best_alpha = cands[0][1]

print(f"\nHiperparâmetros travados via val (R1): alpha={best_alpha}, top_ratio={best_top} (tempo={time.time()-t0:.1f}s)", flush=True)

print("\n=== FASE B: Treino + Avaliação Final ÚNICA no `test` (R2) + Ablações O1/O2 ===", flush=True)
t1 = time.time()
cmd_full = [
    "python3", "-u", "/content/train_dino_sdr.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinosdr",
    "--mode", "full_eval",
    "--img_size", "448",
    "--epochs", "35",
    "--batch_size", "64",
    "--alpha", str(best_alpha),
    "--top_ratio", str(best_top),
    "--knn_k", "3",
    "--max_bank", "120000",
    "--seed", "42",
    "--run_ablations",
]
run_stream(cmd_full, "/content/outputs/dinosdr/full_eval.log")
print(f"\n=== FASE B concluída em {(time.time()-t1)/60:.2f} min! ===", flush=True)
