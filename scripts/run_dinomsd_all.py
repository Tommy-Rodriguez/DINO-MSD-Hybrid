"""run_dinomsd_all.py — Executa DINO-MSD (Fase Main 12 categorias + Fase Ablations 12 categorias) com streaming."""
import os, subprocess, time

os.makedirs("/content/outputs/dinomsd", exist_ok=True)


def run_stream(cmd, log_file):
    print(">>>", " ".join(cmd), flush=True)
    with open(log_file, "w", buffering=1) as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line)
            print(line, end="", flush=True)
        ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"Failed ({ret}): {' '.join(cmd)}")


t0 = time.time()
run_stream([
    "python3", "-u", "/content/train_dino_msd.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinomsd",
    "--phase", "main",
    "--img_size", "448",
    "--steps", "650",
    "--batch_size", "16",
    "--top_ratio", "0.01",
    "--seed", "42",
], "/content/outputs/dinomsd/main.log")
print(f"\n>>> FASE MAIN CONCLUÍDA EM {(time.time()-t0)/60:.2f} min!\n", flush=True)

t1 = time.time()
run_stream([
    "python3", "-u", "/content/train_dino_msd.py",
    "--raiz", "/content/dados",
    "--out_dir", "/content/outputs/dinomsd",
    "--phase", "ablations",
    "--img_size", "448",
    "--steps", "650",
    "--batch_size", "16",
    "--top_ratio", "0.01",
    "--seed", "42",
], "/content/outputs/dinomsd/ablations.log")
print(f"\n>>> FASE ABLATIONS CONCLUÍDA EM {(time.time()-t1)/60:.2f} min!\n", flush=True)
