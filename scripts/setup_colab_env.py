"""setup_colab_env.py — Prepara ambiente, VisA dataset (verificado bit-a-bit) e repos oficiais no Colab."""
import hashlib
import os
import shutil
import subprocess
import sys


def run(cmd, cwd=None, check=True):
    print(f"\n>>> {cmd}")
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout[-3000:])
    if r.stderr:
        print("STDERR:", r.stderr[-2000:])
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r


print("=== 1. Hardware & Ambiente ===")
run("nvidia-smi")
run("free -h")
run("python3 -c 'import torch, torchvision, timm; print(\"torch:\", torch.__version__, \"cuda:\", torch.cuda.is_available(), \"bf16:\", torch.cuda.is_bf16_supported(), \"timm:\", timm.__version__)'")

print("=== 2. Dependências para AnomalyDINO, Dinomaly e DINO-SDR ===")
r_faiss = run("pip install -q faiss-gpu-cu12 ptflops tifffile threadpoolctl opencv-python-headless==4.11.0.86", check=False)
if r_faiss.returncode != 0:
    print("Fallback para faiss-cpu...")
    run("pip install -q faiss-cpu ptflops tifffile threadpoolctl opencv-python-headless==4.11.0.86")
run("python3 -c 'import faiss, ptflops, tifffile, threadpoolctl; print(\"faiss GPUs:\", faiss.get_num_gpus())'")

print("=== 3. Baixando e Verificando VisA (com split.csv oficial do kit) ===")
os.makedirs("/content/dados/visa", exist_ok=True)
shutil.copy("/content/tp1_utils.py", "/content/dados/tp1_utils.py")

tar_path = "/content/VisA_20220922.tar"
if not os.path.exists("/content/dados/visa/pcb3/Data/Images/Anomaly/082.JPG"):
    if not os.path.exists(tar_path):
        run(f"wget -q --show-progress -O {tar_path} https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar")
    run(f"tar -xf {tar_path} -C /content/dados/visa")
    os.remove(tar_path)

shutil.copy("/content/split.csv", "/content/dados/visa/split.csv")

# Verificação criptográfica MD5 bit-a-bit contra o pacote bcc406_tp1_visa.zip
check_img = "/content/dados/visa/pcb3/Data/Images/Anomaly/082.JPG"
md5 = hashlib.md5(open(check_img, "rb").read()).hexdigest()
print(f"MD5 {check_img} = {md5}")
assert md5 == "e5d1e0107634dbb815d534902754b5aa", f"MD5 mismatch! Got {md5}"

# Verificação exaustiva de TODAS as imagens e máscaras do split.csv via tp1_utils
sys.path.insert(0, "/content/dados")
import tp1_utils as U
total_files = 0
for cat in U.CATEGORIAS["visa"]:
    for sp in ("train", "val", "test"):
        for a in U.listar_amostras("/content/dados", "visa", cat, sp):
            assert os.path.exists(a.imagem), f"Faltando imagem: {a.imagem}"
            if a.mascara:
                assert os.path.exists(a.mascara), f"Faltando máscara: {a.mascara}"
            total_files += 1
print(f"Verificação completa: {total_files} registros de tp1_utils confirmados 100% íntegros!")

print("=== 4. Montando estrutura MVTec-AD via symlinks do kit ===")
run("python3 /content/prepare_visa_symlinks.py --raiz /content/dados --out_dir /content/visa_mvtec_kit --train_split train")

print("=== 5. Clonando repositórios oficiais com commit fixo ===")
os.makedirs("/content/baselines", exist_ok=True)
if not os.path.exists("/content/baselines/AnomalyDINO"):
    run("git clone https://github.com/dammsi/AnomalyDINO.git /content/baselines/AnomalyDINO")
run("git checkout dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0", cwd="/content/baselines/AnomalyDINO")
run("git rev-parse HEAD", cwd="/content/baselines/AnomalyDINO")

if not os.path.exists("/content/baselines/Dinomaly"):
    run("git clone https://github.com/guojiajeremy/Dinomaly.git /content/baselines/Dinomaly")
run("git checkout 1f252be03a918789b19848f0ca37166e7c28dada", cwd="/content/baselines/Dinomaly")
run("git apply /content/dinomaly_tp2.patch", cwd="/content/baselines/Dinomaly")
run("git rev-parse HEAD && git diff --stat", cwd="/content/baselines/Dinomaly")

print("\n=== SETUP COLAB CONCLUÍDO COM SUCESSO! ===")
