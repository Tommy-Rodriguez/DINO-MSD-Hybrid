"""profile_dinosdr.py — Mede tempo exato de cada etapa do DINO-SDR em 1 categoria (candle)."""
import os, sys, time, subprocess
subprocess.run("pkill -9 -f train_dino_sdr.py || true", shell=True)
time.sleep(1)
sys.path.insert(0, "/content/dados")
sys.path.insert(0, "/content")
import torch, numpy as np
import tp1_utils as U
import train_dino_sdr as M

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
device = "cuda"

t = time.time()
ext = M.DINOv2MultiScaleExtractor(img_size=448).to(device)
print(f"[T] Load DINOv2: {time.time()-t:.2f}s", flush=True)

tr_am = U.listar_amostras("/content/dados", "visa", "candle", "train")
va_am = U.listar_amostras("/content/dados", "visa", "candle", "val")

t = time.time()
tr_f = M.extract_split_features(ext, tr_am, 448, device, make_synthetic=True, seed=42)
print(f"[T] Extract train+syn ({len(tr_am)} imgs): {time.time()-t:.2f}s", flush=True)

t = time.time()
va_f = M.extract_split_features(ext, va_am, 448, device, make_synthetic=True, seed=777)
print(f"[T] Extract val+syn ({len(va_am)} imgs): {time.time()-t:.2f}s", flush=True)

t = time.time()
model, info = M.train_category_model(tr_f, va_f, ext.embed_dim, ext.embed_dim, ext.grid_size, device, epochs=5, batch_size=32, seed=42)
print(f"[T] Train 5 epochs: {time.time()-t:.2f}s (=> 45 ep ~ {9*(time.time()-t):.1f}s)", flush=True)

t = time.time()
r_va = M.compute_restoration_maps(model, va_f, device)
tr_tok = M.compute_adapted_tokens(model, tr_f, device, use_adapter=True)
va_tok = M.compute_adapted_tokens(model, va_f, device, use_adapter=True)
bank = M.build_coreset_memory(tr_tok, max_tokens=120000, seed=42)
p_va = M.knn_cosine_maps(va_tok, bank, k=3, device=device)
print(f"[T] Rest+Bank+kNN on val: {time.time()-t:.2f}s", flush=True)
