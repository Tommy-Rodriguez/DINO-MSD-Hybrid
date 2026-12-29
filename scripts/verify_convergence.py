"""verify_convergence.py — Testa convergência (val_loss) e tempo (800 steps, hidden_dim=256) em candle (APENAS train/val)."""
import sys, time, subprocess
subprocess.run("pkill -9 -f train_dino_sdr.py || true", shell=True)
time.sleep(1)
sys.path.insert(0, "/content/dados")
sys.path.insert(0, "/content")
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
import tp1_utils as U
import train_dino_sdr as M

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
device = "cuda"

ext = M.DINOv2MultiScaleExtractor(img_size=448).to(device)
tr_am = U.listar_amostras("/content/dados", "visa", "candle", "train")
va_am = U.listar_amostras("/content/dados", "visa", "candle", "val")
tr_f = M.extract_split_features(ext, tr_am, 448, device, make_synthetic=True, seed=42)
va_f = M.extract_split_features(ext, va_am, 448, device, make_synthetic=True, seed=777)

# Modelo compacto e rápido: hidden_dim=256, depth=3, num_heads=4, single dropout 0.20, 800 steps, bs=16
M.set_all_seeds(42)
model = M.RestorativeTransformerAD(
    ext.embed_dim, ext.embed_dim, ext.grid_size,
    hidden_dim=256, depth=3, num_heads=4, use_attention=True, bottleneck_drop=0.20
).to(device)
# Remove double dropout no in_proj para teste limpo
model.in_drop = nn.Identity()

opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
total_steps = 800
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

tr_fl = tr_f["f_low"].to(device, dtype=torch.bfloat16)
tr_fh = tr_f["f_high"].to(device, dtype=torch.bfloat16)
tr_sl = tr_f["syn_low"].to(device, dtype=torch.bfloat16)
tr_sh = tr_f["syn_high"].to(device, dtype=torch.bfloat16)
tr_sm = tr_f["syn_mask"].to(device, dtype=torch.float32)
va_fl = va_f["f_low"].to(device, dtype=torch.bfloat16)
va_fh = va_f["f_high"].to(device, dtype=torch.bfloat16)

n_tr = tr_fl.shape[0]
bs = 16
t0 = time.time()
for step in range(1, total_steps + 1):
    model.train()
    idx = torch.randint(0, n_tr, (bs,), device=device)
    fl_c, fh_c = tr_fl[idx], tr_fh[idx]
    fl_s, fh_s, sm = tr_sl[idx], tr_sh[idx], tr_sm[idx]
    use_syn = (torch.rand(bs, 1, 1, device=device) < 0.40)
    fl_in = torch.where(use_syn, fl_s, fl_c)
    fh_in = torch.where(use_syn, fh_s, fh_c)
    eff_m = torch.where(use_syn.squeeze(-1), sm, torch.zeros_like(sm))

    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rl, rh, bm = model(fl_in, fh_in, apply_block_mask=True, mask_ratio=0.10)
        tot_m = torch.clamp(eff_m + (bm if bm is not None else 0.0), 0.0, 1.0)
        loss_rest = 0.5 * M.hard_mining_restoration_loss(rl, fl_c, syn_mask=tot_m) + \
                    0.5 * M.hard_mining_restoration_loss(rh, fh_c, syn_mask=tot_m)
        loss_rep = 0.5 * M.synthetic_repulsion_loss(rl, fl_c, fl_in, eff_m) + \
                   0.5 * M.synthetic_repulsion_loss(rh, fh_c, fh_in, eff_m)
        z_c = model.adapt_tokens(fl_c, fh_c)
        z_s = model.adapt_tokens(fl_s, fh_s)
        loss_ad = M.adapter_contrastive_loss(z_c, z_s, sm, margin=0.45)
        loss = loss_rest + 0.25 * loss_rep + 0.20 * loss_ad
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()

    if step % 200 == 0:
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl_v, rh_v, _ = model(va_fl, va_fh, apply_block_mask=False)
            vl = 0.5 * (1.0 - F.cosine_similarity(rl_v.float(), va_fl.float(), dim=-1)).mean() + \
                 0.5 * (1.0 - F.cosine_similarity(rh_v.float(), va_fh.float(), dim=-1)).mean()
        print(f"step {step:4d}/{total_steps} | elapsed={time.time()-t0:5.1f}s | train_loss={loss.item():.4f} | val_cos_dist={vl.item():.5f}", flush=True)

# Val normal vs Val sintética AUROC
r_c = M.compute_restoration_maps(model, va_f, device, use_syn_key=False)
r_s = M.compute_restoration_maps(model, va_f, device, use_syn_key=True)
y = np.concatenate([np.zeros(len(va_am), dtype=int), np.ones(len(va_am), dtype=int)])
sc, _ = M.postprocess_and_score(np.concatenate([r_c, r_s], axis=0), U, top_ratio=0.005)
print(f"Candle Val-Normal vs Val-Synthetic Rest-Only Img AUROC = {100*U.auroc_imagem(y, sc):.2f}% | total_train={time.time()-t0:.1f}s", flush=True)
