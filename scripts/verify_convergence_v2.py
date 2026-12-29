"""verify_convergence_v2.py — Verifica convergência rápida (val_cos_dist ~0.04-0.06) com hierarquia multi-escala + warmup hard-mining em candle (APENAS train/val)."""
import sys, time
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

class FastDINO_SDR(nn.Module):
    def __init__(self, dim=768, hidden=512, grid=32, depth=3, num_heads=8, use_attention=True):
        super().__init__()
        self.grid_size = grid
        self.bottleneck = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid, hidden))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        if use_attention:
            self.blocks = nn.ModuleList([
                M.TransformerDecoderBlock(hidden, num_heads=num_heads, mlp_ratio=2.5, drop=0.05, non_focusing=(b < 2))
                for b in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                M.LocalConvMLPBlock(hidden, grid_size=grid, mlp_ratio=2.5, drop=0.05)
                for _ in range(depth)
            ])
        self.norm_h = nn.LayerNorm(hidden)
        self.norm_l = nn.LayerNorm(hidden)
        self.head_high = nn.Linear(hidden, dim)
        self.head_low = nn.Linear(hidden, dim)

        self.adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, dim),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.adapter_scale = nn.Parameter(torch.tensor(0.20))

    def base_proto(self, fl, fh):
        return F.normalize(0.5 * F.normalize(fl, dim=-1) + 0.5 * F.normalize(fh, dim=-1), dim=-1)

    def adapt_tokens(self, fl, fh):
        b = self.base_proto(fl, fh)
        return F.normalize(b + self.adapter_scale * self.adapter(b), dim=-1)

    def forward(self, fl, fh, block_mask_ratio=0.0):
        x = 0.5 * (fl + fh)
        z = self.bottleneck(x)
        bmask = None
        if block_mask_ratio > 0.0 and self.training:
            B, N, D = z.shape
            g = self.grid_size
            bg = g // 2
            bm = (torch.rand(B, 1, bg, bg, device=z.device) < block_mask_ratio).float()
            full_m = F.interpolate(bm, size=(g, g), mode="nearest").reshape(B, N, 1)
            z = z * (1.0 - full_m) + self.mask_token.expand(B, N, D) * full_m
            bmask = full_m.squeeze(-1)
        z = z + self.pos_embed
        z_mid = None
        for i, blk in enumerate(self.blocks):
            z = blk(z)
            if i == 0:
                z_mid = z
        rec_high = self.head_high(self.norm_h(z_mid))
        rec_low = self.head_low(self.norm_l(z))
        return rec_low, rec_high, bmask

M.set_all_seeds(42)
model = FastDINO_SDR(dim=768, hidden=512, grid=32, depth=3, num_heads=8, use_attention=True).to(device)
print("Params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
total_steps = 600
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

tr_fl = tr_f["f_low"].to(device, dtype=torch.bfloat16)
tr_fh = tr_f["f_high"].to(device, dtype=torch.bfloat16)
tr_sl = tr_f["syn_low"].to(device, dtype=torch.bfloat16)
tr_sh = tr_f["syn_high"].to(device, dtype=torch.bfloat16)
tr_sm = tr_f["syn_mask"].to(device, dtype=torch.float32)
va_fl = va_f["f_low"].to(device, dtype=torch.bfloat16)
va_fh = va_f["f_high"].to(device, dtype=torch.bfloat16)

n_tr, bs = tr_fl.shape[0], 16
t0 = time.time()
for step in range(1, total_steps + 1):
    model.train()
    idx = torch.randint(0, n_tr, (bs,), device=device)
    fl_c, fh_c = tr_fl[idx], tr_fh[idx]
    fl_s, fh_s, sm = tr_sl[idx], tr_sh[idx], tr_sm[idx]
    use_syn = (torch.rand(bs, 1, 1, device=device) < 0.35)
    fl_in = torch.where(use_syn, fl_s, fl_c)
    fh_in = torch.where(use_syn, fh_s, fh_c)
    eff_m = torch.where(use_syn.squeeze(-1), sm, torch.zeros_like(sm))

    # Warmup de hard-mining: 0.0 -> 0.85 nos primeiros 200 passos (gradiente cheio no início!)
    p_hm = min(0.85 * step / 200.0, 0.85)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rl, rh, bm = model(fl_in, fh_in, block_mask_ratio=0.10)
        tot_m = torch.clamp(eff_m + (bm if bm is not None else 0.0), 0.0, 1.0)
        loss_rest = 0.5 * M.hard_mining_restoration_loss(rl, fl_c, syn_mask=tot_m, p_hard=p_hm, easy_factor=0.15) + \
                    0.5 * M.hard_mining_restoration_loss(rh, fh_c, syn_mask=tot_m, p_hard=p_hm, easy_factor=0.15)
        loss_rep = 0.5 * M.synthetic_repulsion_loss(rl, fl_c, fl_in, eff_m, margin=0.12) + \
                   0.5 * M.synthetic_repulsion_loss(rh, fh_c, fh_in, eff_m, margin=0.12)
        z_c = model.adapt_tokens(fl_c, fh_c)
        z_s = model.adapt_tokens(fl_s, fh_s)
        loss_ad = M.adapter_contrastive_loss(z_c, z_s, sm, margin=0.45)
        loss = loss_rest + 0.20 * loss_rep + 0.15 * loss_ad
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()

    if step % 150 == 0:
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl_v, rh_v, _ = model(va_fl, va_fh, block_mask_ratio=0.0)
            vl = 0.5 * (1.0 - F.cosine_similarity(rl_v.float(), va_fl.float(), dim=-1)).mean() + \
                 0.5 * (1.0 - F.cosine_similarity(rh_v.float(), va_fh.float(), dim=-1)).mean()
        print(f"step {step:4d}/{total_steps} | elapsed={time.time()-t0:5.1f}s | p_hm={p_hm:.2f} | val_cos_dist={vl.item():.5f}", flush=True)

# Avalia val normal vs val sintética (ZERO test)
model.eval()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    rl_c, rh_c, _ = model(va_fl, va_fh)
    d_c = (0.5*(1 - F.cosine_similarity(rl_c.float(), va_fl.float(), dim=-1)) + 0.5*(1 - F.cosine_similarity(rh_c.float(), va_fh.float(), dim=-1))).reshape(-1, 32, 32).cpu().numpy()
    va_sl = va_f["syn_low"].to(device, dtype=torch.bfloat16)
    va_sh = va_f["syn_high"].to(device, dtype=torch.bfloat16)
    rl_s, rh_s, _ = model(va_sl, va_sh)
    d_s = (0.5*(1 - F.cosine_similarity(rl_s.float(), va_sl.float(), dim=-1)) + 0.5*(1 - F.cosine_similarity(rh_s.float(), va_sh.float(), dim=-1))).reshape(-1, 32, 32).cpu().numpy()

y = np.concatenate([np.zeros(len(va_am), dtype=int), np.ones(len(va_am), dtype=int)])
sc, _ = M.postprocess_and_score(np.concatenate([d_c, d_s], axis=0), U, top_ratio=0.005)
print(f"FastDINO_SDR Val-Normal vs Val-Syn Rest-Only Img AUROC = {100*U.auroc_imagem(y, sc):.2f}% | total_train={time.time()-t0:.1f}s", flush=True)
