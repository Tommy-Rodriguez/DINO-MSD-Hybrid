"""
verify_msd_val.py — Verificação estrita em train/val (ZERO acesso a test) nas duas categorias
mais instáveis (pipe_fryum e macaroni2) para confirmar val_cos ~0.03-0.06 sem divergência.
"""
import math, random, sys, time
sys.path.insert(0, "/content/dados")
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.init import trunc_normal_
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import timm
import tp1_utils as U

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
device = "cuda"

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class RawDINOv2Extractor(nn.Module):
    """Extrai tokens intermediários [2..5] e [6..9] SEM LayerNorm artificial (norm=False), preservando energia natural foreground/background."""
    def __init__(self, img_size=448):
        super().__init__()
        self.img_size = img_size
        self.vit = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.embed_dim = self.vit.embed_dim
        self.grid_size = img_size // self.vit.patch_embed.patch_size[0]
        self.target_layers = [2, 3, 4, 5, 6, 7, 8, 9]

    @torch.no_grad()
    def forward(self, x):
        # norm=False preserva magnitude natural das ativações de objeto vs fundo!
        feats = self.vit.forward_intermediates(
            x, indices=self.target_layers, norm=False, output_fmt="NLC", intermediates_only=True
        )
        f_low = torch.stack(feats[:4], dim=0).mean(dim=0)   # blocos 2,3,4,5
        f_high = torch.stack(feats[4:], dim=0).mean(dim=0)  # blocos 6,7,8,9
        return f_low, f_high

class LinearGlobalBlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=3.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, dim), nn.Dropout(drop))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].float(), qkv[1].float(), qkv[2].float()
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.matmul(k.transpose(-2, -1), v)
        z = 1.0 / (torch.matmul(q, k.sum(dim=-2, keepdim=True).transpose(-2, -1)) + 1e-5)
        out = (torch.matmul(q, kv) * z).to(x.dtype).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x

class DINO_MSD(nn.Module):
    def __init__(self, dim=768, grid=32, depth=4, num_heads=12, drop_bn=0.25):
        super().__init__()
        self.grid_size = grid
        self.bottleneck = nn.Sequential(
            nn.Dropout(drop_bn),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(drop_bn),
            nn.Linear(dim * 2, dim),
            nn.Dropout(drop_bn),
        )
        self.blocks = nn.ModuleList([LinearGlobalBlock(dim, num_heads=num_heads, mlp_ratio=3.0) for _ in range(depth)])
        # Inicialização suave padrão ViT (evita explosão de gradiente nos primeiros passos!)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0.0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, f_low, f_high, jitter_std=0.0):
        x = 0.5 * (f_low + f_high)
        if self.training and jitter_std > 0.0:
            x = x + torch.randn_like(x) * (jitter_std * x.detach().std(dim=-1, keepdim=True))
        x = self.bottleneck(x)
        outs = []
        for blk in self.blocks:
            x = blk(x)
            outs.append(x)
        # Reconstrução hierárquica reversa: blocos finais -> f_low, blocos iniciais -> f_high
        rec_high = 0.5 * (outs[0] + outs[1])
        rec_low = 0.5 * (outs[2] + outs[3])
        return rec_low, rec_high

def global_cosine_hm_loss(en_list, de_list, p=0.85, factor=0.1):
    """Perda cosseno global sobre o mapa inteiro (preserva saliência natural foreground vs background) com hard-mining."""
    loss = 0.0
    for a, b in zip(en_list, de_list):
        a_ = a.detach().float()
        b_ = b.float()
        with torch.no_grad():
            pt_dist = 1.0 - F.cosine_similarity(a_, b_, dim=-1)  # (B, N)
            if p > 0.01:
                flat = pt_dist.reshape(-1)
                thr = torch.sort(flat)[0][min(flat.numel() - 1, int(flat.numel() * p))]
                mask_easy = (pt_dist < thr).unsqueeze(-1)
            else:
                mask_easy = None
        # Cosseno global por imagem (B, N*C)
        g_loss = (1.0 - F.cosine_similarity(a_.reshape(a_.shape[0], -1), b_.reshape(b_.shape[0], -1), dim=-1)).mean()
        if mask_easy is not None and b_.requires_grad:
            b_.register_hook(lambda grad, m=mask_easy, f=factor: torch.where(m, grad * f, grad))
        loss = loss + g_loss
    return loss / len(en_list)

@torch.no_grad()
def extract(ext, amostras):
    def _load(p):
        return np.asarray(Image.open(p).convert("RGB").resize((448, 448), Image.BICUBIC), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(_load, [a.imagem for a in amostras]))
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    ls, hs = [], []
    for i in range(0, len(imgs), 32):
        b = torch.from_numpy(np.stack(imgs[i:i+32])).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        b = (b - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fl, fh = ext(b)
        ls.append(fl.cpu().half()); hs.append(fh.cpu().half())
    return torch.cat(ls), torch.cat(hs)

ext = RawDINOv2Extractor(448).to(device)
for cat in ["pipe_fryum", "macaroni2"]:
    tr_l, tr_h = extract(ext, U.listar_amostras("/content/dados", "visa", cat, "train"))
    va_l, va_h = extract(ext, U.listar_amostras("/content/dados", "visa", cat, "val"))
    tr_l, tr_h = tr_l.to(device, dtype=torch.bfloat16), tr_h.to(device, dtype=torch.bfloat16)
    va_l, va_h = va_l.to(device, dtype=torch.bfloat16), va_h.to(device, dtype=torch.bfloat16)
    set_seed(42)
    m = DINO_MSD(dim=768, depth=4, num_heads=12, drop_bn=0.25).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4, amsgrad=True)
    steps = 700
    t0 = time.time()
    for step in range(1, steps + 1):
        # Warmup linear 80 passos + cosseno até 2e-4
        if step <= 80:
            lr = 2e-3 * step / 80.0
        else:
            prog = (step - 80) / (steps - 80)
            lr = 2e-4 + 0.5 * (2e-3 - 2e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        m.train()
        idx = torch.randint(0, tr_l.shape[0], (16,), device=device)
        p_hm = min(0.90 * step / 250.0, 0.90)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl, rh = m(tr_l[idx], tr_h[idx], jitter_std=0.08)
        loss = global_cosine_hm_loss([tr_l[idx], tr_h[idx]], [rl, rh], p=p_hm, factor=0.1)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 0.2)
        opt.step()
        if step in (200, 500, 700):
            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rvl, rvh = m(va_l, va_h, jitter_std=0.0)
                vl = 0.5 * (1.0 - F.cosine_similarity(rvl.float(), va_l.float(), dim=-1)).mean() + \
                     0.5 * (1.0 - F.cosine_similarity(rvh.float(), va_h.float(), dim=-1)).mean()
            print(f"[{cat:10s}] step {step:3d}/700 | t={time.time()-t0:4.1f}s | train_gcos={loss.item():.4f} | val_cos={vl.item():.5f}", flush=True)
    del tr_l, tr_h, va_l, va_h, m; torch.cuda.empty_cache()
