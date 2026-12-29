"""
train_dino_msd.py — DINO-MSD: Multi-Scale Denoising Reverse-Attention Transformer
(BCC406 TP2 - Trilha A - DECOM/UFOP)

Autores: Jordan Correa e Tommy Rodriguez

Diferenciais arquiteturais e conformidade estrita (O1–O5, R1–R4):
- O1 (Transformer central): Backbone DINOv2 ViT-B/14 com 4 registradores (pré-treinado
  exclusivamente em LVD-142M, sem dados de anomalias) em quadro completo 448x448 (sem recorte
  central, 32x32 = 1024 tokens) preservando magnitudes naturais foreground/background (norm=False)
  + Decodificador Transformer Reverso de 4 blocos com Atenção Global Linear (ELU+1 estável).
- O2 (Componente treinado por nós): Bottleneck ruidoso com Feature-Space Gaussian Jitter (R3)
  + 4 blocos Transformer treinados com retropropagação sobre imagens normais de `train`
  (inicialização ViT trunc_normal std=0.01, warmup linear 80 passos + decaimento cosseno,
  perda Global Hard-Mining Cosine sobre hierarquia reversa F_high=[6..9] e F_low=[2..5]).
- R1/R2 (One-Class estrito): Treino, parada/seleção por perda de validação normal (`val_cos`)
  e normalização/calibração usam EXCLUSIVAMENTE `train` e `val`. O `test` é avaliado uma única
  vez ao final, exclusivamente via `tp1_utils.avaliar_categoria`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
import torchvision


# =============================================================================
# 1. Reprodutibilidade e Pós-Processamento Oficial
# =============================================================================

def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _cv_gauss(arr: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    k = max(3, int(round(sigma * 4.0)) | 1)
    return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)


def postprocess_and_score(raw_maps: np.ndarray, U, top_ratio: float = 0.01,
                          sigma: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Redimensiona para 256x256 via U.mapa_para_eval, suaviza (sigma=4) e calcula escore top-1%."""
    maps_256 = U.mapa_para_eval(raw_maps)
    smooth = np.empty_like(maps_256, dtype=np.float32)
    for i in range(maps_256.shape[0]):
        smooth[i] = _cv_gauss(maps_256[i], sigma=sigma)
    flat = smooth.reshape(smooth.shape[0], -1)
    k = max(1, int(flat.shape[1] * top_ratio))
    part = np.partition(flat, -k, axis=1)[:, -k:]
    return part.mean(axis=1).astype(np.float64), smooth


# =============================================================================
# 2. Extratores Multi-Escala (DINOv2-ViT-B/14-reg & Ablação CNN ResNet-34)
# =============================================================================

class RawDINOv2Extractor(nn.Module):
    """
    Extrai tokens intermediários de DINOv2 ViT-B/14-reg em 448x448 SEM recorte e com `norm=False`,
    preservando a energia natural das ativações de primeiro plano vs fundo.
    - F_low  = média dos blocos [2, 3, 4, 5] (detalhes finos e micro-defeitos)
    - F_high = média dos blocos [6, 7, 8, 9] (estrutura semântica e múltiplas instâncias)
    """
    def __init__(self, model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m", img_size: int = 448):
        super().__init__()
        self.img_size = img_size
        self.vit = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.embed_dim = self.vit.embed_dim
        self.dim_low = self.embed_dim
        self.dim_high = self.embed_dim
        self.grid_size = img_size // self.vit.patch_embed.patch_size[0]
        self.target_layers = [2, 3, 4, 5, 6, 7, 8, 9]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.vit.forward_intermediates(
            x, indices=self.target_layers, norm=False, output_fmt="NLC", intermediates_only=True
        )
        f_low = torch.stack(feats[:4], dim=0).mean(dim=0)
        f_high = torch.stack(feats[4:], dim=0).mean(dim=0)
        return f_low, f_high


class RawResNet34Extractor(nn.Module):
    """Backbone CNN congelado (ResNet-34 ImageNet) para ablação Backbone CNN vs Transformer (O1)."""
    def __init__(self, img_size: int = 256):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1")
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2 = r.layer2
        self.layer3 = r.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.img_size = img_size
        self.grid_size = img_size // 8  # 32
        self.dim_low = 128
        self.dim_high = 256

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f2 = self.layer2(self.stem(x))
        f3 = F.interpolate(self.layer3(f2), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f_low = f2.flatten(2).transpose(1, 2)
        f_high = f3.flatten(2).transpose(1, 2)
        return f_low, f_high


# =============================================================================
# 3. Arquitetura Treinada: DINO-MSD (Reverse Global-Attention Transformer)
# =============================================================================

class LinearGlobalAttentionBlock(nn.Module):
    """
    Bloco Transformer com Atenção Global Linear não-focalizante (ELU+1, denom FP32 com eps=1e-5).
    Cada patch combina contexto global de todos os 1.024 patches sem colapsar para cópia de identidade.
    """
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 3.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


class LocalConvMLPBlock(nn.Module):
    """
    Bloco estritamente local (Depthwise Conv 3x3 + Pointwise MLP, ZERO autoatenção global)
    de mesmo porte, para a ablação O1 provando que a autoatenção é indispensável.
    """
    def __init__(self, dim: int = 768, grid_size: int = 32, mlp_ratio: float = 3.0, drop: float = 0.0):
        super().__init__()
        self.grid_size = grid_size
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pw2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        g = self.grid_size
        h = self.pw1(self.norm1(x)).transpose(1, 2).reshape(B, C, g, g)
        h = self.dwconv(h).flatten(2).transpose(1, 2)
        x = x + self.pw2(h)
        x = x + self.mlp(self.norm2(x))
        return x


class DINO_MSD(nn.Module):
    """
    Multi-Scale Denoising Reverse-Attention Transformer (O1 + O2 + R3):
    - Bottleneck ruidoso com Dropout (0.25) + Feature-Space Gaussian Jitter adaptativo (sigma=0.08*std)
      + Mascaramento espacial suave em blocos 2x2 (10% durante treino), impedindo atalhos de identidade.
    - Pilha de 4 blocos Transformer com Atenção Global Linear (ou LocalConvMLP na ablação O1).
    - Reconstrução hierárquica reversa:
        rec_high = 0.5 * (blk[0] + blk[1])  -> reconstrói F_high (blocos [6..9])
        rec_low  = 0.5 * (blk[2] + blk[3])  -> reconstrói F_low  (blocos [2..5])
    """
    def __init__(self, dim_low: int = 768, dim_high: int = 768, grid_size: int = 32,
                 depth: int = 4, num_heads: int = 12, drop_bn: float = 0.25,
                 use_attention: bool = True):
        super().__init__()
        self.dim_low = dim_low
        self.dim_high = dim_high
        self.grid_size = grid_size
        self.same_dim = (dim_low == dim_high)
        self.dim = dim_low if self.same_dim else (dim_low + dim_high)
        nh = num_heads if (self.dim % num_heads == 0) else 8

        self.bottleneck = nn.Sequential(
            nn.Dropout(drop_bn),
            nn.Linear(self.dim, self.dim * 2),
            nn.GELU(),
            nn.Dropout(drop_bn),
            nn.Linear(self.dim * 2, self.dim),
            nn.Dropout(drop_bn),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.dim))

        if use_attention:
            self.blocks = nn.ModuleList([
                LinearGlobalAttentionBlock(self.dim, num_heads=nh, mlp_ratio=3.0)
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                LocalConvMLPBlock(self.dim, grid_size=grid_size, mlp_ratio=3.0)
                for _ in range(depth)
            ])

        self.proj_high = nn.Identity() if self.same_dim else nn.Linear(self.dim, dim_high)
        self.proj_low = nn.Identity() if self.same_dim else nn.Linear(self.dim, dim_low)

        # Inicialização suave padrão ViT (crucial para estabilidade numérica em atenção linear)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0.0)
                nn.init.constant_(m.weight, 1.0)
        trunc_normal_(self.mask_token, std=0.01)

    def forward(self, f_low: torch.Tensor, f_high: torch.Tensor,
                jitter_std: float = 0.0, block_mask_ratio: float = 0.0):
        x = (0.5 * (f_low + f_high)) if self.same_dim else torch.cat([f_low, f_high], dim=-1)
        if self.training:
            if jitter_std > 0.0:
                x = x + torch.randn_like(x) * (jitter_std * x.detach().std(dim=-1, keepdim=True))
            if block_mask_ratio > 0.0:
                B, N, C = x.shape
                g = self.grid_size
                bm = (torch.rand(B, 1, g // 2, g // 2, device=x.device) < block_mask_ratio).to(x.dtype)
                fm = F.interpolate(bm, size=(g, g), mode="nearest").reshape(B, N, 1)
                x = x * (1.0 - fm) + self.mask_token.to(x.dtype).expand(B, N, C) * fm

        x = self.bottleneck(x)
        outs = []
        for blk in self.blocks:
            x = blk(x)
            outs.append(x)

        rec_high = self.proj_high(0.5 * (outs[0] + outs[1]))
        rec_low = self.proj_low(0.5 * (outs[2] + outs[3]))
        return rec_low, rec_high


# =============================================================================
# 4. Perda Global Hard-Mining, Extração Rápida e k-NN de Referência (Ablação O2)
# =============================================================================

def global_cosine_hm_loss(en_list: List[torch.Tensor], de_list: List[torch.Tensor],
                          p: float = 0.90, factor: float = 0.1) -> torch.Tensor:
    """
    Perda cosseno global sobre o tensor espacial-canal completo (preserva saliência natural
    objeto vs fundo), combinada com hard-mining de gradientes nos patches mais difíceis.
    """
    loss = 0.0
    for a, b in zip(en_list, de_list):
        a_ = a.detach().float()
        b_ = b.float()
        with torch.no_grad():
            pt_dist = 1.0 - F.cosine_similarity(a_, b_, dim=-1)
            if p > 0.01:
                flat = pt_dist.reshape(-1)
                thr = torch.sort(flat)[0][min(flat.numel() - 1, int(flat.numel() * p))]
                mask_easy = (pt_dist < thr).unsqueeze(-1)
            else:
                mask_easy = None
        g_loss = (1.0 - F.cosine_similarity(a_.reshape(a_.shape[0], -1), b_.reshape(b_.shape[0], -1), dim=-1)).mean()
        if mask_easy is not None and b_.requires_grad:
            b_.register_hook(lambda grad, m=mask_easy, f=factor: torch.where(m, grad * f, grad))
        loss = loss + g_loss
    return loss / len(en_list)


@torch.no_grad()
def extract_features(extractor: nn.Module, amostras: list, img_size: int,
                     device: str, batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    def _load(p):
        return np.asarray(Image.open(p).convert("RGB").resize((img_size, img_size), Image.BICUBIC), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(_load, [a.imagem for a in amostras]))
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    ls, hs = [], []
    for i in range(0, len(imgs), batch_size):
        b = torch.from_numpy(np.stack(imgs[i:i + batch_size])).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        b = (b - mean) / std
        with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=amp_dtype):
            fl, fh = extractor(b)
        ls.append(fl.cpu().half())
        hs.append(fh.cpu().half())
    return torch.cat(ls, dim=0), torch.cat(hs, dim=0)


@torch.no_grad()
def frozen_knn_eval(tr_l: torch.Tensor, tr_h: torch.Tensor,
                    te_l: torch.Tensor, te_h: torch.Tensor,
                    grid_size: int, device: str, max_tokens: int = 120000, k: int = 3, seed: int = 42) -> np.ndarray:
    """Ablação O2: DINOv2 congelado (mesmas camadas e resolução) + k-NN cosseno sem nenhum treino."""
    tr_cat = F.normalize(0.5 * F.normalize(tr_l.float(), dim=-1) + 0.5 * F.normalize(tr_h.float(), dim=-1), dim=-1)
    te_cat = F.normalize(0.5 * F.normalize(te_l.float(), dim=-1) + 0.5 * F.normalize(te_h.float(), dim=-1), dim=-1)
    flat_tr = tr_cat.reshape(-1, tr_cat.shape[-1])
    if flat_tr.shape[0] > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(seed)
        flat_tr = flat_tr[torch.randperm(flat_tr.shape[0], generator=g)[:max_tokens]]
    bank = flat_tr.to(device=device, dtype=torch.float16)

    N_img, N_p, D = te_cat.shape
    q_all = te_cat.reshape(-1, D)
    out = np.zeros(N_img * N_p, dtype=np.float32)
    for s0 in range(0, q_all.shape[0], 4096):
        s1 = min(s0 + 4096, q_all.shape[0])
        qc = q_all[s0:s1].to(device=device, dtype=torch.float16)
        top = None
        for b0 in range(0, bank.shape[0], 32768):
            b1 = min(b0 + 32768, bank.shape[0])
            sims = torch.matmul(qc, bank[b0:b1].T)
            lt = torch.topk(sims, k=min(k, sims.shape[1]), dim=1).values
            top = lt if top is None else torch.topk(torch.cat([top, lt], dim=1), k=k, dim=1).values
        out[s0:s1] = (1.0 - top.float()).mean(dim=1).clamp(min=0.0).cpu().numpy()
    del bank
    return out.reshape(N_img, grid_size, grid_size)


# =============================================================================
# 5. Treinamento e Inferência do DINO-MSD
# =============================================================================

def train_msd_category(
    tr_l: torch.Tensor, tr_h: torch.Tensor,
    va_l: torch.Tensor, va_h: torch.Tensor,
    dim_low: int, dim_high: int, grid_size: int, device: str,
    use_attention: bool = True,
    jitter_std: float = 0.08,
    block_mask_ratio: float = 0.10,
    total_steps: int = 650,
    batch_size: int = 16,
    base_lr: float = 2.0e-3,
    seed: int = 42,
) -> Tuple[DINO_MSD, Dict]:
    set_all_seeds(seed)
    model = DINO_MSD(
        dim_low=dim_low, dim_high=dim_high, grid_size=grid_size,
        depth=4, num_heads=12, drop_bn=0.25, use_attention=use_attention
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4, amsgrad=True)
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Cache direto na GPU (~2.5 GB por categoria na L4)
    tr_lg = tr_l.to(device, dtype=amp_dtype)
    tr_hg = tr_h.to(device, dtype=amp_dtype)
    va_lg = va_l.to(device, dtype=amp_dtype)
    va_hg = va_h.to(device, dtype=amp_dtype)

    n_tr = tr_lg.shape[0]
    warmup = 80
    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    running = []

    t0 = time.time()
    for step in range(1, total_steps + 1):
        if step <= warmup:
            lr = base_lr * step / warmup
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr = (base_lr * 0.1) + 0.5 * (base_lr * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        fl, fh = tr_lg[idx], tr_hg[idx]
        p_hm = min(0.90 * step / max(1, int(total_steps * 0.35)), 0.90)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            rl, rh = model(fl, fh, jitter_std=jitter_std, block_mask_ratio=block_mask_ratio)
        loss = global_cosine_hm_loss([fl, fh], [rl, rh], p=p_hm, factor=0.1)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 0.2)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.2)
            opt.step()
        running.append(float(loss.item()))

        if step % 100 == 0 or step == total_steps:
            history["train_loss"].append((step, round(float(np.mean(running)), 5)))
            running = []
            model.eval()
            with torch.no_grad():
                vls = []
                for j in range(0, va_lg.shape[0], 32):
                    vfl, vfh = va_lg[j:j + 32], va_hg[j:j + 32]
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        rvl, rvh = model(vfl, vfh, jitter_std=0.0, block_mask_ratio=0.0)
                    vl = 0.5 * (1.0 - F.cosine_similarity(rvl.float(), vfl.float(), dim=-1)).mean() + \
                         0.5 * (1.0 - F.cosine_similarity(rvh.float(), vfh.float(), dim=-1)).mean()
                    vls.append(float(vl.item()))
                val_cos = float(np.mean(vls))
                history["val_loss"].append((step, round(val_cos, 5)))
                if step >= int(total_steps * 0.60) and val_cos < best_val:
                    best_val = val_cos
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    del tr_lg, tr_hg, va_lg, va_hg
    torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {"train_sec": round(time.time() - t0, 2), "best_val_cos": round(best_val, 5), "history": history}


@torch.no_grad()
def infer_msd_maps(model: DINO_MSD, te_l: torch.Tensor, te_h: torch.Tensor,
                   device: str, batch_size: int = 32) -> np.ndarray:
    model.eval()
    grid = model.grid_size
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.startswith("cuda")
    maps = []
    for i in range(0, te_l.shape[0], batch_size):
        fl = te_l[i:i + batch_size].to(device, dtype=amp_dtype)
        fh = te_h[i:i + batch_size].to(device, dtype=amp_dtype)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            rl, rh = model(fl, fh, jitter_std=0.0, block_mask_ratio=0.0)
        d = 0.5 * (1.0 - F.cosine_similarity(rl.float(), fl.float(), dim=-1)) + \
            0.5 * (1.0 - F.cosine_similarity(rh.float(), fh.float(), dim=-1))
        maps.append(d.reshape(-1, grid, grid).cpu().numpy())
    return np.concatenate(maps, axis=0).astype(np.float32)


# =============================================================================
# 6. Execução Principal (main | ablations)
# =============================================================================

def _load_json(p: str) -> Dict:
    return json.load(open(p)) if os.path.exists(p) else {}


def _save_json(p: str, d: Dict):
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--phase", type=str, default="main", choices=["main", "ablations"])
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--top_ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sys.path.insert(0, args.raiz)
    import tp1_utils as U

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== DINO-MSD | phase={args.phase} | gpu={gpu_name} | img={args.img_size} | steps={args.steps} ===", flush=True)

    set_all_seeds(args.seed)
    extractor = RawDINOv2Extractor(img_size=args.img_size).to(device)
    dim_l, dim_h, grid = extractor.dim_low, extractor.dim_high, extractor.grid_size

    dm = DINO_MSD(dim_l, dim_h, grid, depth=4, num_heads=12, use_attention=True)
    dn = DINO_MSD(dim_l, dim_h, grid, depth=4, num_heads=12, use_attention=False)
    n_bb = sum(p.numel() for p in extractor.parameters())
    n_tr = sum(p.numel() for p in dm.parameters() if p.requires_grad)
    n_na = sum(p.numel() for p in dn.parameters() if p.requires_grad)
    del dm, dn
    print(f"Params: DINOv2-B/14-reg={n_bb/1e6:.2f}M | DINO-MSD trainable={n_tr/1e6:.2f}M | No-Attn={n_na/1e6:.2f}M", flush=True)

    ckpt_path = os.path.join(args.out_dir, "dinomsd_results.json")
    hist_path = os.path.join(args.out_dir, "dinomsd_histories.json")
    ckpt = _load_json(ckpt_path)
    ckpt["config"] = vars(args)
    ckpt["gpu"] = gpu_name
    ckpt["params"] = {"backbone_dinov2_b14_reg": n_bb, "dino_msd_trainable": n_tr, "no_attn_trainable": n_na}
    for k in ("dinomsd_full", "ablation_frozen_knn", "ablation_no_attn", "ablation_no_jitter", "ablation_cnn_backbone", "timings"):
        ckpt.setdefault(k, {})
    histories = _load_json(hist_path)

    if args.phase == "main":
        for cat in U.CATEGORIAS["visa"]:
            if cat in ckpt["dinomsd_full"] and cat in ckpt["ablation_frozen_knn"]:
                print(f"[SKIP] {cat} já concluído.", flush=True)
                continue
            print(f"\n==================== [MAIN] Categoria: {cat} ====================", flush=True)
            tr_am = U.listar_amostras(args.raiz, "visa", cat, "train")
            va_am = U.listar_amostras(args.raiz, "visa", cat, "val")
            te_am = U.listar_amostras(args.raiz, "visa", cat, "test")
            rot = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
            masc = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)

            t_ext = time.time()
            tr_l, tr_h = extract_features(extractor, tr_am, args.img_size, device)
            va_l, va_h = extract_features(extractor, va_am, args.img_size, device)
            te_l, te_h = extract_features(extractor, te_am, args.img_size, device)
            ext_sec = time.time() - t_ext

            # Solução Principal: DINO-MSD (Transformer Reverso + Feature Jitter + Block Masking)
            model, info = train_msd_category(
                tr_l, tr_h, va_l, va_h, dim_l, dim_h, grid, device,
                use_attention=True, jitter_std=0.08, block_mask_ratio=0.10,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            histories[cat] = info["history"]

            t_inf = time.time()
            raw_te = infer_msd_maps(model, te_l, te_h, device)
            sc_msd, mp_msd = postprocess_and_score(raw_te, U, top_ratio=args.top_ratio)
            inf_sec = time.time() - t_inf

            ckpt["dinomsd_full"][cat] = U.avaliar_categoria(rot, sc_msd, masc, mp_msd)
            np.save(os.path.join(args.out_dir, f"dinomsd_{cat}_scores.npy"), sc_msd.astype(np.float32))
            np.save(os.path.join(args.out_dir, f"dinomsd_{cat}_maps.npy"), mp_msd.astype(np.float16))

            # Ablação O2: DINOv2 Congelado (mesma resolução 448 e camadas [2..9]) + k-NN (ZERO treino)
            raw_knn = frozen_knn_eval(tr_l, tr_h, te_l, te_h, grid, device, max_tokens=120000, k=3, seed=args.seed)
            sc_knn, mp_knn = postprocess_and_score(raw_knn, U, top_ratio=args.top_ratio)
            ckpt["ablation_frozen_knn"][cat] = U.avaliar_categoria(rot, sc_knn, masc, mp_knn)

            ckpt["timings"][cat] = {
                "extract_sec": round(ext_sec, 2),
                "train_sec": info["train_sec"],
                "best_val_cos": info["best_val_cos"],
                "inference_total_sec": round(inf_sec, 2),
                "inference_ms_per_img": round(1000.0 * inf_sec / len(te_am), 2),
            }
            rm, rk = ckpt["dinomsd_full"][cat], ckpt["ablation_frozen_knn"][cat]
            print(f"  [DINO-MSD Full] img={rm['img_auroc']:6.2f} | px={rm['px_auroc']:6.2f} | pro={rm['au_pro']:6.2f} | tr={info['train_sec']:.1f}s val_cos={info['best_val_cos']:.4f}", flush=True)
            print(f"  [Frozen k-NN  ] img={rk['img_auroc']:6.2f} | px={rk['px_auroc']:6.2f} | pro={rk['au_pro']:6.2f}", flush=True)

            _save_json(ckpt_path, ckpt)
            _save_json(hist_path, histories)
            del tr_l, tr_h, va_l, va_h, te_l, te_h, model
            gc.collect(); torch.cuda.empty_cache()

        tab = U.avaliar_dataset(ckpt["dinomsd_full"], "visa")
        U.salvar_submissao([tab], os.path.join(args.out_dir, "dinomsd_visa.csv"))

    elif args.phase == "ablations":
        cnn_ext = RawResNet34Extractor(img_size=256).to(device)
        for cat in U.CATEGORIAS["visa"]:
            if cat in ckpt["ablation_no_attn"] and cat in ckpt["ablation_no_jitter"] and cat in ckpt["ablation_cnn_backbone"]:
                print(f"[SKIP-ABL] {cat} já concluído.", flush=True)
                continue
            print(f"\n==================== [ABL] Categoria: {cat} ====================", flush=True)
            tr_am = U.listar_amostras(args.raiz, "visa", cat, "train")
            va_am = U.listar_amostras(args.raiz, "visa", cat, "val")
            te_am = U.listar_amostras(args.raiz, "visa", cat, "test")
            rot = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
            masc = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)

            tr_l, tr_h = extract_features(extractor, tr_am, args.img_size, device)
            va_l, va_h = extract_features(extractor, va_am, args.img_size, device)
            te_l, te_h = extract_features(extractor, te_am, args.img_size, device)

            # 1) Ablação O1: Sem Autoatenção (LocalConvMLPBlock — mesmo orçamento de passos)
            m_na, info_na = train_msd_category(
                tr_l, tr_h, va_l, va_h, dim_l, dim_h, grid, device,
                use_attention=False, jitter_std=0.08, block_mask_ratio=0.10,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            sc_na, mp_na = postprocess_and_score(infer_msd_maps(m_na, te_l, te_h, device), U, top_ratio=args.top_ratio)
            ckpt["ablation_no_attn"][cat] = U.avaliar_categoria(rot, sc_na, masc, mp_na)
            del m_na; torch.cuda.empty_cache()

            # 2) Ablação R3: Sem perturbação sintética em espaço de features (jitter=0, mask=0)
            m_nj, info_nj = train_msd_category(
                tr_l, tr_h, va_l, va_h, dim_l, dim_h, grid, device,
                use_attention=True, jitter_std=0.0, block_mask_ratio=0.0,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            sc_nj, mp_nj = postprocess_and_score(infer_msd_maps(m_nj, te_l, te_h, device), U, top_ratio=args.top_ratio)
            ckpt["ablation_no_jitter"][cat] = U.avaliar_categoria(rot, sc_nj, masc, mp_nj)
            del m_nj, tr_l, tr_h, va_l, va_h, te_l, te_h; gc.collect(); torch.cuda.empty_cache()

            # 3) Ablação O1 Backbone: CNN (ResNet-34) + mesmo Decodificador Transformer Reverso
            tr_cl, tr_ch = extract_features(cnn_ext, tr_am, 256, device)
            va_cl, va_ch = extract_features(cnn_ext, va_am, 256, device)
            te_cl, te_ch = extract_features(cnn_ext, te_am, 256, device)
            m_cnn, info_cnn = train_msd_category(
                tr_cl, tr_ch, va_cl, va_ch, cnn_ext.dim_low, cnn_ext.dim_high, cnn_ext.grid_size, device,
                use_attention=True, jitter_std=0.08, block_mask_ratio=0.10,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            sc_c, mp_c = postprocess_and_score(infer_msd_maps(m_cnn, te_cl, te_ch, device), U, top_ratio=args.top_ratio)
            ckpt["ablation_cnn_backbone"][cat] = U.avaliar_categoria(rot, sc_c, masc, mp_c)
            del m_cnn, tr_cl, tr_ch, va_cl, va_ch, te_cl, te_ch; gc.collect(); torch.cuda.empty_cache()

            rna, rnj, rcn = ckpt["ablation_no_attn"][cat], ckpt["ablation_no_jitter"][cat], ckpt["ablation_cnn_backbone"][cat]
            print(f"  [No-Attn Conv ] img={rna['img_auroc']:6.2f} | px={rna['px_auroc']:6.2f} | pro={rna['au_pro']:6.2f} | val_cos={info_na['best_val_cos']:.4f}", flush=True)
            print(f"  [No-Jitter/Msk] img={rnj['img_auroc']:6.2f} | px={rnj['px_auroc']:6.2f} | pro={rnj['au_pro']:6.2f} | val_cos={info_nj['best_val_cos']:.4f}", flush=True)
            print(f"  [CNN ResNet34 ] img={rcn['img_auroc']:6.2f} | px={rcn['px_auroc']:6.2f} | pro={rcn['au_pro']:6.2f} | val_cos={info_cnn['best_val_cos']:.4f}", flush=True)
            _save_json(ckpt_path, ckpt)

    print("\n================ RESUMO FINAL (MÉDIA VisA 12 CATEGORIAS) ================", flush=True)
    for label, key in [
        ("DINO-MSD (Solução TP2 Completa)", "dinomsd_full"),
        ("Ablação: DINOv2 Congelado (k-NN)", "ablation_frozen_knn"),
        ("Ablação: Sem Autoatenção (Conv)", "ablation_no_attn"),
        ("Ablação: Sem Jitter/Masking", "ablation_no_jitter"),
        ("Ablação: Backbone CNN (ResNet-34)", "ablation_cnn_backbone"),
    ]:
        d = ckpt.get(key, {})
        if len(d) == 12:
            mi = np.mean([v["img_auroc"] for v in d.values()])
            mp = np.mean([v["px_auroc"] for v in d.values()])
            mpr = np.mean([v["au_pro"] for v in d.values()])
            print(f"  {label:36s} | Img={mi:6.2f}% | Px={mp:6.2f}% | PRO={mpr:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
