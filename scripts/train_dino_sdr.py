"""
train_dino_sdr.py — DINO-SDR: Multi-Scale Hierarchical Synthetic-Defect Restorative Transformer
+ Val-Calibrated Adapted Prototype Fusion (BCC406 TP2 - Trilha A - DECOM/UFOP)

Autores: Jordan Correa e Tommy Rodriguez

Conformidade estrita (TP2):
- O1 (Transformer): Backbone DINOv2 ViT-B/14-reg (LVD-142M, sem dados de anomalias) em 448x448
  sem recorte (100% da imagem, grade 32x32) + Decodificador Transformer Hierárquico de 3 blocos
  (Blocos 0-1: Atenção Global Linear ELU+1 não-focalizante; Bloco 2: Multi-Head FlashAttention2).
- O2 (Treinado por nós): Decodificador Transformer restaurador + Adaptador Residual de Protótipos
  treinados com retropropagação sobre imagens normais de `train` (700 passos por categoria).
- R1/R2 (One-Class estrito): Treino, seleção de hiperparâmetros (alpha, top_ratio) e calibração
  de cauda superior (q50 / q99.5) usam EXCLUSIVAMENTE `train` e `val` normais. O `test` é avaliado
  uma única vez ao final, exclusivamente via `tp1_utils.avaliar_categoria`.
- R3 (Anomalias sintéticas): Síntese realista em espaço RGB (máscaras suaves + CutPaste / manchas /
  riscos finos) propagada pelo DINOv2 + mascaramento espacial em blocos (2x2).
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
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# =============================================================================
# 1. Reprodutibilidade, Gaussian rápido e Anomalias Sintéticas RGB (R3)
# =============================================================================

def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _cv_gauss(arr: np.ndarray, sigma: float) -> np.ndarray:
    k = max(3, int(round(sigma * 4.0)) | 1)
    return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)


def _random_smooth_mask(h: int, w: int, rng: np.random.Generator,
                        min_area_frac: float = 0.003,
                        max_area_frac: float = 0.09) -> np.ndarray:
    for _ in range(10):
        gh = int(rng.choice([4, 6, 8, 12]))
        gw = int(rng.choice([4, 6, 8, 12]))
        low = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        up = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        up = _cv_gauss(up, sigma=float(rng.uniform(3.0, 11.0)))
        thr = np.quantile(up, 1.0 - float(rng.uniform(min_area_frac, max_area_frac)))
        mask = (up >= thr).astype(np.float32)
        num_cc, labels = cv2.connectedComponents((mask > 0.5).astype(np.uint8))
        if num_cc > 1:
            keep = rng.choice(np.arange(1, num_cc), size=min(int(rng.integers(1, 3)), num_cc - 1), replace=False)
            mask = np.isin(labels, keep).astype(np.float32)
            if 0.001 <= mask.mean() <= 0.16:
                return mask
    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = int(rng.integers(w // 6, 5 * w // 6)), int(rng.integers(h // 6, 5 * h // 6))
    ax, ay = int(rng.integers(max(4, w // 32), w // 8)), int(rng.integers(max(4, h // 32), h // 8))
    cv2.ellipse(mask, (cx, cy), (ax, ay), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    return mask


def synthesize_rgb_defect(img_np: np.ndarray, donor_np: np.ndarray,
                          rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    h, w, _ = img_np.shape
    mode = int(rng.choice([0, 1, 2], p=[0.45, 0.30, 0.25]))
    out = img_np.astype(np.float32).copy()

    if mode == 2 and rng.random() < 0.55:
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(int(rng.integers(1, 4))):
            x1, y1 = int(rng.integers(w // 10, 9 * w // 10)), int(rng.integers(h // 10, 9 * h // 10))
            dx, dy = int(rng.integers(-w // 5, w // 5)), int(rng.integers(-h // 5, h // 5))
            x2, y2 = int(np.clip(x1 + dx, 0, w - 1)), int(np.clip(y1 + dy, 0, h - 1))
            cv2.line(mask, (x1, y1), (x2, y2), 1.0, int(rng.integers(2, max(4, h // 48))))
    else:
        mask = _random_smooth_mask(h, w, rng)

    soft = _cv_gauss(mask, sigma=1.2)
    soft = np.clip(soft / (soft.max() + 1e-6), 0.0, 1.0)[..., None]

    if mode == 0:
        src = donor_np.astype(np.float32) if rng.random() < 0.5 else img_np.astype(np.float32)
        src = np.rot90(src, k=int(rng.integers(1, 4)))
        if src.shape[:2] != (h, w):
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
        src = np.roll(np.roll(src, int(rng.integers(0, h)), axis=0), int(rng.integers(0, w)), axis=1)
        gain = rng.uniform(0.65, 1.45, size=(1, 1, 3)).astype(np.float32)
        src = np.clip(src * gain + rng.uniform(-25, 25, size=(1, 1, 3)), 0, 255)
        alpha = float(rng.uniform(0.75, 1.0)) * soft
        out = (1.0 - alpha) * out + alpha * src
    elif mode == 1:
        tint = rng.uniform(0, 255, size=(1, 1, 3)).astype(np.float32)
        gain = rng.uniform(0.35, 1.85, size=(1, 1, 3)).astype(np.float32)
        distorted = np.clip(out * gain * 0.5 + tint * 0.5, 0, 255)
        alpha = float(rng.uniform(0.55, 0.95)) * soft
        out = (1.0 - alpha) * out + alpha * distorted
    else:
        if rng.random() < 0.5:
            distorted = np.clip(out + rng.normal(0.0, float(rng.uniform(35.0, 85.0)), size=out.shape), 0, 255)
        else:
            ksize = int(rng.choice([9, 15, 21]))
            distorted = np.clip(cv2.GaussianBlur(out, (ksize, ksize), 0) * float(rng.uniform(0.5, 1.4)), 0, 255)
        alpha = float(rng.uniform(0.70, 1.0)) * soft
        out = (1.0 - alpha) * out + alpha * distorted

    return np.clip(out, 0, 255).astype(np.uint8), (mask > 0.25).astype(np.float32)


# =============================================================================
# 2. Extratores Multi-Escala (DINOv2-ViT-B/14-reg & Ablação CNN ResNet-34)
# =============================================================================

class DINOv2MultiScaleExtractor(nn.Module):
    def __init__(self, model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
                 img_size: int = 448,
                 low_layers: Tuple[int, ...] = (2, 3, 4, 5),
                 high_layers: Tuple[int, ...] = (6, 7, 8, 9)):
        super().__init__()
        import timm
        self.img_size = img_size
        self.low_layers = list(low_layers)
        self.high_layers = list(high_layers)
        self.all_layers = sorted(set(self.low_layers + self.high_layers))
        self.vit = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.embed_dim = self.vit.embed_dim
        self.dim_low = self.embed_dim
        self.dim_high = self.embed_dim
        self.patch_size = self.vit.patch_embed.patch_size[0]
        self.grid_size = img_size // self.patch_size

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.vit.forward_intermediates(
            x, indices=self.all_layers, norm=True, output_fmt="NLC", intermediates_only=True
        )
        fmap = {idx: F.layer_norm(f.float(), (f.shape[-1],)) for idx, f in zip(self.all_layers, feats)}
        f_low = torch.stack([fmap[i] for i in self.low_layers], dim=0).mean(dim=0)
        f_high = torch.stack([fmap[i] for i in self.high_layers], dim=0).mean(dim=0)
        return f_low, f_high


class ResNet34MultiScaleExtractor(nn.Module):
    """Backbone CNN congelado (ResNet-34 ImageNet) para ablação justa Backbone CNN vs Transformer (O1)."""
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
        f_low = F.layer_norm(f2.flatten(2).transpose(1, 2).float(), (self.dim_low,))
        f_high = F.layer_norm(f3.flatten(2).transpose(1, 2).float(), (self.dim_high,))
        return f_low, f_high


# =============================================================================
# 3. Arquitetura Treinada: DINO-SDR (Hierarchical Restorative Transformer + Adapter)
# =============================================================================

class TransformerDecoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.5,
                 drop: float = 0.05, non_focusing: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.non_focusing = non_focusing
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.non_focusing:
            qf = F.elu(q.float()) + 1.0
            kf = F.elu(k.float()) + 1.0
            vf = v.float()
            kv = torch.matmul(kf.transpose(-2, -1), vf)
            z = 1.0 / (torch.matmul(qf, kf.sum(dim=-2, keepdim=True).transpose(-2, -1)) + 1e-5)
            attn_out = (torch.matmul(qf, kv) * z).to(x.dtype)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.drop.p if self.training else 0.0
            )
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        x = x + self.drop(self.proj(attn_out))
        x = x + self.mlp(self.norm2(x))
        return x


class LocalConvMLPBlock(nn.Module):
    """Bloco puramente convolucional local (Depthwise 3x3 + Pointwise MLP, ZERO autoatenção) para ablação O1."""
    def __init__(self, dim: int, grid_size: int = 32, mlp_ratio: float = 2.5, drop: float = 0.05):
        super().__init__()
        self.grid_size = grid_size
        self.norm1 = nn.LayerNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pw1 = nn.Linear(dim, dim)
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        g = self.grid_size
        h = self.norm1(x)
        h = self.pw1(h).transpose(1, 2).reshape(B, C, g, g)
        h = self.dwconv(h).flatten(2).transpose(1, 2)
        x = x + self.drop(self.pw2(h))
        x = x + self.mlp(self.norm2(x))
        return x


class DINO_SDR(nn.Module):
    """
    Multi-Scale Hierarchical Synthetic-Defect Restorative Transformer + Residual Prototype Adapter.
    - Quando dim_low == dim_high (DINOv2: 768), funde 0.5*(F_low + F_high) -> 768 sem perda de posto.
    - Quando dim_low != dim_high (ablação CNN: 128 + 256), concatena -> 384.
    - Hierarquia reversa de restauração: Bloco 0 prediz F_high (semântico), Bloco 2 prediz F_low (textura fina).
    """
    def __init__(self, dim_low: int, dim_high: int, grid_size: int = 32,
                 hidden_dim: int = 512, depth: int = 3, num_heads: int = 8,
                 use_attention: bool = True):
        super().__init__()
        self.dim_low = dim_low
        self.dim_high = dim_high
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        self.use_attention = use_attention
        self.same_dim = (dim_low == dim_high)
        in_dim = dim_low if self.same_dim else (dim_low + dim_high)

        self.bottleneck = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        if use_attention:
            self.blocks = nn.ModuleList([
                TransformerDecoderBlock(hidden_dim, num_heads=num_heads, mlp_ratio=2.5, drop=0.05, non_focusing=(b < 2))
                for b in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                LocalConvMLPBlock(hidden_dim, grid_size=grid_size, mlp_ratio=2.5, drop=0.05)
                for _ in range(depth)
            ])

        self.norm_h = nn.LayerNorm(hidden_dim)
        self.norm_l = nn.LayerNorm(hidden_dim)
        self.head_high = nn.Linear(hidden_dim, dim_high)
        self.head_low = nn.Linear(hidden_dim, dim_low)

        self.proto_dim = in_dim
        self.adapter = nn.Sequential(
            nn.LayerNorm(self.proto_dim),
            nn.Linear(self.proto_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.proto_dim),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.adapter_scale = nn.Parameter(torch.tensor(0.20))

    def base_proto(self, fl: torch.Tensor, fh: torch.Tensor) -> torch.Tensor:
        if self.same_dim:
            return F.normalize(0.5 * F.normalize(fl, dim=-1) + 0.5 * F.normalize(fh, dim=-1), dim=-1)
        return F.normalize(torch.cat([F.normalize(fl, dim=-1), F.normalize(fh, dim=-1)], dim=-1), dim=-1)

    def adapt_tokens(self, fl: torch.Tensor, fh: torch.Tensor) -> torch.Tensor:
        b = self.base_proto(fl, fh)
        return F.normalize(b + self.adapter_scale * self.adapter(b), dim=-1)

    def forward(self, fl: torch.Tensor, fh: torch.Tensor, block_mask_ratio: float = 0.0):
        x = (0.5 * (fl + fh)) if self.same_dim else torch.cat([fl, fh], dim=-1)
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


# =============================================================================
# 4. Perdas, k-NN em Blocos GPU e Calibração de Cauda em `val` (Regra R1)
# =============================================================================

def hard_mining_restoration_loss(rec: torch.Tensor, target: torch.Tensor,
                                 syn_mask: torch.Tensor = None,
                                 p_hard: float = 0.85, easy_factor: float = 0.15) -> torch.Tensor:
    cos_dist = 1.0 - F.cosine_similarity(rec.float(), target.detach().float(), dim=-1)
    with torch.no_grad():
        if p_hard > 0.01:
            flat = cos_dist.reshape(-1)
            idx_thr = min(flat.numel() - 1, int(flat.numel() * p_hard))
            thr = torch.sort(flat)[0][idx_thr]
            weights = torch.where(cos_dist >= thr, torch.ones_like(cos_dist), torch.full_like(cos_dist, easy_factor))
        else:
            weights = torch.ones_like(cos_dist)
        if syn_mask is not None:
            weights = weights + 2.5 * syn_mask
    return (cos_dist * weights).mean()


def synthetic_repulsion_loss(rec: torch.Tensor, target_clean: torch.Tensor,
                             inp_corrupt: torch.Tensor, syn_mask: torch.Tensor,
                             margin: float = 0.12) -> torch.Tensor:
    if syn_mask.sum() < 1.0:
        return rec.new_tensor(0.0)
    rc, tc, ic = rec.float(), target_clean.detach().float(), inp_corrupt.detach().float()
    cos_clean = F.cosine_similarity(rc, tc, dim=-1)
    cos_corrupt = F.cosine_similarity(rc, ic, dim=-1)
    valid = syn_mask * ((1.0 - F.cosine_similarity(tc, ic, dim=-1)) > 0.03).float()
    if valid.sum() < 1.0:
        return rec.new_tensor(0.0)
    return (F.relu(cos_corrupt - cos_clean + margin) * valid).sum() / (valid.sum() + 1e-6)


def adapter_contrastive_loss(z_clean: torch.Tensor, z_corrupt: torch.Tensor,
                             syn_mask: torch.Tensor, margin: float = 0.45) -> torch.Tensor:
    cos_sim = F.cosine_similarity(z_clean.float(), z_corrupt.float(), dim=-1)
    norm_mask = 1.0 - syn_mask
    loss_pos = ((1.0 - cos_sim) * norm_mask).sum() / (norm_mask.sum() + 1e-6)
    loss_neg = (F.relu(cos_sim - (1.0 - margin)) * syn_mask).sum() / (syn_mask.sum() + 1e-6) if syn_mask.sum() >= 1.0 else z_clean.new_tensor(0.0)
    return loss_pos + 1.5 * loss_neg


@torch.no_grad()
def build_coreset_memory(tokens: torch.Tensor, max_tokens: int = 120000, seed: int = 42) -> torch.Tensor:
    flat = tokens.reshape(-1, tokens.shape[-1])
    total = flat.shape[0]
    if total <= max_tokens:
        return F.normalize(flat.float(), dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(total, generator=g)[:max_tokens]
    return F.normalize(flat[idx].float(), dim=-1)


@torch.no_grad()
def knn_cosine_maps(query_tokens: torch.Tensor, bank: torch.Tensor,
                    k: int = 3, chunk_q: int = 4096, chunk_b: int = 32768,
                    device: str = "cuda") -> np.ndarray:
    N_img, N_p, D = query_tokens.shape
    grid = int(math.isqrt(N_p))
    q_all = F.normalize(query_tokens.reshape(-1, D).float(), dim=-1)
    b_dev = bank.to(device=device, dtype=torch.float16)

    out_dists = np.zeros(N_img * N_p, dtype=np.float32)
    for start in range(0, q_all.shape[0], chunk_q):
        end = min(start + chunk_q, q_all.shape[0])
        q_chunk = q_all[start:end].to(device=device, dtype=torch.float16)
        top_sims = None
        for b0 in range(0, b_dev.shape[0], chunk_b):
            b1 = min(b0 + chunk_b, b_dev.shape[0])
            sims = torch.matmul(q_chunk, b_dev[b0:b1].T)
            local_top = torch.topk(sims, k=min(k, sims.shape[1]), dim=1).values
            if top_sims is None:
                top_sims = local_top
            else:
                top_sims = torch.topk(torch.cat([top_sims, local_top], dim=1), k=k, dim=1).values
        d = (1.0 - top_sims.float()).mean(dim=1).clamp(min=0.0)
        out_dists[start:end] = d.cpu().numpy()
    return out_dists.reshape(N_img, grid, grid)


def robust_val_calibrate(val_maps: np.ndarray, target_maps: np.ndarray) -> np.ndarray:
    """Calibração robusta de cauda superior ESTRITAMENTE em `val` normal (Regra R1)."""
    q50 = float(np.quantile(val_maps, 0.50))
    q995 = float(np.quantile(val_maps, 0.995))
    return (target_maps - q50) / max(q995 - q50, 1e-4)


@torch.no_grad()
def extract_split_features(extractor: nn.Module, amostras: list, img_size: int,
                           device: str, batch_size: int = 32,
                           make_synthetic: bool = False, seed: int = 42) -> Dict[str, torch.Tensor]:
    from PIL import Image
    grid = extractor.grid_size
    n = len(amostras)

    def _load_one(path):
        im = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs_rgb = list(ex.map(_load_one, [a.imagem for a in amostras]))

    mean_t = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std_t = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16

    def _run_batches(np_list):
        lows, highs = [], []
        for i in range(0, len(np_list), batch_size):
            arr = np.stack(np_list[i:i + batch_size], axis=0)
            batch = torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            batch = (batch - mean_t) / std_t
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=amp_dtype):
                fl, fh = extractor(batch)
            lows.append(fl.cpu().half())
            highs.append(fh.cpu().half())
        return torch.cat(lows, dim=0), torch.cat(highs, dim=0)

    f_low, f_high = _run_batches(imgs_rgb)
    out = {"f_low": f_low, "f_high": f_high}

    if make_synthetic:
        rng = np.random.default_rng(seed)
        syn_imgs, syn_masks = [], []
        for idx in range(n):
            donor_idx = int(rng.integers(0, n))
            s_img, s_mask = synthesize_rgb_defect(imgs_rgb[idx], imgs_rgb[donor_idx], rng)
            syn_imgs.append(s_img)
            m_grid = F.adaptive_max_pool2d(torch.from_numpy(s_mask)[None, None], (grid, grid))[0, 0]
            syn_masks.append(m_grid.reshape(-1))
        s_low, s_high = _run_batches(syn_imgs)
        out["syn_low"] = s_low
        out["syn_high"] = s_high
        out["syn_mask"] = torch.stack(syn_masks, dim=0).float()

    return out


# =============================================================================
# 5. Treinamento por Passos Fixos (convergência uniforme em todas as 12 categorias)
# =============================================================================

def train_category_model(
    tr_feats: Dict[str, torch.Tensor],
    va_feats: Dict[str, torch.Tensor],
    dim_low: int,
    dim_high: int,
    grid_size: int,
    device: str,
    use_attention: bool = True,
    use_synthetic: bool = True,
    train_adapter: bool = True,
    total_steps: int = 700,
    batch_size: int = 16,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Tuple[DINO_SDR, Dict]:
    set_all_seeds(seed)
    hdim = 512 if dim_low >= 512 else 256
    nheads = 8 if hdim == 512 else 4
    model = DINO_SDR(
        dim_low=dim_low, dim_high=dim_high, grid_size=grid_size,
        hidden_dim=hdim, depth=3, num_heads=nheads, use_attention=use_attention
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.04)
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Move tensores para GPU em bf16/fp16 (L4 24GB -> zero gargalo CPU-GPU)
    gpu_cache = False
    if device.startswith("cuda"):
        free_b, _ = torch.cuda.mem_get_info()
        need_b = tr_feats["f_low"].numel() * 2 * (4 if use_synthetic else 2) + va_feats["f_low"].numel() * 4
        if free_b > need_b + 3 * (1024 ** 3):
            gpu_cache = True
    if gpu_cache:
        tr_fl = tr_feats["f_low"].to(device, dtype=amp_dtype)
        tr_fh = tr_feats["f_high"].to(device, dtype=amp_dtype)
        va_fl = va_feats["f_low"].to(device, dtype=amp_dtype)
        va_fh = va_feats["f_high"].to(device, dtype=amp_dtype)
        if use_synthetic:
            tr_sl = tr_feats["syn_low"].to(device, dtype=amp_dtype)
            tr_sh = tr_feats["syn_high"].to(device, dtype=amp_dtype)
            tr_sm = tr_feats["syn_mask"].to(device, dtype=torch.float32)

    n_tr = tr_feats["f_low"].shape[0]
    best_val_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": []}

    t0 = time.time()
    running = []
    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), device=device if gpu_cache else "cpu")
        if gpu_cache:
            fl_c, fh_c = tr_fl[idx], tr_fh[idx]
        else:
            fl_c = tr_feats["f_low"][idx].to(device, dtype=amp_dtype, non_blocking=True)
            fh_c = tr_feats["f_high"][idx].to(device, dtype=amp_dtype, non_blocking=True)

        p_hm = min(0.85 * step / max(1, int(total_steps * 0.30)), 0.85)
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if not use_synthetic:
                rl, rh, bm = model(fl_c, fh_c, block_mask_ratio=0.10)
                loss = 0.5 * hard_mining_restoration_loss(rl, fl_c, syn_mask=bm, p_hard=p_hm, easy_factor=0.15) + \
                       0.5 * hard_mining_restoration_loss(rh, fh_c, syn_mask=bm, p_hard=p_hm, easy_factor=0.15)
            else:
                if gpu_cache:
                    fl_s, fh_s, sm = tr_sl[idx], tr_sh[idx], tr_sm[idx]
                else:
                    fl_s = tr_feats["syn_low"][idx].to(device, dtype=amp_dtype, non_blocking=True)
                    fh_s = tr_feats["syn_high"][idx].to(device, dtype=amp_dtype, non_blocking=True)
                    sm = tr_feats["syn_mask"][idx].to(device, dtype=torch.float32, non_blocking=True)

                use_syn = (torch.rand(batch_size, 1, 1, device=device) < 0.35)
                fl_in = torch.where(use_syn, fl_s, fl_c)
                fh_in = torch.where(use_syn, fh_s, fh_c)
                eff_m = torch.where(use_syn.squeeze(-1), sm, torch.zeros_like(sm))

                rl, rh, bm = model(fl_in, fh_in, block_mask_ratio=0.10)
                tot_m = torch.clamp(eff_m + (bm if bm is not None else 0.0), 0.0, 1.0)
                loss_rest = 0.5 * hard_mining_restoration_loss(rl, fl_c, syn_mask=tot_m, p_hard=p_hm, easy_factor=0.15) + \
                            0.5 * hard_mining_restoration_loss(rh, fh_c, syn_mask=tot_m, p_hard=p_hm, easy_factor=0.15)
                loss_rep = 0.5 * synthetic_repulsion_loss(rl, fl_c, fl_in, eff_m, margin=0.12) + \
                           0.5 * synthetic_repulsion_loss(rh, fh_c, fh_in, eff_m, margin=0.12)
                loss = loss_rest + 0.20 * loss_rep
                if train_adapter:
                    z_c = model.adapt_tokens(fl_c, fh_c)
                    z_s = model.adapt_tokens(fl_s, fh_s)
                    loss = loss + 0.15 * adapter_contrastive_loss(z_c, z_s, sm, margin=0.45)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        running.append(float(loss.item()))

        if step % 100 == 0 or step == total_steps:
            history["train_loss"].append((step, float(np.mean(running))))
            running = []
            model.eval()
            with torch.no_grad():
                v_losses = []
                n_va = va_feats["f_low"].shape[0]
                for j in range(0, n_va, 32):
                    if gpu_cache:
                        vfl, vfh = va_fl[j:j + 32], va_fh[j:j + 32]
                    else:
                        vfl = va_feats["f_low"][j:j + 32].to(device, dtype=amp_dtype)
                        vfh = va_feats["f_high"][j:j + 32].to(device, dtype=amp_dtype)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        rvl, rvh, _ = model(vfl, vfh, block_mask_ratio=0.0)
                        vl = 0.5 * (1.0 - F.cosine_similarity(rvl.float(), vfl.float(), dim=-1)).mean() + \
                             0.5 * (1.0 - F.cosine_similarity(rvh.float(), vfh.float(), dim=-1)).mean()
                    v_losses.append(float(vl.item()))
                val_loss = float(np.mean(v_losses))
                history["val_loss"].append((step, val_loss))
                if step >= int(total_steps * 0.60) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if gpu_cache:
        del tr_fl, tr_fh, va_fl, va_fh
        if use_synthetic:
            del tr_sl, tr_sh, tr_sm
        torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {"train_sec": round(time.time() - t0, 2), "best_val_loss": round(best_val_loss, 5), "history": history}


@torch.no_grad()
def compute_restoration_maps(model: DINO_SDR, feats: Dict[str, torch.Tensor],
                             device: str, batch_size: int = 32, use_syn_key: bool = False) -> np.ndarray:
    model.eval()
    k_l, k_h = ("syn_low", "syn_high") if use_syn_key else ("f_low", "f_high")
    fl_all, fh_all = feats[k_l], feats[k_h]
    grid = model.grid_size
    amp_dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.startswith("cuda")

    maps = []
    for i in range(0, fl_all.shape[0], batch_size):
        fl = fl_all[i:i + batch_size].to(device, dtype=amp_dtype)
        fh = fh_all[i:i + batch_size].to(device, dtype=amp_dtype)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            rl, rh, _ = model(fl, fh, block_mask_ratio=0.0)
            d = 0.5 * (1.0 - F.cosine_similarity(rl.float(), fl.float(), dim=-1)) + \
                0.5 * (1.0 - F.cosine_similarity(rh.float(), fh.float(), dim=-1))
        maps.append(d.reshape(-1, grid, grid).cpu().numpy())
    return np.concatenate(maps, axis=0).astype(np.float32)


@torch.no_grad()
def compute_adapted_tokens(model: DINO_SDR, feats: Dict[str, torch.Tensor],
                           device: str, batch_size: int = 32,
                           use_syn_key: bool = False, use_adapter: bool = True) -> torch.Tensor:
    model.eval()
    k_l, k_h = ("syn_low", "syn_high") if use_syn_key else ("f_low", "f_high")
    fl_all, fh_all = feats[k_l], feats[k_h]
    outs = []
    for i in range(0, fl_all.shape[0], batch_size):
        fl = fl_all[i:i + batch_size].to(device, dtype=torch.float32)
        fh = fh_all[i:i + batch_size].to(device, dtype=torch.float32)
        z = model.adapt_tokens(fl, fh) if use_adapter else model.base_proto(fl, fh)
        outs.append(z.cpu().half())
    return torch.cat(outs, dim=0)


def postprocess_and_score(raw_maps: np.ndarray, U, top_ratio: float = 0.005,
                          sigma: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    maps_256 = U.mapa_para_eval(raw_maps)
    smooth = np.empty_like(maps_256, dtype=np.float32)
    for i in range(maps_256.shape[0]):
        smooth[i] = _cv_gauss(maps_256[i], sigma=sigma)
    flat = smooth.reshape(smooth.shape[0], -1)
    k = max(1, int(flat.shape[1] * top_ratio))
    part = np.partition(flat, -k, axis=1)[:, -k:]
    return part.mean(axis=1).astype(np.float64), smooth


# =============================================================================
# 6. Pipeline Principal (val_calibration | main | ablations)
# =============================================================================

def _load_ckpt(path: str) -> Dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save_ckpt(path: str, data: Dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--phase", type=str, default="main", choices=["val_calibration", "main", "ablations"])
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.60)
    parser.add_argument("--top_ratio", type=float, default=0.005)
    parser.add_argument("--knn_k", type=int, default=3)
    parser.add_argument("--max_bank", type=int, default=120000)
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
    print(f"=== DINO-SDR | phase={args.phase} | gpu={gpu_name} | img={args.img_size} | steps={args.steps} ===", flush=True)

    set_all_seeds(args.seed)
    extractor = DINOv2MultiScaleExtractor(img_size=args.img_size).to(device)
    dim_l, dim_h, grid = extractor.dim_low, extractor.dim_high, extractor.grid_size

    dm = DINO_SDR(dim_l, dim_h, grid, hidden_dim=512, depth=3, num_heads=8, use_attention=True)
    dn = DINO_SDR(dim_l, dim_h, grid, hidden_dim=512, depth=3, num_heads=8, use_attention=False)
    n_params_bb = sum(p.numel() for p in extractor.parameters())
    n_params_tr = sum(p.numel() for p in dm.parameters() if p.requires_grad)
    n_params_na = sum(p.numel() for p in dn.parameters() if p.requires_grad)
    del dm, dn
    print(f"Params: DINOv2-B/14-reg={n_params_bb/1e6:.2f}M | DINO-SDR trainable={n_params_tr/1e6:.2f}M | No-Attn={n_params_na/1e6:.2f}M", flush=True)

    # -------------------------------------------------------------------------
    # Fase 1: Calibração ESTRITA no split `val` normal vs `val` sintética (R1)
    # -------------------------------------------------------------------------
    if args.phase == "val_calibration":
        cal_cats = ["candle", "macaroni2", "pcb1"]
        grid_alphas = [0.0, 0.40, 0.55, 0.65, 0.80, 1.0]
        grid_tops = [0.0025, 0.005, 0.01]
        scores_grid = {(a, t): [] for a in grid_alphas for t in grid_tops}

        for cat in cal_cats:
            tr_am = U.listar_amostras(args.raiz, "visa", cat, "train")
            va_am = U.listar_amostras(args.raiz, "visa", cat, "val")
            tr_f = extract_split_features(extractor, tr_am, args.img_size, device, make_synthetic=True, seed=args.seed)
            va_f = extract_split_features(extractor, va_am, args.img_size, device, make_synthetic=True, seed=args.seed + 777)

            model, info = train_category_model(
                tr_f, va_f, dim_l, dim_h, grid, device,
                use_attention=True, use_synthetic=True, train_adapter=True,
                total_steps=600, batch_size=args.batch_size, seed=args.seed
            )
            r_va_c = compute_restoration_maps(model, va_f, device, use_syn_key=False)
            r_va_s = compute_restoration_maps(model, va_f, device, use_syn_key=True)
            tr_tok = compute_adapted_tokens(model, tr_f, device, use_adapter=True)
            va_tok_c = compute_adapted_tokens(model, va_f, device, use_adapter=True, use_syn_key=False)
            va_tok_s = compute_adapted_tokens(model, va_f, device, use_adapter=True, use_syn_key=True)
            bank = build_coreset_memory(tr_tok, max_tokens=args.max_bank, seed=args.seed)
            p_va_c = knn_cosine_maps(va_tok_c, bank, k=args.knn_k, device=device)
            p_va_s = knn_cosine_maps(va_tok_s, bank, k=args.knn_k, device=device)

            y_val_syn = np.concatenate([np.zeros(len(va_am), dtype=int), np.ones(len(va_am), dtype=int)])
            r_all = robust_val_calibrate(r_va_c, np.concatenate([r_va_c, r_va_s], axis=0))
            p_all = robust_val_calibrate(p_va_c, np.concatenate([p_va_c, p_va_s], axis=0))

            for a in grid_alphas:
                fused = a * r_all + (1.0 - a) * p_all
                for t in grid_tops:
                    sc, _ = postprocess_and_score(fused, U, top_ratio=t)
                    scores_grid[(a, t)].append(100.0 * U.auroc_imagem(y_val_syn, sc))
            print(f"[VAL-CAL] {cat:10s} train={info['train_sec']:.1f}s | best_val_cos={info['best_val_loss']:.5f}", flush=True)
            del tr_f, va_f, model, bank
            gc.collect(); torch.cuda.empty_cache()

        best_cfg, best_val = None, -1.0
        cal_report = {}
        print("\n=== Calibração Val Normal vs Val Sintética (ZERO uso de test) ===", flush=True)
        for (a, t), vals in sorted(scores_grid.items()):
            m = float(np.mean(vals))
            cal_report[f"alpha={a}_top={t}"] = {"mean_val_syn_auroc": round(m, 3), "per_cat": [round(v, 2) for v in vals]}
            print(f"  alpha={a:.2f} | top={t:.4f} -> Val-Syn Img AUROC = {m:.2f}%  {np.round(vals, 2)}", flush=True)
            if m > best_val:
                best_val = m
                best_cfg = {"alpha": a, "top_ratio": t, "mean_val_syn_auroc": round(m, 3)}
        _save_ckpt(os.path.join(args.out_dir, "val_calibration.json"), {"best": best_cfg, "grid": cal_report})
        print("BEST VAL CONFIG:", best_cfg, flush=True)
        return

    ckpt_path = os.path.join(args.out_dir, "dinosdr_results.json")
    hist_path = os.path.join(args.out_dir, "dinosdr_histories.json")
    ckpt = _load_ckpt(ckpt_path)
    ckpt.setdefault("config", vars(args))
    ckpt["gpu"] = gpu_name
    ckpt["params"] = {"backbone_dinov2_b14_reg": n_params_bb, "dino_sdr_trainable": n_params_tr, "no_attn_trainable": n_params_na}
    for key in ("dinosdr_full", "dinosdr_rest_only", "ablation_frozen_knn", "ablation_no_attn", "ablation_clean_only", "ablation_cnn_backbone", "timings"):
        ckpt.setdefault(key, {})
    histories = _load_ckpt(hist_path)

    # -------------------------------------------------------------------------
    # Fase 2: Solução Principal DINO-SDR + Restor-Only + Frozen k-NN (12 cats)
    # -------------------------------------------------------------------------
    if args.phase == "main":
        ckpt["config"] = vars(args)
        for cat in U.CATEGORIAS["visa"]:
            if cat in ckpt["dinosdr_full"] and cat in ckpt["ablation_frozen_knn"]:
                print(f"[SKIP] {cat} já concluído no checkpoint.", flush=True)
                continue
            print(f"\n==================== [MAIN] Categoria: {cat} ====================", flush=True)
            tr_am = U.listar_amostras(args.raiz, "visa", cat, "train")
            va_am = U.listar_amostras(args.raiz, "visa", cat, "val")
            te_am = U.listar_amostras(args.raiz, "visa", cat, "test")
            rotulos = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
            mascaras = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)

            t_ext = time.time()
            tr_f = extract_split_features(extractor, tr_am, args.img_size, device, make_synthetic=True, seed=args.seed)
            va_f = extract_split_features(extractor, va_am, args.img_size, device, make_synthetic=False, seed=args.seed)
            te_f = extract_split_features(extractor, te_am, args.img_size, device, make_synthetic=False, seed=args.seed)
            ext_sec = time.time() - t_ext

            model, info = train_category_model(
                tr_f, va_f, dim_l, dim_h, grid, device,
                use_attention=True, use_synthetic=True, train_adapter=True,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            histories[cat] = info["history"]

            t_inf = time.time()
            r_va = compute_restoration_maps(model, va_f, device)
            r_te = compute_restoration_maps(model, te_f, device)

            tr_tok_ad = compute_adapted_tokens(model, tr_f, device, use_adapter=True)
            va_tok_ad = compute_adapted_tokens(model, va_f, device, use_adapter=True)
            te_tok_ad = compute_adapted_tokens(model, te_f, device, use_adapter=True)
            bank_ad = build_coreset_memory(tr_tok_ad, max_tokens=args.max_bank, seed=args.seed)
            p_va = knn_cosine_maps(va_tok_ad, bank_ad, k=args.knn_k, device=device)
            p_te = knn_cosine_maps(te_tok_ad, bank_ad, k=args.knn_k, device=device)

            fused_te = args.alpha * robust_val_calibrate(r_va, r_te) + (1.0 - args.alpha) * robust_val_calibrate(p_va, p_te)
            sc_full, mp_full = postprocess_and_score(fused_te, U, top_ratio=args.top_ratio)
            inf_sec = time.time() - t_inf

            ckpt["dinosdr_full"][cat] = U.avaliar_categoria(rotulos, sc_full, mascaras, mp_full)
            np.save(os.path.join(args.out_dir, f"dinosdr_{cat}_scores.npy"), sc_full.astype(np.float32))
            np.save(os.path.join(args.out_dir, f"dinosdr_{cat}_maps.npy"), mp_full.astype(np.float16))

            sc_ro, mp_ro = postprocess_and_score(r_te, U, top_ratio=args.top_ratio)
            ckpt["dinosdr_rest_only"][cat] = U.avaliar_categoria(rotulos, sc_ro, mascaras, mp_ro)

            # Ablação O2: DINOv2 Congelado + k-NN (ZERO treino — mesma resolução e camadas)
            tr_tok_fr = compute_adapted_tokens(model, tr_f, device, use_adapter=False)
            te_tok_fr = compute_adapted_tokens(model, te_f, device, use_adapter=False)
            bank_fr = build_coreset_memory(tr_tok_fr, max_tokens=args.max_bank, seed=args.seed)
            p_te_fr = knn_cosine_maps(te_tok_fr, bank_fr, k=args.knn_k, device=device)
            sc_fr, mp_fr = postprocess_and_score(p_te_fr, U, top_ratio=args.top_ratio)
            ckpt["ablation_frozen_knn"][cat] = U.avaliar_categoria(rotulos, sc_fr, mascaras, mp_fr)

            ckpt["timings"][cat] = {
                "extract_sec": round(ext_sec, 2),
                "train_sec": info["train_sec"],
                "best_val_cos": info["best_val_loss"],
                "inference_total_sec": round(inf_sec, 2),
                "inference_ms_per_img": round(1000.0 * inf_sec / len(te_am), 2),
            }
            rf, rro, rfr = ckpt["dinosdr_full"][cat], ckpt["dinosdr_rest_only"][cat], ckpt["ablation_frozen_knn"][cat]
            print(f"  [DINO-SDR Full] img={rf['img_auroc']:6.2f} | px={rf['px_auroc']:6.2f} | pro={rf['au_pro']:6.2f} | tr={info['train_sec']:.1f}s val_cos={info['best_val_loss']:.4f}", flush=True)
            print(f"  [Restor-Only  ] img={rro['img_auroc']:6.2f} | px={rro['px_auroc']:6.2f} | pro={rro['au_pro']:6.2f}", flush=True)
            print(f"  [Frozen k-NN  ] img={rfr['img_auroc']:6.2f} | px={rfr['px_auroc']:6.2f} | pro={rfr['au_pro']:6.2f}", flush=True)

            _save_ckpt(ckpt_path, ckpt)
            _save_ckpt(hist_path, histories)
            del tr_f, va_f, te_f, model, bank_ad, bank_fr
            gc.collect(); torch.cuda.empty_cache()

        tab = U.avaliar_dataset(ckpt["dinosdr_full"], "visa")
        U.salvar_submissao([tab], os.path.join(args.out_dir, "dinosdr_visa.csv"))

    # -------------------------------------------------------------------------
    # Fase 3: Ablações O1/R3/CNN em todas as 12 categorias (No-Attn, Clean-Only, CNN)
    # -------------------------------------------------------------------------
    elif args.phase == "ablations":
        cnn_ext = ResNet34MultiScaleExtractor(img_size=256).to(device)
        for cat in U.CATEGORIAS["visa"]:
            if cat in ckpt["ablation_no_attn"] and cat in ckpt["ablation_clean_only"] and cat in ckpt["ablation_cnn_backbone"]:
                print(f"[SKIP-ABL] {cat} já concluído.", flush=True)
                continue
            print(f"\n==================== [ABL] Categoria: {cat} ====================", flush=True)
            tr_am = U.listar_amostras(args.raiz, "visa", cat, "train")
            va_am = U.listar_amostras(args.raiz, "visa", cat, "val")
            te_am = U.listar_amostras(args.raiz, "visa", cat, "test")
            rotulos = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
            mascaras = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)

            tr_f = extract_split_features(extractor, tr_am, args.img_size, device, make_synthetic=True, seed=args.seed)
            va_f = extract_split_features(extractor, va_am, args.img_size, device, make_synthetic=False, seed=args.seed)
            te_f = extract_split_features(extractor, te_am, args.img_size, device, make_synthetic=False, seed=args.seed)

            # 1) Sem Autoatenção (LocalConvMLPBlock — mesmo orçamento de passos e parâmetros, prova O1)
            m_na, info_na = train_category_model(
                tr_f, va_f, dim_l, dim_h, grid, device,
                use_attention=False, use_synthetic=True, train_adapter=False,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            sc_na, mp_na = postprocess_and_score(compute_restoration_maps(m_na, te_f, device), U, top_ratio=args.top_ratio)
            ckpt["ablation_no_attn"][cat] = U.avaliar_categoria(rotulos, sc_na, mascaras, mp_na)
            del m_na; torch.cuda.empty_cache()

            # 2) Sem Anomalias Sintéticas RGB (apenas normal + block mask, prova R3)
            m_cl, info_cl = train_category_model(
                tr_f, va_f, dim_l, dim_h, grid, device,
                use_attention=True, use_synthetic=False, train_adapter=False,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            sc_cl, mp_cl = postprocess_and_score(compute_restoration_maps(m_cl, te_f, device), U, top_ratio=args.top_ratio)
            ckpt["ablation_clean_only"][cat] = U.avaliar_categoria(rotulos, sc_cl, mascaras, mp_cl)
            del m_cl, tr_f, va_f, te_f; gc.collect(); torch.cuda.empty_cache()

            # 3) Backbone CNN (ResNet-34) no mesmo pipeline DINO-SDR (prova O1 CNN vs Transformer)
            tr_c = extract_split_features(cnn_ext, tr_am, 256, device, make_synthetic=True, seed=args.seed)
            va_c = extract_split_features(cnn_ext, va_am, 256, device, make_synthetic=False, seed=args.seed)
            te_c = extract_split_features(cnn_ext, te_am, 256, device, make_synthetic=False, seed=args.seed)
            m_cnn, _ = train_category_model(
                tr_c, va_c, cnn_ext.dim_low, cnn_ext.dim_high, cnn_ext.grid_size, device,
                use_attention=True, use_synthetic=True, train_adapter=True,
                total_steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            rc_va = compute_restoration_maps(m_cnn, va_c, device)
            rc_te = compute_restoration_maps(m_cnn, te_c, device)
            tr_tc = compute_adapted_tokens(m_cnn, tr_c, device, use_adapter=True)
            va_tc = compute_adapted_tokens(m_cnn, va_c, device, use_adapter=True)
            te_tc = compute_adapted_tokens(m_cnn, te_c, device, use_adapter=True)
            bank_c = build_coreset_memory(tr_tc, max_tokens=args.max_bank, seed=args.seed)
            pc_va = knn_cosine_maps(va_tc, bank_c, k=args.knn_k, device=device)
            pc_te = knn_cosine_maps(te_tc, bank_c, k=args.knn_k, device=device)
            fc_te = args.alpha * robust_val_calibrate(rc_va, rc_te) + (1.0 - args.alpha) * robust_val_calibrate(pc_va, pc_te)
            sc_c, mp_c = postprocess_and_score(fc_te, U, top_ratio=args.top_ratio)
            ckpt["ablation_cnn_backbone"][cat] = U.avaliar_categoria(rotulos, sc_c, mascaras, mp_c)
            del m_cnn, tr_c, va_c, te_c, bank_c; gc.collect(); torch.cuda.empty_cache()

            rna, rcl, rcn = ckpt["ablation_no_attn"][cat], ckpt["ablation_clean_only"][cat], ckpt["ablation_cnn_backbone"][cat]
            print(f"  [No-Attn Conv ] img={rna['img_auroc']:6.2f} | px={rna['px_auroc']:6.2f} | pro={rna['au_pro']:6.2f} | val_cos={info_na['best_val_loss']:.4f}", flush=True)
            print(f"  [Clean-Only Tr] img={rcl['img_auroc']:6.2f} | px={rcl['px_auroc']:6.2f} | pro={rcl['au_pro']:6.2f} | val_cos={info_cl['best_val_loss']:.4f}", flush=True)
            print(f"  [CNN ResNet34 ] img={rcn['img_auroc']:6.2f} | px={rcn['px_auroc']:6.2f} | pro={rcn['au_pro']:6.2f}", flush=True)
            _save_ckpt(ckpt_path, ckpt)

    print("\n================ RESUMO (MÉDIA VisA) ================", flush=True)
    for label, key in [
        ("DINO-SDR (Solução Completa)", "dinosdr_full"),
        ("DINO-SDR (Só Decod. Restaurador)", "dinosdr_rest_only"),
        ("Ablação: DINOv2 Congelado (k-NN)", "ablation_frozen_knn"),
        ("Ablação: Sem Autoatenção (Conv)", "ablation_no_attn"),
        ("Ablação: Sem Sintéticas RGB", "ablation_clean_only"),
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
