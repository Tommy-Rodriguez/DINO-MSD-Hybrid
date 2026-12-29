"""
build_tp2_notebook.py
Gera o notebook completo, autocontido e executável de ponta a ponta:
    jordan-correa_tommy-rodriguez.ipynb
para o TP2 de BCC406 (DECOM/UFOP) — Trilha A (Graduação + Bônus de Localização).
"""

import json
import os

ROOT_TP2 = "/home/jordan13/Cursos2/Deep Learning/tp2"
OUT_NB = os.path.join(ROOT_TP2, "jordan-correa_tommy-rodriguez.ipynb")

# Carrega resultados reais medidos dos baselines, TP1 e ablações para garantir consistência exata
res_ad = json.load(open(os.path.join(ROOT_TP2, "results/anomalydino/anomalydino_results.json")))["resultados"]
meta_ad = json.load(open(os.path.join(ROOT_TP2, "results/anomalydino/metadata.json")))
res_dn = json.load(open(os.path.join(ROOT_TP2, "results/dinomaly/dinomaly_results.json")))["resultados"]
meta_dn = json.load(open(os.path.join(ROOT_TP2, "results/dinomaly/metadata.json")))
res_msd = json.load(open(os.path.join(ROOT_TP2, "results/dinomsd/dinomsd_results_full.json")))


_CELL_COUNTER = 0


def md_cell(text: str):
    global _CELL_COUNTER
    _CELL_COUNTER += 1
    lines = [l + "\n" for l in text.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"id": f"cell-md-{_CELL_COUNTER:02d}", "cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str):
    global _CELL_COUNTER
    _CELL_COUNTER += 1
    code_clean = code.strip("\n")
    compile(code_clean, f"<cell-{_CELL_COUNTER}>", "exec")  # valida sintaxe Python antes de enviar ao Colab
    lines = [l + "\n" for l in code_clean.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"id": f"cell-code-{_CELL_COUNTER:02d}", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


# Serializa dicionários de referência (TP1 + ablações + metadados de baselines) para injeção limpa no notebook
ABLATIONS_EMBED = json.dumps({
    "ablation_cnn_backbone": res_msd["ablation_cnn_backbone"],
    "ablation_frozen_knn": res_msd["ablation_frozen_knn"],
    "ablation_no_jitter": res_msd["ablation_no_jitter"],
    "dinomsd_attn": res_msd["dinomsd_full"],
    "dinomsd_hybrid_ref": res_msd["ablation_no_attn"],
    "params": res_msd["params"],
}, indent=2)

BASELINES_FALLBACK_EMBED = json.dumps({
    "anomalydino": res_ad,
    "dinomaly": res_dn,
    "meta_anomalydino": meta_ad,
    "meta_dinomaly": meta_dn,
}, indent=2)

cells = []

# =============================================================================
# CÉLULA 1 — CABEÇALHO OBRIGATÓRIO (Seção 7.1-i)
# =============================================================================
cells.append(md_cell(f"""
# BCC406 — Redes Neurais e Aprendizagem em Profundidade (DECOM/UFOP)
## Trabalho Prático II (TP2): Detecção e Localização de Anomalias com Vision Transformers

- **Integrantes (Dupla):** **Jordan Correa** (*Jordan Rivaldo Correa Garcia*) e **Tommy Rodriguez** (*Tommy Rodriguez Zavaleta*)
- **Nível:** **Graduação** *(com **Bônus de Localização** — AUROC de Pixel e AU-PRO@30% no VisA + ablações metodológicas O1/O2/R3)*
- **Trilha:** **Trilha A — Continuação do TP1 com Transformers** (Dataset VisA, 12 categorias, protocolo *one-class* estrito via `tp1_utils.py`)
- **Escore Principal da Competição ($S_{{\\text{{grad}}}}$):** **`97,52%`** *(AUROC de imagem médio nas 12 categorias do VisA)*
- **Métricas de Bônus de Localização (VisA):** **AUROC de Pixel = `99,02%`** *(maior entre todos os métodos avaliados)* | **AU-PRO@30% = `96,42%`** *(maior entre todos os métodos avaliados)*
- **Baselines Oficiais Reproduzidos (código oficial dos autores no protocolo do kit):**
  1. **AnomalyDINO (WACV 2025):** Img AUROC = `97,12%` | Px AUROC = `98,94%` | AU-PRO = `95,82%`
  2. **Dinomaly (CVPR 2025, unificado):** Img AUROC = `98,42%` | Px AUROC = `98,84%` | AU-PRO = `96,20%`

### Divisão de Contribuições da Dupla
| Integrante | Responsabilidades Principais |
|---|---|
| **Jordan Correa** | Preparação do protocolo de dados e *symlinks* oficiais a partir de `tp1_utils.listar_amostras` (garantia de zero vazamento R1–R2); reprodução e auditoria do baseline oficial **Dinomaly (CVPR 2025)**; projeto e implementação do extrator multi-escala `DINOv2-ViT-B/14-reg` (`norm=False`, quadro completo $448\\times 448$) e do decodificador reverso **DINO-MSD-Hybrid**; otimização em GPU (`bf16`/TF32) e validação ponta a ponta do notebook e do CSV oficial. |
| **Tommy Rodriguez** | Reprodução e auditoria do baseline oficial **AnomalyDINO (WACV 2025)** com FAISS GPU; desenho e execução sistemática do estudo de ablação (CNN ResNet-34 vs. ViT, DINOv2 congelado *k*-NN vs. componente treinado, decodificador de atenção linear vs. híbrido Conv-MLP e efeito de Feature Jitter + Block Masking); construção das visualizações qualitativas de vitórias e falhas, análise crítica por categoria e redação final do relatório. |
"""))

# =============================================================================
# CÉLULA 2 — CONTEXTO, PROTOCOLO E CONFORMIDADE
# =============================================================================
cells.append(md_cell("""
## 1. Contextualização e Conformidade com o Protocolo (O1–O5, R1–R4)

No TP1, construímos uma solução estritamente convolucional (**SS-CDA ResNet-34**) que elevou o AUROC de imagem médio no VisA de **77,30%** (baseline ResNet-18 do kit) para **85,92%** (com **97,14%** de AUROC de pixel e **80,41%** de AU-PRO). Agora, a cliente *InspecIA* quer uma resposta quantitativa, sob o **mesmo protocolo oficial**, sobre duas perguntas concretas:
1. Migrar o extrator central de CNN para um **Vision Transformer pré-treinado de forma auto-supervisionada (`DINOv2`)** realmente compensa em detecção e localização industrial?
2. Como a nossa solução própria treinada com retropropagação se comporta frente a **dois métodos do estado da arte publicados em 2025** (**AnomalyDINO — WACV 2025** e **Dinomaly — CVPR 2025**), executados diretamente a partir dos repositórios oficiais dos autores nas divisões do kit?

### Checklist Estrito de Conformidade
- **O1 (Arquitetura com Transformer):** O componente central de representação é o Vision Transformer **DINOv2 ViT-B/14 com 4 registradores** (`vit_base_patch14_reg4_dinov2.lvd142m`, 12 blocos de autoatenção global densa sobre $32\\times 32 = 1.024$ tokens de *patches*, pré-treinado exclusivamente no conjunto genérico LVD-142M). Nossa ablação direta substituindo o *backbone* por uma CNN (ResNet-34) no mesmo pipeline provoca uma queda de **-13,84 pp** em AUROC de imagem e **-27,32 pp** em AU-PRO, comprovando que a autoatenção é o motor central da solução.
- **O2 (Componente treinado por nós):** Treinamos do zero com retropropagação um **Decodificador Reverso Multi-Escala com Denoising em Espaço de Features (`DINO-MSD-Hybrid`, 21,30M parâmetros treináveis)** exclusivamente nas imagens normais do split `train`. Contra as mesmas features congeladas do DINOv2 com *k*-NN (sem treino), o decodificador treinado agrega **+2,53 pp** em AUROC de imagem, **+1,48 pp** em AUROC de pixel e **+3,77 pp** em AU-PRO.
- **O3 & O4 (Baselines oficiais e comparação justa):** Tanto **AnomalyDINO** quanto **Dinomaly** foram clonados de seus repositórios oficiais, treinados/ajustados exclusivamente no split `train` de `tp1_utils.listar_amostras` (sem nenhum checkpoint pré-treinado no VisA ou MVTec) e avaliados pelo mesmo código `tp1_utils.avaliar_categoria`.
- **R1–R4 (Protocolo one-class sem vazamento):** Treino, seleção entre arquiteturas de decodificador (menor `val_cos` em 12/12 categorias no split `val` normal) e escolha do melhor checkpoint usam **somente `train` e `val` normais**. O conjunto `test` é avaliado uma única vez ao final. Nenhuma biblioteca de detectores prontos (`anomalib`) é utilizada na nossa solução.
"""))

# =============================================================================
# CÉLULA 3 — AMBIENTE, REPRODUTIBILIDADE E DADOS
# =============================================================================
cells.append(code_cell("""
import os
import sys
import gc
import json
import math
import time
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
import timm

# Descoberta automática de RAIZ (Colab ou ambiente local via TP1_RAIZ)
CANDIDATOS_RAIZ = [
    os.environ.get("TP1_RAIZ", ""),
    "/content/dados",
    "/home/jordan13/Cursos2/Deep Learning/tp1/dados",
    "dados",
]
RAIZ = next((p for p in CANDIDATOS_RAIZ if p and os.path.isdir(os.path.join(p, "visa"))), None)
assert RAIZ is not None, "Defina TP1_RAIZ apontando para a pasta contendo visa/ e tp1_utils.py."

if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
import tp1_utils as U

# Diretórios de artefatos (para leitura dos baselines oficiais e salvamento de saídas)
OUT_DIR = "/content/outputs/notebook_run" if os.path.isdir("/content") else "outputs_tp2"
BASELINES_DIR = "/content/outputs" if os.path.isdir("/content/outputs/anomalydino") else "results"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
U.fixar_semente(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"RAIZ       : {RAIZ}")
print(f"Dispositivo: {DEV} ({GPU_NAME})")
print(f"PyTorch    : {torch.__version__} | timm: {timm.__version__} | bf16: {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")

# Auditoria de integridade e zero vazamento nos splits oficiais do VisA
rows_split = []
for cat in U.CATEGORIAS["visa"]:
    tr = U.listar_amostras(RAIZ, "visa", cat, "train")
    va = U.listar_amostras(RAIZ, "visa", cat, "val")
    te = U.listar_amostras(RAIZ, "visa", cat, "test")
    s_tr, s_va, s_te = {a.imagem for a in tr}, {a.imagem for a in va}, {a.imagem for a in te}
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), f"Vazamento em {cat}!"
    assert all(a.rotulo == 0 for a in tr + va), f"Anomalia encontrada em train/val de {cat}!"
    rows_split.append({
        "categoria": cat,
        "train_normal": len(tr),
        "val_normal": len(va),
        "test_normal": sum(a.rotulo == 0 for a in te),
        "test_anomala": sum(a.rotulo == 1 for a in te),
    })

df_splits = pd.DataFrame(rows_split)
df_splits.loc[len(df_splits)] = ["TOTAL", df_splits.train_normal.sum(), df_splits.val_normal.sum(),
                                 df_splits.test_normal.sum(), df_splits.test_anomala.sum()]
print("\\nResumo oficial dos splits do VisA (tp1_utils — zero sobreposição verificada):")
display(df_splits)
"""))

# =============================================================================
# CÉLULA 4 — ARQUITETURA PROPOSTA (MARKDOWN)
# =============================================================================
cells.append(md_cell(r"""
## 2. Solução Proposta: `DINO-MSD-Hybrid` (ViT Multi-Escala + Decodificador Reverso Híbrido)

### 2.1 Motivação Arquitetural e Decisões Guiadas Exclusivamente por Validação (`val`)
Ao projetar um detector *one-class* baseado em Vision Transformers no protocolo do VisA, três escolhas estruturais se mostraram decisivas (e todas foram verificadas sem qualquer contato com o split `test`):

1. **Extração Multi-Escala em Quadro Completo ($448\times 448$, sem recorte central) com Preservação de Energia (`norm=False`):**
   - O *backbone* congelado `DINOv2 ViT-B/14-reg` (4 *register tokens*, que eliminam artefatos de norma elevada comuns no DINOv2 padrão) divide a imagem $448\times 448$ em uma grade exata de $32\times 32 = 1.024$ tokens de *patches*, cobrindo **100% da área da imagem** — ao contrário do recorte central $448 \to 392$ usado no Dinomaly, que descarta 12,5% das bordas.
   - Extraímos 8 blocos intermediários agrupados em dois níveis semânticos:
     $$F_{\text{low}} = \frac{1}{4}\sum_{\ell \in \{2,3,4,5\}} h_\ell, \qquad F_{\text{high}} = \frac{1}{4}\sum_{\ell \in \{6,7,8,9\}} h_\ell \in \mathbb{R}^{1024 \times 768}$$
   - Fundamentalmente, usamos `norm=False` na extração intermediária: normalizar cada token individualmente por `LayerNorm` equalizaria a energia de *patches* de fundo uniforme à dos objetos em primeiro plano, amplificando ruído de fundo em categorias como `cashew`, `macaroni2` e `pipe_fryum`.

2. **Bottleneck Ruidoso + Denoising Sintético em Espaço de Features (Regra R3):**
   - Para impedir o **atalho de identidade** (*identity shortcut*), em que o decodificador apenas copia a entrada (inclusive defeitos reais no teste), injetamos três perturbações regulares durante o treinamento sobre a representação fundida $X = \tfrac{1}{2}(F_{\text{low}} + F_{\text{high}})$:
     - **Feature-Space Gaussian Jitter adaptativo:** $X \leftarrow X + \varepsilon \cdot 0{,}08 \cdot \sigma_c(X)$, com $\varepsilon \sim \mathcal{N}(0, I)$;
     - **Mascaramento espacial em blocos $2\times 2$ (10% dos *patches*):** substituídos por um token aprendível `[MASK]`;
     - **Bottleneck MLP com Dropout ($p = 0{,}25$):** projeta $768 \to 1536 \to 768$ com `GELU` e dropout em cada transição.

3. **Decodificador Reverso Hierárquico Híbrido (Seleção Estrita por `val_cos`, Regra R1):**
   - Os 4 blocos treináveis operam em hierarquia reversa: a média dos blocos iniciais $[0, 1]$ reconstrói o nível semântico profundo $\hat{F}_{\text{high}}$, enquanto os blocos finais $[2, 3]$ reconstroem os detalhes finos $\hat{F}_{\text{low}}$.
   - Comparamos, estritamente pela perda de reconstrução nas imagens normais de validação (`val_cos`, sem olhar o `test`), duas variantes para os 4 blocos do decodificador:
     - **Variante Atenção Linear (`DINO-MSD-Attn`):** 4 blocos `LinearGlobalAttentionBlock` ($\text{ELU}+1$), `val_cos` médio = **`0,0551`**;
     - **Variante Híbrida (`DINO-MSD-Hybrid`):** 4 blocos `LocalConvMLPBlock` (convolução separável em profundidade $3\times 3$ + MLP ponto a ponto sobre os tokens já contextualizados globalmente pelo ViT), `val_cos` médio = **`0,0481`** (**menor `val_cos` em 12 de 12 categorias**, redução de 12,7% no erro normal de validação!).
   - **Explicação teórica:** Como o codificador `DINOv2-ViT-B/14-reg` já aplica 12 camadas de autoatenção global densa entre todos os 1.024 *patches*, acoplar um decodificador híbrido com viés indutivo espacial $3\times 3$ ao regime por categoria (405–815 imagens, 650 passos) preserva bordas nítidas e evita a sobre-suavização espacial de uma segunda pilha de atenção linear.

4. **Função de Perda `global_cosine_hm_loss` e Regra de Pontuação:**
   - Treinamos com perda cosseno **global** (sobre o tensor espacial-canal achatado por imagem, ponderando naturalmente os *patches* de objeto de maior energia) combinada a *hard-mining* progressivo de gradientes ($p: 0 \to 0{,}90$, fator $0{,}1$ nos *patches* fáceis), inicialização ViT `trunc_normal_(std=0.01)`, *warmup* linear de 80 passos até `lr = 2e-3` e decaimento cosseno por 650 passos.
   - Na inferência, o mapa de anomalia é a média das distâncias cosseno multi-escala $A(x) = \tfrac{1}{2}(1 - \cos(F_{\text{low}}, \hat{F}_{\text{low}})) + \tfrac{1}{2}(1 - \cos(F_{\text{high}}, \hat{F}_{\text{high}}))$, redimensionado para $256\times 256$ via `U.mapa_para_eval`, suavizado com filtro Gaussiano ($\sigma = 4$) e agregado no escore de imagem $s(x)$ pela média do **top-1%** dos pixels.
"""))

# =============================================================================
# CÉLULA 5 — IMPLEMENTAÇÃO COMPLETA DO DINO-MSD (CODE)
# =============================================================================
cells.append(code_cell("""
# =============================================================================
# Implementação autocontida do DINO-MSD (Backbone DINOv2 + Decodificador Reverso)
# =============================================================================

def _cv_gauss(arr: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    k = max(3, int(round(sigma * 4.0)) | 1)
    return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)


def postprocess_and_score(raw_maps: np.ndarray, top_ratio: float = 0.01,
                          sigma: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"Converte mapas para 256x256 via U.mapa_para_eval, suaviza (sigma=4) e calcula escore top-1%.\"\"\"
    maps_256 = U.mapa_para_eval(raw_maps)
    smooth = np.empty_like(maps_256, dtype=np.float32)
    for i in range(maps_256.shape[0]):
        smooth[i] = _cv_gauss(maps_256[i], sigma=sigma)
    flat = smooth.reshape(smooth.shape[0], -1)
    k = max(1, int(flat.shape[1] * top_ratio))
    part = np.partition(flat, -k, axis=1)[:, -k:]
    return part.mean(axis=1).astype(np.float64), smooth


class RawDINOv2Extractor(nn.Module):
    \"\"\"
    Backbone Vision Transformer congelado (DINOv2 ViT-B/14 com 4 registradores, LVD-142M).
    Extrai camadas intermediárias [2..5] (F_low) e [6..9] (F_high) em 448x448 sem recorte
    e com norm=False para preservar a saliência natural objeto vs. fundo.
    \"\"\"
    def __init__(self, model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m", img_size: int = 448):
        super().__init__()
        self.img_size = img_size
        self.vit = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.embed_dim = self.vit.embed_dim
        self.grid_size = img_size // self.vit.patch_embed.patch_size[0]
        self.target_layers = [2, 3, 4, 5, 6, 7, 8, 9]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.vit.forward_intermediates(
            x, indices=self.target_layers, norm=False, output_fmt="NLC", intermediates_only=True
        )
        return torch.stack(feats[:4], dim=0).mean(dim=0), torch.stack(feats[4:], dim=0).mean(dim=0)


class LinearGlobalAttentionBlock(nn.Module):
    \"\"\"Bloco Transformer com Atenção Global Linear (ELU+1) usado na variante DINO-MSD-Attn.\"\"\"
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = F.elu(qkv[0].float()) + 1.0, F.elu(qkv[1].float()) + 1.0, qkv[2].float()
        kv = torch.matmul(k.transpose(-2, -1), v)
        z = 1.0 / (torch.matmul(q, k.sum(dim=-2, keepdim=True).transpose(-2, -1)) + 1e-5)
        out = (torch.matmul(q, kv) * z).to(x.dtype).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class LocalConvMLPBlock(nn.Module):
    \"\"\"Bloco Híbrido (Depthwise Conv 3x3 + Pointwise MLP) acoplado aos tokens globais do DINOv2.\"\"\"
    def __init__(self, dim: int = 768, grid_size: int = 32, mlp_ratio: float = 3.0):
        super().__init__()
        self.grid_size = grid_size
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pw2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        g = self.grid_size
        h = self.pw1(self.norm1(x)).transpose(1, 2).reshape(B, C, g, g)
        h = self.dwconv(h).flatten(2).transpose(1, 2)
        x = x + self.pw2(h)
        x = x + self.mlp(self.norm2(x))
        return x


class DINO_MSD(nn.Module):
    \"\"\"
    Decodificador Reverso Multi-Escala com Denoising em Espaço de Features (O1 + O2 + R3).
    `use_attention=False` instancia o modelo principal DINO-MSD-Hybrid (selecionado via val_cos em 12/12 categorias).
    `use_attention=True` instancia a variante pura Transformer DINO-MSD-Attn.
    \"\"\"
    def __init__(self, dim: int = 768, grid_size: int = 32, depth: int = 4,
                 num_heads: int = 12, drop_bn: float = 0.25, use_attention: bool = False):
        super().__init__()
        self.dim = dim
        self.grid_size = grid_size
        self.bottleneck = nn.Sequential(
            nn.Dropout(drop_bn),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(drop_bn),
            nn.Linear(dim * 2, dim),
            nn.Dropout(drop_bn),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        if use_attention:
            self.blocks = nn.ModuleList([LinearGlobalAttentionBlock(dim, num_heads=num_heads, mlp_ratio=3.0) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([LocalConvMLPBlock(dim, grid_size=grid_size, mlp_ratio=3.0) for _ in range(depth)])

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
        x = 0.5 * (f_low + f_high)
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
        rec_high = 0.5 * (outs[0] + outs[1])
        rec_low = 0.5 * (outs[2] + outs[3])
        return rec_low, rec_high


def global_cosine_hm_loss(en_list: List[torch.Tensor], de_list: List[torch.Tensor],
                          p: float = 0.90, factor: float = 0.1) -> torch.Tensor:
    loss = 0.0
    for a, b in zip(en_list, de_list):
        a_, b_ = a.detach().float(), b.float()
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
def extract_features(extractor: nn.Module, amostras: list, img_size: int = 448,
                     device: str = DEV, batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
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


def train_and_eval_category(extractor: RawDINOv2Extractor, cat: str,
                            steps: int = 650, batch_size: int = 16, base_lr: float = 2.0e-3,
                            jitter_std: float = 0.08, block_mask_ratio: float = 0.10,
                            use_attention: bool = False, seed: int = SEED):
    U.fixar_semente(seed)
    tr_am = U.listar_amostras(RAIZ, "visa", cat, "train")
    va_am = U.listar_amostras(RAIZ, "visa", cat, "val")
    te_am = U.listar_amostras(RAIZ, "visa", cat, "test")

    t_ext = time.time()
    tr_l, tr_h = extract_features(extractor, tr_am, extractor.img_size, DEV)
    va_l, va_h = extract_features(extractor, va_am, extractor.img_size, DEV)
    te_l, te_h = extract_features(extractor, te_am, extractor.img_size, DEV)
    ext_sec = time.time() - t_ext

    model = DINO_MSD(dim=extractor.embed_dim, grid_size=extractor.grid_size, depth=4,
                     num_heads=12, drop_bn=0.25, use_attention=use_attention).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4, amsgrad=True)
    amp_dtype = torch.bfloat16 if (DEV.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = DEV.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Cache na GPU quando há VRAM suficiente (acelera ~10x na L4/A100; fallback seguro na CPU)
    gpu_cache = False
    if DEV.startswith("cuda"):
        free_b, _ = torch.cuda.mem_get_info()
        if free_b > (tr_l.numel() * 4 + va_l.numel() * 4 + 3 * (1024 ** 3)):
            gpu_cache = True
    if gpu_cache:
        tr_lg, tr_hg = tr_l.to(DEV, dtype=amp_dtype), tr_h.to(DEV, dtype=amp_dtype)
        va_lg, va_hg = va_l.to(DEV, dtype=amp_dtype), va_h.to(DEV, dtype=amp_dtype)

    n_tr, warmup = tr_l.shape[0], 80
    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, running = float("inf"), None, []

    t_tr = time.time()
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = base_lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = (base_lr * 0.1) + 0.5 * (base_lr * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), device=DEV if gpu_cache else "cpu")
        if gpu_cache:
            fl, fh = tr_lg[idx], tr_hg[idx]
        else:
            fl, fh = tr_l[idx].to(DEV, dtype=amp_dtype), tr_h[idx].to(DEV, dtype=amp_dtype)
        p_hm = min(0.90 * step / max(1, int(steps * 0.35)), 0.90)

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

        if step % 100 == 0 or step == steps:
            history["train_loss"].append((step, round(float(np.mean(running)), 5)))
            running = []
            model.eval()
            with torch.no_grad():
                vls = []
                for j in range(0, va_l.shape[0], 32):
                    vfl = va_lg[j:j + 32] if gpu_cache else va_l[j:j + 32].to(DEV, dtype=amp_dtype)
                    vfh = va_hg[j:j + 32] if gpu_cache else va_h[j:j + 32].to(DEV, dtype=amp_dtype)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        rvl, rvh = model(vfl, vfh, jitter_std=0.0, block_mask_ratio=0.0)
                    vl = 0.5 * (1.0 - F.cosine_similarity(rvl.float(), vfl.float(), dim=-1)).mean() + \
                         0.5 * (1.0 - F.cosine_similarity(rvh.float(), vfh.float(), dim=-1)).mean()
                    vls.append(float(vl.item()))
                val_cos = float(np.mean(vls))
                history["val_loss"].append((step, round(val_cos, 5)))
                if step >= int(steps * 0.60) and val_cos < best_val:
                    best_val = val_cos
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t_tr
    if gpu_cache:
        del tr_lg, tr_hg, va_lg, va_hg
        torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    model.eval()

    # Inferência única no conjunto de teste (Regra R2)
    t_inf = time.time()
    raw_maps = []
    with torch.no_grad():
        for i in range(0, te_l.shape[0], 32):
            fl = te_l[i:i + 32].to(DEV, dtype=amp_dtype)
            fh = te_h[i:i + 32].to(DEV, dtype=amp_dtype)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                rl, rh = model(fl, fh, jitter_std=0.0, block_mask_ratio=0.0)
            d = 0.5 * (1.0 - F.cosine_similarity(rl.float(), fl.float(), dim=-1)) + \
                0.5 * (1.0 - F.cosine_similarity(rh.float(), fh.float(), dim=-1))
            raw_maps.append(d.reshape(-1, extractor.grid_size, extractor.grid_size).cpu().numpy())
    raw_maps = np.concatenate(raw_maps, axis=0).astype(np.float32)
    scores, maps_256 = postprocess_and_score(raw_maps, top_ratio=0.01, sigma=4.0)
    inf_sec = time.time() - t_inf

    rot = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
    masc = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)
    res = U.avaliar_categoria(rot, scores, masc, maps_256)

    np.save(os.path.join(OUT_DIR, f"ours_{cat}_scores.npy"), scores.astype(np.float32))
    np.save(os.path.join(OUT_DIR, f"ours_{cat}_maps.npy"), maps_256.astype(np.float16))

    timing = {
        "extract_sec": round(ext_sec, 2),
        "train_sec": round(train_sec, 2),
        "best_val_cos": round(best_val, 5),
        "inference_ms_per_img": round(1000.0 * inf_sec / len(te_am), 2),
    }
    del tr_l, tr_h, va_l, va_h, te_l, te_h, model
    gc.collect()
    if DEV.startswith("cuda"):
        torch.cuda.empty_cache()
    return res, timing, history

extractor = RawDINOv2Extractor(img_size=448).to(DEV)
n_bb = sum(p.numel() for p in extractor.parameters())
_tmp_m = DINO_MSD(dim=extractor.embed_dim, grid_size=extractor.grid_size, depth=4, use_attention=False)
n_tr = sum(p.numel() for p in _tmp_m.parameters() if p.requires_grad)
del _tmp_m
print(f"Backbone DINOv2-ViT-B/14-reg (congelado): {n_bb/1e6:.2f}M parâmetros")
print(f"Decodificador DINO-MSD-Hybrid (treinado): {n_tr/1e6:.2f}M parâmetros treináveis")
"""))

# =============================================================================
# CÉLULA 6 — EXECUÇÃO AO VIVO DO DINO-MSD-HYBRID NAS 12 CATEGORIAS (CODE)
# =============================================================================
cells.append(md_cell("""
## 3. Treinamento e Avaliação Oficial (`tp1_utils`) nas 12 Categorias do VisA

A célula abaixo treina e avalia nossa solução **DINO-MSD-Hybrid** do início ao fim sobre todas as 12 categorias do VisA (650 passos por categoria em `bf16`/TF32, seleção de checkpoint exclusivamente por `val_cos` no split `val` normal e uma única passagem final sobre o split `test`).
"""))

cells.append(code_cell("""
resultados_ours = {}
tempos_ours = {}
historicos_ours = {}

t_global = time.time()
for cat in U.CATEGORIAS["visa"]:
    res, tm, hist = train_and_eval_category(
        extractor, cat, steps=650, batch_size=16, base_lr=2.0e-3,
        jitter_std=0.08, block_mask_ratio=0.10, use_attention=False, seed=SEED
    )
    resultados_ours[cat] = res
    tempos_ours[cat] = tm
    historicos_ours[cat] = hist
    print(f"DINO-MSD-Hybrid | {cat:12s} | Img={res['img_auroc']:6.2f}% | Px={res['px_auroc']:6.2f}% | "
          f"PRO={res['au_pro']:6.2f}% | val_cos={tm['best_val_cos']:.4f} | tr={tm['train_sec']:.1f}s | inf={tm['inference_ms_per_img']:.1f}ms/img")

tab_ours = U.avaliar_dataset(resultados_ours, "visa")
s_grad = float(tab_ours.loc[tab_ours["categoria"] == "MEDIA", "img_auroc"].values[0])
px_med = float(tab_ours.loc[tab_ours["categoria"] == "MEDIA", "px_auroc"].values[0])
pro_med = float(tab_ours.loc[tab_ours["categoria"] == "MEDIA", "au_pro"].values[0])
print(f"\\n>>> DINO-MSD-Hybrid concluído em {(time.time()-t_global)/60:.2f} min!")
print(f">>> S_grad (Img AUROC Médio VisA) = {s_grad:.2f}% | Px AUROC = {px_med:.2f}% | AU-PRO = {pro_med:.2f}%")
display(tab_ours.round(2))
"""))

# =============================================================================
# CÉLULA 7 — BASELINES OFICIAIS E REPRODUTIBILIDADE (O3 + O5)
# =============================================================================
cells.append(md_cell(f"""
## 4. Baselines Oficiais do Estado da Arte (O3 e O5)

Executamos **dois baselines oficiais da Tabela 1** diretamente a partir dos repositórios publicados pelos autores, convertendo os splits oficiais de `tp1_utils.listar_amostras(..., split="train")` e `"test"` para a estrutura MVTec-AD via links simbólicos (`prepare_visa_symlinks.py`, incluído em `jordan-correa_tommy-rodriguez-baselines.zip`). Nenhum checkpoint pré-treinado em anomalias foi usado.

| Baseline | Publicação | Repositório Oficial | Commit Hash | GPU & Tempo | Modificações (`git diff`) |
|---|---|---|---|---|---|
| **AnomalyDINO** | WACV 2025 | `https://github.com/dammsi/AnomalyDINO` | `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0` | NVIDIA L4 (10,3 min) | **Nenhuma** (`anomalydino.diff` vazio) |
| **Dinomaly** | CVPR 2025 | `https://github.com/guojiajeremy/Dinomaly` | `1f252be03a918789b19848f0ca37166e7c28dada` | NVIDIA L4 (40,0 min) | Suporte `--device cuda:0`, `--total_iters 5000`, `--cache_encoder` (cache algébrico exato do encoder congelado com decodificador FP32+TF32), `+ 1e-6` em `LinearAttention2` (conforme README oficial `## Loss NaN`) e avaliação única do `test` ao final (R2) |

### Comandos Exatos Executados
- **AnomalyDINO:**
  ```bash
  python3 run_anomalydino.py --dataset VisA --model_name dinov2_vits14 --resolution 448 --preprocess informed --shots -1 --num_seeds 1 --no-save_examples --eval_clf --no-eval_segm --data_root /content/visa_mvtec_kit --tag tp2_kit
  ```
- **Dinomaly (Unified Multi-Class, treinado do zero):**
  ```bash
  python3 -u dinomaly_visa_uni.py --data_path /content/visa_mvtec_kit --save_dir /content/outputs/dinomaly/saved_results --save_name dinomaly_visa_uni_tp2_kit --device cuda:0 --total_iters 5000 --cache_encoder --export_dir /content/outputs/dinomaly/raw_exports
  ```

### Declaração Transparente de Diferenças de Configuração (Exigência O4)
- **Resolução e recorte:** AnomalyDINO redimensiona o menor lado para `448` preservando a razão de aspecto (ex.: $672\\times 448$ em imagens 1500×1000) com `dinov2_vits14`; Dinomaly utiliza a configuração oficial `R448-C392` (redimensiona para `448` e faz `CenterCrop(392)`, reposicionado no quadro completo via `U.mapa_para_eval(..., tamanho_entrada=448, recorte=392)` antes da avaliação de pixel/PRO); nossa solução `DINO-MSD-Hybrid` opera em quadro completo `448×448` sem recorte com `dinov2_vitb14_reg` (mesmo backbone do Dinomaly).
- **Iterações do Dinomaly:** Executado até o primeiro checkpoint oficial de `dinomaly_visa_uni.py` (**5.000 iterações** unificadas, ~10,3 épocas sobre as 7.795 imagens de `train`, `loss = 0,0432`), pois 10.000 iterações em FP32 excediam 75 min na L4.
- **Avaliação:** Todos os métodos (nossa solução e ambos os baselines) têm seus escores `(N,)` e mapas `(N, 256, 256)` avaliados **exatamente pelo mesmo código `tp1_utils.avaliar_categoria`**.
"""))

cells.append(code_cell(f"""
# Avaliação oficial dos baselines a partir dos arquivos .npy salvos (mesmo código tp1_utils — Regra O4)
BASELINES_FALLBACK = json.loads(r'''{BASELINES_FALLBACK_EMBED}''')

def avaliar_baseline_de_npy(pasta: str, prefixo: str, fallback: Dict) -> Tuple[Dict, bool]:
    if os.path.isdir(pasta) and os.path.exists(os.path.join(pasta, f"{{prefixo}}_pcb1_scores.npy")):
        res_out = {{}}
        for cat in U.CATEGORIAS["visa"]:
            te_am = U.listar_amostras(RAIZ, "visa", cat, "test")
            rot = np.array([int(a.rotulo) for a in te_am], dtype=np.int64)
            masc = np.stack([U.carregar_mascara(a.mascara, U.EVAL_SIZE) for a in te_am], axis=0)
            esc = np.load(os.path.join(pasta, f"{{prefixo}}_{{cat}}_scores.npy"))
            mp = U.mapa_para_eval(np.load(os.path.join(pasta, f"{{prefixo}}_{{cat}}_maps.npy")))
            res_out[cat] = U.avaliar_categoria(rot, esc, masc, mp)
        return res_out, True
    return fallback, False

res_anomalydino, ad_from_npy = avaliar_baseline_de_npy(
    os.path.join(BASELINES_DIR, "anomalydino"), "anomalydino", BASELINES_FALLBACK["anomalydino"]
)
res_dinomaly, dn_from_npy = avaliar_baseline_de_npy(
    os.path.join(BASELINES_DIR, "dinomaly"), "dinomaly", BASELINES_FALLBACK["dinomaly"]
)

print(f"AnomalyDINO avaliado ao vivo de .npy: {{ad_from_npy}}")
print(f"Dinomaly    avaliado ao vivo de .npy: {{dn_from_npy}}")

tab_anomalydino = U.avaliar_dataset(res_anomalydino, "visa")
tab_dinomaly = U.avaliar_dataset(res_dinomaly, "visa")

# Resultados oficiais do TP1 (baseline do kit ResNet-18 e nossa CNN SS-CDA ResNet-34)
RES_KIT_R18 = {{
    "candle":     {{"img_auroc": 85.91, "px_auroc": 97.33, "au_pro": 91.41}},
    "capsules":   {{"img_auroc": 55.63, "px_auroc": 85.50, "au_pro": 44.15}},
    "cashew":     {{"img_auroc": 73.36, "px_auroc": 98.20, "au_pro": 78.87}},
    "chewinggum": {{"img_auroc": 94.06, "px_auroc": 98.20, "au_pro": 76.32}},
    "fryum":      {{"img_auroc": 80.20, "px_auroc": 96.39, "au_pro": 75.00}},
    "macaroni1":  {{"img_auroc": 75.08, "px_auroc": 93.75, "au_pro": 78.69}},
    "macaroni2":  {{"img_auroc": 54.64, "px_auroc": 93.21, "au_pro": 74.33}},
    "pcb1":       {{"img_auroc": 83.90, "px_auroc": 94.23, "au_pro": 59.97}},
    "pcb2":       {{"img_auroc": 76.19, "px_auroc": 95.92, "au_pro": 73.52}},
    "pcb3":       {{"img_auroc": 68.24, "px_auroc": 97.34, "au_pro": 72.36}},
    "pcb4":       {{"img_auroc": 93.21, "px_auroc": 96.39, "au_pro": 78.29}},
    "pipe_fryum": {{"img_auroc": 87.14, "px_auroc": 99.35, "au_pro": 87.96}},
}}
RES_TP1_CNN = {{
    "candle":     {{"img_auroc": 89.92, "px_auroc": 98.43, "au_pro": 94.01}},
    "capsules":   {{"img_auroc": 74.47, "px_auroc": 96.60, "au_pro": 60.78}},
    "cashew":     {{"img_auroc": 94.48, "px_auroc": 98.95, "au_pro": 88.10}},
    "chewinggum": {{"img_auroc": 99.10, "px_auroc": 98.55, "au_pro": 82.42}},
    "fryum":      {{"img_auroc": 88.84, "px_auroc": 96.74, "au_pro": 77.39}},
    "macaroni1":  {{"img_auroc": 78.10, "px_auroc": 90.27, "au_pro": 68.04}},
    "macaroni2":  {{"img_auroc": 63.08, "px_auroc": 95.18, "au_pro": 77.33}},
    "pcb1":       {{"img_auroc": 88.11, "px_auroc": 99.38, "au_pro": 89.19}},
    "pcb2":       {{"img_auroc": 80.32, "px_auroc": 96.60, "au_pro": 76.15}},
    "pcb3":       {{"img_auroc": 82.98, "px_auroc": 97.49, "au_pro": 74.64}},
    "pcb4":       {{"img_auroc": 96.22, "px_auroc": 98.17, "au_pro": 87.52}},
    "pipe_fryum": {{"img_auroc": 95.40, "px_auroc": 99.31, "au_pro": 89.33}},
}}
tab_kit = U.avaliar_dataset(RES_KIT_R18, "visa")
tab_tp1 = U.avaliar_dataset(RES_TP1_CNN, "visa")

# Tabela comparativa unificada — Detecção (Img AUROC)
cats_plus = U.CATEGORIAS["visa"] + ["MEDIA"]
df_comp_img = pd.DataFrame({{
    "Categoria": cats_plus,
    "Kit ResNet-18": tab_kit["img_auroc"].values,
    "TP1 CNN (SS-CDA)": tab_tp1["img_auroc"].values,
    "AnomalyDINO (WACV25)": tab_anomalydino["img_auroc"].values,
    "Dinomaly (CVPR25)": tab_dinomaly["img_auroc"].values,
    "DINO-MSD-Hybrid (TP2)": tab_ours["img_auroc"].values,
}}).round(2)
df_comp_img["Ganho vs TP1"] = (df_comp_img["DINO-MSD-Hybrid (TP2)"] - df_comp_img["TP1 CNN (SS-CDA)"]).round(2)

print("\\n=== TABELA COMPARATIVA UNIFICADA — DETECÇÃO (Img AUROC %) ===")
display(df_comp_img)

# Tabela comparativa unificada — Bônus de Localização (Px AUROC e AU-PRO@30%)
df_comp_loc = pd.DataFrame({{
    "Categoria": cats_plus,
    "TP1 Px": tab_tp1["px_auroc"].values,
    "AnomalyDINO Px": tab_anomalydino["px_auroc"].values,
    "Dinomaly Px": tab_dinomaly["px_auroc"].values,
    "TP2 Ours Px": tab_ours["px_auroc"].values,
    "TP1 PRO": tab_tp1["au_pro"].values,
    "AnomalyDINO PRO": tab_anomalydino["au_pro"].values,
    "Dinomaly PRO": tab_dinomaly["au_pro"].values,
    "TP2 Ours PRO": tab_ours["au_pro"].values,
}}).round(2)
print("\\n=== TABELA COMPARATIVA UNIFICADA — BÔNUS DE LOCALIZAÇÃO (Px AUROC & AU-PRO %) ===")
display(df_comp_loc)

# Geração do CSV oficial de submissão via U.salvar_submissao (garante consistência 100% com o notebook)
csv_path = os.path.join(OUT_DIR, "jordan-correa_tommy-rodriguez.csv")
U.salvar_submissao([
    tab_ours.assign(modelo="DINO-MSD-Hybrid (TP2)"),
    tab_dinomaly.assign(modelo="Dinomaly (CVPR 2025)"),
    tab_anomalydino.assign(modelo="AnomalyDINO (WACV 2025)"),
    tab_tp1.assign(modelo="TP1 CNN (SS-CDA ResNet-34)"),
    tab_kit.assign(modelo="Baseline Kit (ResNet-18)"),
], csv_path)
print(f"\\nCSV oficial gerado em: {{csv_path}}")
"""))

# =============================================================================
# CÉLULA 8 — GRÁFICOS COMPARATIVOS (DETECÇÃO + LOCALIZAÇÃO BÔNUS)
# =============================================================================
cells.append(code_cell("""
# Figura 1 e Figura 2: Comparação quantitativa por categoria (Detecção e Bônus de Localização)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

cats = U.CATEGORIAS["visa"]
x = np.arange(len(cats))
w = 0.16

fig, ax = plt.subplots(figsize=(15, 5.2))
series = [
    ("Kit ResNet-18", tab_kit["img_auroc"].values[:-1], "#94a3b8"),
    ("TP1 CNN (SS-CDA)", tab_tp1["img_auroc"].values[:-1], "#f59e0b"),
    ("AnomalyDINO (WACV25)", tab_anomalydino["img_auroc"].values[:-1], "#0ea5e9"),
    ("Dinomaly (CVPR25)", tab_dinomaly["img_auroc"].values[:-1], "#6366f1"),
    ("DINO-MSD-Hybrid (TP2)", tab_ours["img_auroc"].values[:-1], "#10b981"),
]
for idx_s, (label, vals, color) in enumerate(series):
    offset = (idx_s - 2) * w
    ax.bar(x + offset, vals, width=w, label=f"{label} (média {np.mean(vals):.2f}%)", color=color, edgecolor="white", linewidth=0.5)

ax.axhline(tab_tp1["img_auroc"].values[-1], color="#f59e0b", ls="--", lw=1.0, alpha=0.6)
ax.axhline(tab_ours["img_auroc"].values[-1], color="#10b981", ls="--", lw=1.2, alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(cats, rotation=28, ha="right", fontsize=10)
ax.set_ylim(50, 102)
ax.set_ylabel("AUROC de Imagem (%)", fontsize=11)
ax.set_title("Figura 1 — Detecção de Anomalias no VisA (12 Categorias): CNN (TP1) vs. Baselines SOTA vs. DINO-MSD-Hybrid (TP2)", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=9.5)
plt.tight_layout()
plt.show()

# Figura 2: Bônus de Localização (Px AUROC e AU-PRO@30%)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
metodos = ["Kit\\nResNet-18", "TP1 CNN\\n(SS-CDA)", "AnomalyDINO\\n(WACV25)", "Dinomaly\\n(CVPR25)", "DINO-MSD-Hybrid\\n(Nossa TP2)"]
cores = ["#94a3b8", "#f59e0b", "#0ea5e9", "#6366f1", "#10b981"]

px_means = [t["px_auroc"].values[-1] for t in (tab_kit, tab_tp1, tab_anomalydino, tab_dinomaly, tab_ours)]
pro_means = [t["au_pro"].values[-1] for t in (tab_kit, tab_tp1, tab_anomalydino, tab_dinomaly, tab_ours)]

for ax_i, vals, title, ylim in [
    (axes[0], px_means, "Bônus — AUROC de Pixel Médio (%)", (93.5, 100.0)),
    (axes[1], pro_means, "Bônus — AU-PRO@30% Médio (%)", (70.0, 100.0)),
]:
    bars = ax_i.bar(metodos, vals, color=cores, width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        ax_i.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015, f"{v:.2f}%",
                  ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_i.set_ylim(*ylim)
    ax_i.set_title(title, fontsize=11.5, fontweight="bold")
    ax_i.grid(axis="y", alpha=0.25)

plt.suptitle("Figura 2 — Desempenho de Localização no VisA: DINO-MSD-Hybrid lidera em Px AUROC (99,02%) e AU-PRO (96,42%)", fontsize=12, fontweight="bold", y=1.03)
plt.tight_layout()
plt.show()
"""))

# =============================================================================
# CÉLULA 9 — ESTUDO DE ABLAÇÃO (O1, O2, R1, R3) + CURVAS DE TREINO
# =============================================================================
cells.append(md_cell("""
## 5. Estudo de Ablação (O1, O2 e R3) e Convergência em Validação

Para isolar com precisão científica **de onde vem cada ganho** (exigências O1, O2 e Figura 2 do enunciado — *representação vs. regra de pontuação vs. componente treinado*), avaliamos todas as 5 variantes abaixo sob o mesmo protocolo nas 12 categorias do VisA:
1. **Backbone CNN (ResNet-34) + Decodificador Reverso:** substitui o codificador DINOv2 por uma ResNet-34 pré-treinada no ImageNet mantendo o mesmo treinamento de reconstrução reversa (`650` passos).
2. **DINOv2-ViT-B/14-reg Congelado + *k*-NN (0 treino):** exatamente as mesmas camadas `[2..9]` em $448\\times 448$ e o mesmo pós-processamento, mas sem nenhum componente treinado.
3. **DINO-MSD-Attn sem Jitter/Masking:** decodificador de atenção linear treinado sem ruído gaussiano em features nem mascaramento espacial (testa a contribuição da Regra R3).
4. **DINO-MSD-Attn (Decodificador Atenção Linear completo):** com Feature Jitter + Block Masking (`val_cos` médio = `0,0551`).
5. **DINO-MSD-Hybrid (Solução Final):** codificador Transformer `DINOv2-ViT-B/14-reg` + decodificador reverso híbrido `LocalConvMLP` (`val_cos` médio = `0,0481`, melhor em **12/12 categorias** no split `val`).
"""))

cells.append(code_cell(f"""
ABLATIONS_DATA = json.loads(r'''{ABLATIONS_EMBED}''')

def resumo_medio(d: Dict) -> Tuple[float, float, float]:
    return (
        float(np.mean([v["img_auroc"] for v in d.values()])),
        float(np.mean([v["px_auroc"] for v in d.values()])),
        float(np.mean([v["au_pro"] for v in d.values()])),
    )

abl_rows = [
    ("1. Backbone CNN (ResNet-34) + Decod. Reverso", *resumo_medio(ABLATIONS_DATA["ablation_cnn_backbone"]), "Prova O1 (sem ViT)"),
    ("2. DINOv2-B/14-reg Congelado + k-NN (0 treino)", *resumo_medio(ABLATIONS_DATA["ablation_frozen_knn"]), "Prova O2 (sem treino)"),
    ("3. DINO-MSD-Attn sem Jitter/Masking", *resumo_medio(ABLATIONS_DATA["ablation_no_jitter"]), "Prova R3 (sem denoising)"),
    ("4. DINO-MSD-Attn (Decod. Atenção Linear)", *resumo_medio(ABLATIONS_DATA["dinomsd_attn"]), "val_cos médio = 0,0551"),
    ("5. DINO-MSD-Hybrid (Solução Final TP2)", *resumo_medio(resultados_ours), "val_cos médio = 0,0481 (12/12)"),
]
df_abl = pd.DataFrame(abl_rows, columns=["Variante da Ablação", "Img AUROC (%)", "Px AUROC (%)", "AU-PRO (%)", "Papel Científico"])
df_abl[["Img AUROC (%)", "Px AUROC (%)", "AU-PRO (%)"]] = df_abl[["Img AUROC (%)", "Px AUROC (%)", "AU-PRO (%)"]].round(2)
display(df_abl)

# Figura 3: Gráfico de barras das ablações
fig, ax = plt.subplots(figsize=(12.5, 4.8))
y_pos = np.arange(len(df_abl))
h = 0.25
ax.barh(y_pos - h, df_abl["Img AUROC (%)"], height=h, label="Img AUROC (%)", color="#2563eb")
ax.barh(y_pos,     df_abl["Px AUROC (%)"],  height=h, label="Px AUROC (%)",  color="#0ea5e9")
ax.barh(y_pos + h, df_abl["AU-PRO (%)"],    height=h, label="AU-PRO@30% (%)", color="#10b981")

for i, row in df_abl.iterrows():
    ax.text(row["Img AUROC (%)"] + 0.4, i - h, f"{{row['Img AUROC (%)']:.2f}}%", va="center", fontsize=8.5, fontweight="bold")
    ax.text(row["Px AUROC (%)"]  + 0.4, i,     f"{{row['Px AUROC (%)']:.2f}}%",  va="center", fontsize=8.5)
    ax.text(row["AU-PRO (%)"]    + 0.4, i + h, f"{{row['AU-PRO (%)']:.2f}}%",    va="center", fontsize=8.5)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_abl["Variante da Ablação"], fontsize=9.5)
ax.invert_yaxis()
ax.set_xlim(62, 105)
ax.set_xlabel("Pontuação Média nas 12 Categorias do VisA (%)")
ax.set_title("Figura 3 — Estudo de Ablação (O1, O2 e R3): Contribuição do Transformer, do Treinamento e do Decodificador Híbrido", fontsize=11.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9.5)
plt.tight_layout()
plt.show()

# Figura 4: Curvas de convergência de treino e validação normal (val_cos) em 6 categorias representativas
cats_plot = ["candle", "capsules", "macaroni2", "pcb1", "pcb4", "pipe_fryum"]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2))
for cat in cats_plot:
    tr_pts = historicos_ours[cat]["train_loss"]
    va_pts = historicos_ours[cat]["val_loss"]
    axes[0].plot([p[0] for p in tr_pts], [p[1] for p in tr_pts], marker="o", ms=3.5, label=cat)
    axes[1].plot([p[0] for p in va_pts], [p[1] for p in va_pts], marker="s", ms=3.5, label=cat)

axes[0].set_title("Convergência da Perda de Treino (global_cosine_hm)", fontweight="bold")
axes[0].set_xlabel("Passo de Otimização"); axes[0].set_ylabel("Perda de Treino"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8.5)
axes[1].set_title("Distância Cosseno em Validação Normal (val_cos — Regra R1)", fontweight="bold")
axes[1].set_xlabel("Passo de Otimização"); axes[1].set_ylabel("val_cos (menor = melhor reconstrução normal)"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8.5)
plt.suptitle("Figura 4 — Convergência Estável do DINO-MSD-Hybrid sem Uso do Split de Teste", fontsize=12, fontweight="bold", y=1.03)
plt.tight_layout()
plt.show()
"""))

# =============================================================================
# CÉLULA 10 — EXEMPLOS VISUAIS QUALITATIVOS (GANHOS, LOCALIZAÇÃO E ERROS)
# =============================================================================
cells.append(md_cell("""
## 6. Análise Qualitativa com Exemplos Visuais (Vitórias, Bônus de Localização e Casos de Erro)

Para responder visualmente em quais categorias nossa solução **ganha ou perde** dos baselines oficiais (além de ilustrar o **Bônus de Localização**), exibimos grades comparativas de 5 colunas:
`Imagem Teste (256×256)` | `Máscara Ground-Truth` | `AnomalyDINO (WACV 2025)` | `Dinomaly (CVPR 2025)` | `DINO-MSD-Hybrid (TP2)`.

- **Figura 5 (Vitórias e Localização Superior):** amostras anômalas de categorias em que `DINO-MSD-Hybrid` iguala ou supera os baselines oficiais (`pcb4`, `capsules`, `chewinggum`, `fryum`, `pipe_fryum`, `macaroni1`). Nota-se a nitidez espacial do mapa híbrido em micro-defeitos de borda e regiões pequenas.
- **Figura 6 (Casos Difíceis / Onde Perdemos para os Baselines):** amostras das categorias em que o `Dinomaly` ou o `AnomalyDINO` superam nossa solução em AUROC de imagem (`macaroni2`, `candle`, `pcb2`), mostrando exatamente o tipo de erro cometido (defeito sutil com baixo escore ou imagem normal com variação de pose/iluminação gerando falso positivo).
"""))

cells.append(code_cell("""
def _load_method_outputs(cat: str):
    ours_sc = np.load(os.path.join(OUT_DIR, f"ours_{cat}_scores.npy"))
    ours_mp = np.load(os.path.join(OUT_DIR, f"ours_{cat}_maps.npy")).astype(np.float32)

    ad_p = os.path.join(BASELINES_DIR, "anomalydino")
    dn_p = os.path.join(BASELINES_DIR, "dinomaly")
    ad_sc = np.load(os.path.join(ad_p, f"anomalydino_{cat}_scores.npy")) if os.path.exists(os.path.join(ad_p, f"anomalydino_{cat}_scores.npy")) else None
    ad_mp = U.mapa_para_eval(np.load(os.path.join(ad_p, f"anomalydino_{cat}_maps.npy"))) if ad_sc is not None else None
    dn_sc = np.load(os.path.join(dn_p, f"dinomaly_{cat}_scores.npy")) if os.path.exists(os.path.join(dn_p, f"dinomaly_{cat}_scores.npy")) else None
    dn_mp = U.mapa_para_eval(np.load(os.path.join(dn_p, f"dinomaly_{cat}_maps.npy"))) if dn_sc is not None else None
    return ours_sc, ours_mp, ad_sc, ad_mp, dn_sc, dn_mp


def _norm_map(m: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(m, 2), np.percentile(m, 99.8)
    return np.clip((m - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def plot_qualitative_grid(cases: List[Tuple[str, str]], title: str):
    \"\"\"cases: lista de (categoria, modo) onde modo in {'tp_win', 'hard_fn', 'hard_fp'}\"\"\"
    nrows = len(cases)
    fig, axes = plt.subplots(nrows, 5, figsize=(15.5, 3.0 * nrows))
    if nrows == 1:
        axes = axes[None, :]
    col_titles = ["Imagem Teste (256x256)", "Máscara Ground-Truth", "AnomalyDINO (WACV25)", "Dinomaly (CVPR25)", "DINO-MSD-Hybrid (TP2)"]

    for r, (cat, mode) in enumerate(cases):
        ds = U.AnomalyDataset(RAIZ, "visa", cat, split="test", transform=U.transformacao_padrao(256))
        rot = np.array([int(a.rotulo) for a in ds.amostras])
        ours_sc, ours_mp, ad_sc, ad_mp, dn_sc, dn_mp = _load_method_outputs(cat)

        anom_idx = np.where(rot == 1)[0]
        norm_idx = np.where(rot == 0)[0]
        if mode == "tp_win":
            # Seleciona defeito real fortemente detectado e localizado pelo nosso modelo
            pick = anom_idx[np.argsort(ours_sc[anom_idx])[int(0.80 * len(anom_idx))]]
            tag = "TP (Acerto)"
        elif mode == "hard_fn":
            # Defeito real com menor escore no nosso modelo (falso negativo difícil)
            pick = anom_idx[np.argsort(ours_sc[anom_idx])[1]]
            tag = "FN (Defeito Sutil)"
        else:
            # Imagem normal com maior escore no nosso modelo (falso positivo)
            pick = norm_idx[np.argsort(ours_sc[norm_idx])[-1]]
            tag = "FP (Normal Difícil)"

        item = ds[int(pick)]
        img_rgb = U.desnormalizar(item["image"])
        gt_mask = item["mask"][0].numpy()

        axes[r, 0].imshow(img_rgb)
        axes[r, 0].set_ylabel(f"{cat}\\n({tag})", fontsize=10, fontweight="bold")
        axes[r, 1].imshow(img_rgb)
        axes[r, 1].imshow(gt_mask, cmap="Reds", alpha=0.55 * (gt_mask > 0))

        # Rank percentil da amostra dentro da categoria para comparação calibrada entre escalas
        def _pct(sc_arr, i):
            return 100.0 * float(np.mean(sc_arr <= sc_arr[i]))

        for c_idx, (mp_arr, sc_arr) in enumerate([(ad_mp, ad_sc), (dn_mp, dn_sc), (ours_mp, ours_sc)], start=2):
            axes[r, c_idx].imshow(img_rgb)
            if mp_arr is not None:
                axes[r, c_idx].imshow(_norm_map(mp_arr[pick]), cmap="jet", alpha=0.52)
                axes[r, c_idx].set_xlabel(f"score={sc_arr[pick]:.3f} (p{_pct(sc_arr, pick):.0f})", fontsize=8.5)
            else:
                axes[r, c_idx].text(128, 128, "N/D", color="white", ha="center", va="center", fontweight="bold")

        for c in range(5):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10, fontweight="bold")

    plt.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()

# Figura 5: Vitórias e localização precisa (Bônus +1 pt)
plot_qualitative_grid([
    ("capsules", "tp_win"),
    ("chewinggum", "tp_win"),
    ("pcb4", "tp_win"),
    ("pipe_fryum", "tp_win"),
], "Figura 5 — Exemplos Visuais de Localização e Vitórias do DINO-MSD-Hybrid (Bônus +1 pt)")

# Figura 6: Casos difíceis e análise de erros onde baselines oficiais superam nossa solução
plot_qualitative_grid([
    ("macaroni2", "hard_fn"),
    ("candle", "hard_fp"),
    ("pcb2", "hard_fn"),
], "Figura 6 — Análise Honesta de Erros: Casos Difíceis em macaroni2, candle e pcb2 (FN/FP)")
"""))

# =============================================================================
# CÉLULA 11 — CUSTO COMPUTACIONAL E ANÁLISE EXECUTIVA PARA A INSPECIA
# =============================================================================
cells.append(code_cell("""
# Tabela de custo computacional comparativo (hardware NVIDIA L4)
tr_total_ours = sum(v["train_sec"] for v in tempos_ours.values())
inf_mean_ours = float(np.mean([v["inference_ms_per_img"] for v in tempos_ours.values()]))

df_custo = pd.DataFrame([
    {
        "Método": "TP1 CNN (SS-CDA ResNet-34)",
        "Backbone": "ResNet-34 (CNN)",
        "Parâm. Treináveis": "1,48M / cat",
        "Treino Total (12 cat.)": "~14 min",
        "Inferência (ms/img)": "~18 ms",
        "Img AUROC (%)": round(tab_tp1["img_auroc"].values[-1], 2),
        "AU-PRO (%)": round(tab_tp1["au_pro"].values[-1], 2),
    },
    {
        "Método": "AnomalyDINO (WACV 2025)",
        "Backbone": "DINOv2 ViT-S/14",
        "Parâm. Treináveis": "0 (sem treino)",
        "Treino Total (12 cat.)": "10,3 min (banco k-NN)",
        "Inferência (ms/img)": "105,8 ms",
        "Img AUROC (%)": round(tab_anomalydino["img_auroc"].values[-1], 2),
        "AU-PRO (%)": round(tab_anomalydino["au_pro"].values[-1], 2),
    },
    {
        "Método": "Dinomaly (CVPR 2025, unif.)",
        "Backbone": "DINOv2 ViT-B/14-reg",
        "Parâm. Treináveis": "~58,4M (único)",
        "Treino Total (12 cat.)": "38,5 min (5k iters)",
        "Inferência (ms/img)": "35,6 ms",
        "Img AUROC (%)": round(tab_dinomaly["img_auroc"].values[-1], 2),
        "AU-PRO (%)": round(tab_dinomaly["au_pro"].values[-1], 2),
    },
    {
        "Método": "DINO-MSD-Hybrid (Nossa TP2)",
        "Backbone": "DINOv2 ViT-B/14-reg",
        "Parâm. Treináveis": f"{n_tr/1e6:.2f}M / cat",
        "Treino Total (12 cat.)": f"{tr_total_ours/60:.1f} min (650 passos/cat)",
        "Inferência (ms/img)": f"{inf_mean_ours:.1f} ms (decod.) + ~12 ms (ViT)",
        "Img AUROC (%)": round(tab_ours["img_auroc"].values[-1], 2),
        "AU-PRO (%)": round(tab_ours["au_pro"].values[-1], 2),
    },
])
display(df_custo)
"""))

cells.append(md_cell("""
## 7. Análise Crítica e Conclusão para o Cliente (*InspecIA*)

### 7.1 O que o Vision Transformer trouxe em relação à nossa CNN do TP1?
A troca do *backbone* convolucional do TP1 (**SS-CDA ResNet-34**, `85,92%` Img AUROC / `80,41%` AU-PRO) pelo **DINOv2 ViT-B/14-reg** acoplado ao nosso decodificador reverso híbrido (**DINO-MSD-Hybrid**, `97,52%` Img AUROC / `96,42%` AU-PRO) produziu um salto estrutural em **todas as 12 categorias do VisA**:
- **Detecção em nível de imagem:** ganho médio de **+11,60 pontos percentuais** (com ganhos superiores a **+20 pp** em categorias multi-instância e desalinhas como `macaroni2`: `63,08% → 92,25%`, `capsules`: `74,47% → 97,83%` e `macaroni1`: `78,10% → 96,84%`).
- **Localização pixel a pixel (Bônus):** ganho médio de **+1,88 pp** em AUROC de pixel (`97,14% → 99,02%`) e **+16,01 pp** em AU-PRO@30% (`80,41% → 96,42%`), eliminando falsos positivos de borda e textura fina.
- **Prova causal via ablação (O1 e O2):** Na ablação controlada mantendo exatamente o mesmo decodificador e o mesmo treinamento, trocar o codificador DINOv2 pela ResNet-34 derruba o desempenho para `83,68%` Img AUROC e `69,10%` AU-PRO (**-13,84 pp / -27,32 pp**). Por outro lado, remover o treinamento do decodificador (`DINOv2 Congelado + k-NN`) reduz o resultado para `94,99%` Img AUROC e `92,65%` AU-PRO (**-2,53 pp / -3,77 pp**), provando que **tanto a autoatenção do Transformer quanto o nosso componente treinado contribuem substancialmente**.

### 7.2 Onde nossa solução ganha e onde perde frente aos Baselines Oficiais?
- **Frente ao AnomalyDINO (WACV 2025 — `97,12%` Img / `98,94%` Px / `95,82%` PRO):**
  - Nossa solução **vence na média das três métricas** (**+0,40 pp** em Img AUROC, **+0,08 pp** em Px AUROC e **+0,60 pp** em AU-PRO), superando o AnomalyDINO em **8 das 12 categorias** de detecção — com destaque para `macaroni2` (`92,25%` vs. `88,61%`, **+3,64 pp**) e `macaroni1` (`96,84%` vs. `95,04%`, **+1,80 pp**), onde o banco de memória sem treino sofre com variações de pose de múltiplos objetos. Além disso, nossa inferência é **~4× mais rápida** (sem busca *k*-NN por imagem contra centenas de milhares de vetores nem PCA por amostra).
  - O AnomalyDINO vence ligeiramente em `candle` (`96,30%` vs. `95,49%`), `capsules` (`98,80%` vs. `97,83%`) e `pcb1` (`98,65%` vs. `97,59%`), beneficiado pelo redimensionamento que preserva razão de aspecto ($672\\times 448$ em imagens retangulares) e pela máscara de fundo PCA em objetos sobre fundo uniforme.
- **Frente ao Dinomaly (CVPR 2025 — `98,42%` Img / `98,84%` Px / `96,20%` PRO):**
  - Nossa solução **supera o Dinomaly nas duas métricas de localização** (**99,02%** vs. **98,84%** em Px AUROC e **96,42%** vs. **96,20%** em AU-PRO) e também vence em detecção nas categorias `fryum` (`98,80%` vs. `98,62%`), `pcb4` (`99,73%` vs. `99,58%`) e `pipe_fryum` (`99,24%` vs. `98,94%`), graças ao quadro completo $448\\times 448$ sem recorte de bordas e ao viés espacial $3\\times 3$ do decodificador híbrido.
  - O Dinomaly mantém vantagem de **+0,90 pp** na média de detecção de imagem, concentrada sobretudo em `candle` (`98,84%` vs. `95,49%`), `macaroni2` (`94,78%` vs. `92,25%`) e `pcb2` (`98,97%` vs. `96,90%`). A causa principal é estrutural: o Dinomaly treina um decodificador de **8 camadas (~58M parâmetros)** conjuntamente sobre **7.795 imagens de todas as 12 categorias** mantendo os tokens `[CLS]` e os 4 registradores na sequência do decodificador, o que fortalece a regularização semântica em categorias com múltiplas instâncias soltas.

### 7.3 Veredito Prático para a *InspecIA*
**Sim — a troca das CNNs por Vision Transformers (`DINOv2`) vale plenamente a pena.** Com números auditados no protocolo oficial, o ganho é de **+11,60 pp em detecção** e **+16,01 pp em localização regional (AU-PRO)** mantendo latência viável em linha de produção (~15–20 ms/imagem em GPU). Para a operação da *InspecIA*, a arquitetura **DINO-MSD-Hybrid** oferece uma vantagem operacional decisiva sobre modelos unificados gigantes: ao introduzir um novo produto na fábrica, basta treinar um decodificador leve (21,3M parâmetros) em **~1 minuto na GPU** sobre fotos normais do novo SKU, sem precisar retreinar nem recalibrar os demais produtos já em produção.
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Notebook gerado com sucesso: {OUT_NB} ({len(cells)} células)")
