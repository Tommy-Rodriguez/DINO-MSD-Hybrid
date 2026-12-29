#!/usr/bin/env python3
"""Compile the 7-page widescreen editorial TP2 slide deck (HTML/SVG -> PDF via headless Brave)."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

BASE = Path("/home/jordan13/Cursos2/Deep Learning/tp2")
ASSETS = BASE / "slides_assets"
TILES = ASSETS / "tiles"
OUT_HTML = ASSETS / "slides_tp2.html"
OUT_PDF = BASE / "jordan-correa_tommy-rodriguez-slides.pdf"


def b64_img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_svg_architecture() -> str:
    """Crisp vector SVG diagram of DINO-MSD-Hybrid architecture (980x286 viewBox)."""
    return """
    <svg viewBox="0 0 980 286" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <defs>
        <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#1E3A5F"/>
        </marker>
        <marker id="arr-hero" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#C44D34"/>
        </marker>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#2A7B76"/>
        </marker>
        <pattern id="patchGrid" width="11" height="11" patternUnits="userSpaceOnUse">
          <path d="M 11 0 L 0 0 0 11" fill="none" stroke="#CBD5E1" stroke-width="0.7"/>
        </pattern>
      </defs>

      <!-- Subtle stage zone bands -->
      <rect x="6" y="8" width="326" height="270" rx="8" fill="#F4F6F9" stroke="#DCE3EC" stroke-width="1"/>
      <text x="18" y="25" font-family="Noto Sans" font-size="9.0" font-weight="700" fill="#1E3A5F" letter-spacing="0.9">1. CODIFICADOR CONGELADO (O1)</text>

      <rect x="344" y="8" width="414" height="270" rx="8" fill="#FDF6F4" stroke="#F0D5CE" stroke-width="1"/>
      <text x="356" y="25" font-family="Noto Sans" font-size="9.0" font-weight="700" fill="#C44D34" letter-spacing="0.8">2. COMPONENTE TREINADO — DENOISING + DECODIFICADOR (O2 · R3)</text>

      <rect x="770" y="8" width="204" height="270" rx="8" fill="#F2F8F7" stroke="#CBE3E0" stroke-width="1"/>
      <text x="782" y="25" font-family="Noto Sans" font-size="9.0" font-weight="700" fill="#2A7B76" letter-spacing="0.9">3. RECONSTRUÇÃO &amp; MAPA</text>

      <!-- STEP 1: Input Image 448x448 -->
      <rect x="18" y="78" width="88" height="88" rx="6" fill="#FFFFFF" stroke="#1E3A5F" stroke-width="1.6"/>
      <rect x="26" y="86" width="72" height="72" rx="3" fill="url(#patchGrid)" stroke="#94A3B8" stroke-width="0.8"/>
      <rect x="59" y="108" width="11" height="11" fill="#C44D34" opacity="0.88"/>
      <text x="62" y="185" text-anchor="middle" font-family="Noto Sans" font-size="11.5" font-weight="700" fill="#14213D">Entrada RGB</text>
      <text x="62" y="201" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="10" fill="#52607A">448×448</text>
      <text x="62" y="217" text-anchor="middle" font-family="Noto Sans" font-size="9.5" fill="#2A7B76" font-weight="700">100% sem recorte</text>

      <!-- Arrow 1 -> 2 -->
      <line x1="106" y1="122" x2="132" y2="122" stroke="#1E3A5F" stroke-width="2" marker-end="url(#arr-navy)"/>

      <!-- STEP 2: DINOv2 ViT-B/14-reg (wider so monospace tag fits cleanly inside!) -->
      <rect x="138" y="56" width="182" height="134" rx="7" fill="#1E3A5F"/>
      <text x="229" y="80" text-anchor="middle" font-family="Noto Sans" font-size="12.5" font-weight="700" fill="#FFFFFF">DINOv2 ViT-B/14-reg</text>
      <text x="229" y="96" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="8.8" fill="#CBD5E1">86,6M params · LVD-142M</text>
      <rect x="152" y="107" width="154" height="24" rx="4" fill="#2B4C78"/>
      <text x="229" y="123" text-anchor="middle" font-family="Noto Sans" font-size="10" font-weight="700" fill="#FAF8F5">F_low = média(blocos 2..5)</text>
      <rect x="152" y="137" width="154" height="24" rx="4" fill="#2B4C78"/>
      <text x="229" y="153" text-anchor="middle" font-family="Noto Sans" font-size="10" font-weight="700" fill="#FAF8F5">F_high = média(blocos 6..9)</text>
      <text x="229" y="179" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="8.2" fill="#F6C8B8">32×32 = 1.024 tokens · norm=False</text>

      <!-- Frozen tag -->
      <rect x="172" y="202" width="114" height="22" rx="11" fill="#E2E8F0" stroke="#94A3B8" stroke-width="0.9"/>
      <text x="229" y="217" text-anchor="middle" font-family="Noto Sans" font-size="9.3" font-weight="700" fill="#334155">CONGELADO (100%)</text>

      <!-- Skip target path (top dashed arrow to Cosine Loss) -->
      <path d="M 229 56 L 229 41 L 872 41 L 872 68" fill="none" stroke="#1E3A5F" stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#arr-navy)"/>
      <rect x="498" y="30" width="234" height="20" rx="4" fill="#FFFFFF" stroke="#DCE3EC" stroke-width="0.9"/>
      <text x="615" y="43.5" text-anchor="middle" font-family="Noto Sans" font-size="9.4" font-weight="700" fill="#1E3A5F">Alvos limpos do Professor: F_low e F_high</text>

      <!-- Arrow 2 -> 3 (Fusion X) -->
      <line x1="320" y1="123" x2="354" y2="123" stroke="#C44D34" stroke-width="2" marker-end="url(#arr-hero)"/>
      <text x="336" y="112" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="8.8" font-weight="700" fill="#C44D34">X</text>

      <!-- STEP 3: Denoising R3 + Noisy Bottleneck -->
      <rect x="360" y="66" width="176" height="124" rx="7" fill="#FFFFFF" stroke="#C44D34" stroke-width="1.8"/>
      <rect x="360" y="66" width="176" height="26" rx="6" fill="#C44D34"/>
      <text x="448" y="83" text-anchor="middle" font-family="Noto Sans" font-size="10.8" font-weight="700" fill="#FFFFFF">Bottleneck + Denoising (R3)</text>
      <text x="372" y="110" font-family="Noto Sans" font-size="10" font-weight="700" fill="#14213D">• Fusão: X = ½(F_low + F_high)</text>
      <text x="372" y="129" font-family="Noto Sans" font-size="10" fill="#4A5568">• Gaussian Jitter (0,08 · σ_c)</text>
      <text x="372" y="148" font-family="Noto Sans" font-size="10" fill="#4A5568">• Block Masking 2×2 (10%)</text>
      <text x="372" y="167" font-family="Noto Sans" font-size="10" fill="#4A5568">• MLP 768→1536→768 (drop 0,25)</text>
      <text x="448" y="208" text-anchor="middle" font-family="Noto Sans" font-size="9.5" font-weight="700" fill="#9B3721">Bloqueia atalho de identidade</text>
      <text x="448" y="222" text-anchor="middle" font-family="Noto Sans" font-size="9" fill="#64748B">(ruído ativo apenas no treino)</text>

      <!-- Arrow 3 -> 4 -->
      <line x1="536" y1="128" x2="562" y2="128" stroke="#C44D34" stroke-width="2" marker-end="url(#arr-hero)"/>

      <!-- STEP 4: 4-Block Reverse Hybrid Decoder -->
      <rect x="568" y="66" width="176" height="124" rx="7" fill="#FFFFFF" stroke="#C44D34" stroke-width="1.8"/>
      <rect x="568" y="66" width="176" height="26" rx="6" fill="#A33B25"/>
      <text x="656" y="83" text-anchor="middle" font-family="Noto Sans" font-size="10.8" font-weight="700" fill="#FFFFFF">4× Blocos LocalConvMLP</text>
      <rect x="582" y="102" width="148" height="28" rx="4" fill="#FDECE7" stroke="#E8B4A6" stroke-width="0.9"/>
      <text x="656" y="120" text-anchor="middle" font-family="Noto Sans" font-size="10" font-weight="700" fill="#8F311D">DWConv 3×3 (grade 32×32)</text>
      <rect x="582" y="138" width="148" height="28" rx="4" fill="#FDECE7" stroke="#E8B4A6" stroke-width="0.9"/>
      <text x="656" y="156" text-anchor="middle" font-family="Noto Sans" font-size="10" font-weight="700" fill="#8F311D">MLP 1×1 + Conexão Residual</text>
      <text x="656" y="182" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="9.0" fill="#52607A">Saídas: F̂_low e F̂_high</text>

      <!-- Trainable badge -->
      <rect x="578" y="202" width="156" height="22" rx="11" fill="#FDECE7" stroke="#C44D34" stroke-width="1"/>
      <text x="656" y="217" text-anchor="middle" font-family="Noto Sans" font-size="9.4" font-weight="700" fill="#C44D34">21,30M PARAMS · 650 PASSOS</text>
      <text x="656" y="238" text-anchor="middle" font-family="Noto Sans" font-size="9.2" fill="#52607A">AdamW · Warmup 80 · Cosine</text>

      <!-- Arrow 4 -> 5 -->
      <line x1="744" y1="128" x2="778" y2="128" stroke="#2A7B76" stroke-width="2" marker-end="url(#arr-teal)"/>

      <!-- STEP 5: Cosine Distance + Map & Score -->
      <rect x="784" y="72" width="176" height="68" rx="7" fill="#2A7B76"/>
      <text x="872" y="94" text-anchor="middle" font-family="Noto Sans" font-size="11.0" font-weight="700" fill="#FFFFFF">Distância Cosseno Multi-Escala</text>
      <text x="872" y="112" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="9.1" fill="#DFF4F2">1 − cos(F, F̂) · HM top-10%</text>
      <text x="872" y="128" text-anchor="middle" font-family="Noto Sans" font-size="9.0" fill="#E6F7F5">Treino só em normais (val_cos)</text>

      <!-- Arrow down inside zone 3 -->
      <line x1="872" y1="140" x2="872" y2="164" stroke="#2A7B76" stroke-width="1.8" marker-end="url(#arr-teal)"/>

      <!-- Final Output box -->
      <rect x="784" y="170" width="176" height="78" rx="7" fill="#FFFFFF" stroke="#2A7B76" stroke-width="1.6"/>
      <text x="872" y="191" text-anchor="middle" font-family="Noto Sans" font-size="11" font-weight="700" fill="#14213D">Saídas de Inspeção</text>
      <text x="872" y="210" text-anchor="middle" font-family="Noto Sans" font-size="9.8" fill="#2A7B76" font-weight="700">Mapa 256×256 (Gauss σ=4)</text>
      <text x="872" y="227" text-anchor="middle" font-family="Noto Sans" font-size="9.8" fill="#C44D34" font-weight="700">Score Imagem = Média Top-1%</text>
      <text x="872" y="242" text-anchor="middle" font-family="JetBrainsMono NF, Liberation Mono" font-size="8.4" fill="#64748B">~16,5 ms/img total (GPU L4)</text>
    </svg>
    """


def build_qualitative_rows_html() -> str:
    rows = [
        {
            "key": "capsules",
            "name": "capsules",
            "badge": "VITÓRIA · SEM RECORTE",
            "badge_cls": "badge-win",
            "note": "Dinomaly mostra borda 392; nosso mapa isola o defeito limpo.",
            "scores": ["", "", "0.222 (p86)", "0.144 (p84)", "0.210 (p88)"],
        },
        {
            "key": "pcb4",
            "name": "pcb4",
            "badge": "VITÓRIA · 99,73% IMG",
            "badge_cls": "badge-win",
            "note": "Supera Dinomaly (99,58%) com fundo limpo e foco exato.",
            "scores": ["", "", "0.197 (p96)", "0.147 (p94)", "0.198 (p91)"],
        },
        {
            "key": "macaroni2",
            "name": "macaroni2",
            "badge": "ERRO (FN) · 3 PIXELS",
            "badge_cls": "badge-err",
            "note": "Micro-lasca de 3 px em 4 peças soltas desafia todos os modelos.",
            "scores": ["", "", "0.068 (p28)", "0.059 (p44)", "0.075 (p33)"],
        },
    ]
    out = []
    for r in rows:
        cells = []
        for ci in range(5):
            uri = b64_img(TILES / f"{r['key']}_c{ci}.png")
            hero_cls = " q-hero-cell" if ci == 4 else ""
            sc = f'<div class="q-score">{r["scores"][ci]}</div>' if r["scores"][ci] else '<div class="q-score">&nbsp;</div>'
            cells.append(f'<div class="q-cell{hero_cls}"><img src="{uri}" alt="{r["name"]} col {ci}"/>{sc}</div>')
        out.append(
            f'<div class="q-row">'
            f'  <div class="q-meta">'
            f'    <div class="q-cat">{r["name"]}</div>'
            f'    <div class="q-badge {r["badge_cls"]}">{r["badge"]}</div>'
            f'    <div class="q-note">{r["note"]}</div>'
            f'  </div>'
            f'  {"".join(cells)}'
            f'</div>'
        )
    return "\n".join(out)


def build_html() -> str:
    chart4 = b64_img(ASSETS / "fig_slide4_sota_12cats.png")
    chart5 = b64_img(ASSETS / "fig_slide5_ablation_convergence.png")
    svg_arch = build_svg_architecture()
    qual_rows = build_qualitative_rows_html()

    footer_left = "BCC406 · DECOM / UFOP · TP2 (Trilha A + Bônus) — Jordan Correa &amp; Tommy Rodriguez"

    def footer(n: int) -> str:
        return f'<footer class="slide-footer"><span>{footer_left}</span><span class="page-num">{n} / 7</span></footer>'

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>TP2 BCC406 — Vision Transformers na Detecção e Localização de Anomalias Industriais</title>
<style>
@page {{
  size: 280mm 157.5mm;
  margin: 0;
}}
:root {{
  --bg: #FAF8F5;
  --card: #FFFFFF;
  --border: #E0D9CE;
  --navy: #121E36;
  --navy-mid: #1E3A5F;
  --ink: #14213D;
  --muted: #4D5B72;
  --hero: #C44D34;
  --hero-soft: #FBF0EC;
  --teal: #2A7B76;
  --teal-soft: #ECF6F5;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: 280mm;
  margin: 0;
  padding: 0;
  font-family: "Noto Sans", "Liberation Sans", sans-serif;
  color: var(--ink);
  background: var(--bg);
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.slide {{
  width: 280mm;
  height: 157.5mm;
  position: relative;
  overflow: hidden;
  page-break-after: always;
  break-after: page;
  background: var(--bg);
  padding: 9.5mm 12.5mm 8.5mm 12.5mm;
  display: flex;
  flex-direction: column;
}}
.slide:last-child {{
  page-break-after: auto;
  break-after: auto;
}}

/* ---------------- SLIDE 1: COVER ---------------- */
.slide-cover {{
  background: var(--navy);
  color: #FAF8F5;
  padding: 0;
  display: flex;
  flex-direction: row;
}}
.cover-spine {{
  width: 4.5mm;
  height: 100%;
  background: var(--hero);
  flex-shrink: 0;
}}
.cover-body {{
  flex: 1;
  padding: 18mm 18mm 14mm 18mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  position: relative;
  z-index: 2;
}}
.cover-grid-bg {{
  position: absolute;
  right: 0;
  top: 0;
  width: 102mm;
  height: 157.5mm;
  opacity: 0.95;
  z-index: 1;
  pointer-events: none;
}}
.cover-kicker {{
  font-size: 9.2pt;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: #E3A795;
  text-transform: uppercase;
  margin-bottom: 8mm;
}}
.cover-title {{
  font-size: 31pt;
  font-weight: 800;
  line-height: 1.13;
  letter-spacing: -0.02em;
  color: #FAF8F5;
  max-width: 182mm;
  margin-bottom: 6mm;
}}
.cover-sub {{
  font-size: 13.5pt;
  font-weight: 400;
  line-height: 1.42;
  color: #CBD5E1;
  max-width: 170mm;
}}
.cover-rule {{
  width: 34mm;
  height: 1.1mm;
  background: var(--hero);
  margin: 7mm 0 6mm 0;
}}
.cover-meta-grid {{
  display: grid;
  grid-template-columns: 1.65fr 0.85fr 1.45fr 0.35fr;
  gap: 7mm;
  border-top: 0.35mm solid rgba(255,255,255,0.16);
  padding-top: 5.5mm;
  max-width: 228mm;
}}
.meta-label {{
  font-size: 7.5pt;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #94A3B8;
  margin-bottom: 1.2mm;
}}
.meta-val {{
  font-size: 10.4pt;
  font-weight: 600;
  color: #F8FAFC;
  white-space: nowrap;
}}

/* ---------------- STANDARD HEADER & FOOTER ---------------- */
.slide-header {{
  margin-bottom: 3.8mm;
  flex-shrink: 0;
}}
.kicker {{
  font-size: 8.0pt;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: var(--hero);
  margin-bottom: 1.2mm;
}}
.slide-title {{
  font-size: 16.4pt;
  font-weight: 800;
  line-height: 1.15;
  letter-spacing: -0.018em;
  color: var(--ink);
  margin-bottom: 2.2mm;
  white-space: nowrap;
}}
.header-rule {{
  height: 0.45mm;
  width: 100%;
  background: var(--border);
  position: relative;
}}
.header-rule::before {{
  content: "";
  position: absolute;
  left: 0;
  top: -0.25mm;
  width: 24mm;
  height: 0.95mm;
  background: var(--hero);
}}
.slide-footer {{
  margin-top: auto;
  padding-top: 2mm;
  border-top: 0.3mm solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 7.7pt;
  color: #64748B;
  flex-shrink: 0;
}}
.page-num {{
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}}
.mono {{
  font-family: "JetBrainsMono NF", "Liberation Mono", monospace;
  font-size: 8.0pt;
  background: #F1ECE5;
  color: var(--navy-mid);
  padding: 0.35mm 1.3mm;
  border-radius: 0.9mm;
}}

/* ---------------- SLIDE 2: PROTOCOL & BASELINES ---------------- */
.stat-strip {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-radius: 1.8mm;
  padding: 3.0mm 3.8mm;
  margin-bottom: 4.0mm;
  flex-shrink: 0;
}}
.stat-item {{
  padding: 0 3.2mm;
  border-right: 0.3mm solid var(--border);
}}
.stat-item:first-child {{ padding-left: 1mm; }}
.stat-item:last-child {{ border-right: none; }}
.stat-num {{
  font-size: 15.2pt;
  font-weight: 800;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}}
.stat-num.accent {{ color: var(--hero); }}
.stat-lbl {{
  font-size: 8.1pt;
  color: var(--muted);
  margin-top: 0.6mm;
}}
.two-col {{
  display: grid;
  grid-template-columns: 1.03fr 1.0fr;
  gap: 5.0mm;
  flex: 1;
  min-height: 0;
  margin-bottom: 3.0mm;
}}
.panel-card {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-top: 1.1mm solid var(--navy-mid);
  border-radius: 1.6mm;
  padding: 3.6mm 4.8mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  overflow: hidden;
}}
.panel-card.accent-top {{
  border-top-color: var(--hero);
}}
.panel-h {{
  font-size: 11.4pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 2.4mm;
}}
.clean-bullets {{
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 2.3mm;
}}
.clean-bullets li {{
  font-size: 9.5pt;
  line-height: 1.38;
  color: #334155;
  padding-left: 3.8mm;
  position: relative;
}}
.clean-bullets li::before {{
  content: "";
  position: absolute;
  left: 0;
  top: 2.0mm;
  width: 1.7mm;
  height: 1.7mm;
  border-radius: 50%;
  background: var(--hero);
}}
.baseline-box {{
  background: #FAF8F5;
  border: 0.3mm solid var(--border);
  border-left: 1.2mm solid var(--teal);
  border-radius: 1.2mm;
  padding: 2.9mm 3.8mm;
  margin-bottom: 2.8mm;
}}
.baseline-box.navy-bar {{
  border-left-color: var(--navy-mid);
  margin-bottom: 0;
}}
.bl-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 2mm;
  margin-bottom: 1.3mm;
}}
.bl-head .mono {{
  white-space: nowrap;
  flex-shrink: 0;
}}
.bl-title {{
  font-size: 10.3pt;
  font-weight: 800;
  color: var(--ink);
  white-space: nowrap;
}}
.bl-desc {{
  font-size: 9.1pt;
  line-height: 1.38;
  color: #334155;
}}
.rule-strip {{
  display: flex;
  gap: 1.8mm;
  margin-top: 2.2mm;
  flex-wrap: nowrap;
  justify-content: space-between;
}}
.rule-chip {{
  font-size: 7.5pt;
  font-weight: 700;
  padding: 1.0mm 1.8mm;
  border-radius: 1mm;
  background: #F2EFEA;
  color: var(--ink);
  border: 0.25mm solid #D7CFC4;
  white-space: nowrap;
}}

/* ---------------- SLIDE 3: ARCHITECTURE ---------------- */
.arch-stage {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-radius: 1.8mm;
  padding: 2.2mm 3mm;
  flex: 1;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 3.8mm;
}}
.three-pillars {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4.5mm;
  margin-bottom: 2.8mm;
  flex-shrink: 0;
}}
.pillar {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-left: 1.1mm solid var(--navy-mid);
  border-radius: 1.4mm;
  padding: 3.0mm 4.0mm;
}}
.pillar.p-hero {{ border-left-color: var(--hero); }}
.pillar.p-teal {{ border-left-color: var(--teal); }}
.pillar-t {{
  font-size: 9.9pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 1.0mm;
}}
.pillar-b {{
  font-size: 8.9pt;
  line-height: 1.38;
  color: var(--muted);
}}

/* ---------------- SLIDE 4: HERO SOTA CHART ---------------- */
.kpi-bar {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4.0mm;
  margin-bottom: 3.0mm;
  flex-shrink: 0;
}}
.kpi-pill {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-left: 1.3mm solid var(--hero);
  border-radius: 1.4mm;
  padding: 2.1mm 3.8mm;
  display: flex;
  align-items: center;
  gap: 3mm;
}}
.kpi-pill.teal {{ border-left-color: var(--teal); }}
.kpi-pill.navy {{ border-left-color: var(--navy-mid); }}
.kpi-val {{
  font-size: 17.5pt;
  font-weight: 800;
  color: var(--hero);
  font-variant-numeric: tabular-nums;
  line-height: 1;
  white-space: nowrap;
}}
.kpi-pill.teal .kpi-val {{ color: var(--teal); }}
.kpi-pill.navy .kpi-val {{ color: var(--navy-mid); }}
.kpi-txt {{
  display: flex;
  flex-direction: column;
}}
.kpi-name {{
  font-size: 9.1pt;
  font-weight: 700;
  color: var(--ink);
}}
.kpi-sub {{
  font-size: 7.9pt;
  color: var(--muted);
  margin-top: 0.3mm;
}}
.chart-stage {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-radius: 1.8mm;
  padding: 1.8mm 2.2mm;
  flex: 1;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 2.6mm;
  overflow: hidden;
}}
.chart-stage img {{
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}}

/* ---------------- SLIDE 5: DUAL CHART ---------------- */
.insight-bar {{
  background: var(--hero-soft);
  border: 0.3mm solid #E8C5BA;
  border-left: 1.3mm solid var(--hero);
  border-radius: 1.3mm;
  padding: 2.3mm 4mm;
  font-size: 9.1pt;
  line-height: 1.35;
  color: var(--ink);
  margin-bottom: 2.5mm;
  flex-shrink: 0;
}}

/* ---------------- SLIDE 6: QUALITATIVE PLATE ---------------- */
.qual-card {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-radius: 1.8mm;
  padding: 2.4mm 3.8mm 2.2mm 3.8mm;
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  margin-bottom: 2.6mm;
  overflow: hidden;
}}
.q-header {{
  display: grid;
  grid-template-columns: 45mm repeat(5, 1fr);
  gap: 2.8mm;
  align-items: center;
  padding-bottom: 1.2mm;
  border-bottom: 0.35mm solid var(--border);
}}
.q-col-h {{
  text-align: center;
  font-size: 8.6pt;
  font-weight: 800;
  color: var(--ink);
  white-space: nowrap;
}}
.q-col-h.hero-h {{
  color: var(--hero);
  background: var(--hero-soft);
  padding: 0.65mm 1.2mm;
  border-radius: 1mm;
}}
.q-row {{
  display: grid;
  grid-template-columns: 45mm repeat(5, 1fr);
  gap: 2.8mm;
  align-items: center;
}}
.q-meta {{
  padding-right: 1.8mm;
}}
.q-cat {{
  font-size: 10.6pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 0.8mm;
}}
.q-badge {{
  display: inline-block;
  font-size: 7.1pt;
  font-weight: 800;
  letter-spacing: 0.04em;
  padding: 0.55mm 1.6mm;
  border-radius: 0.8mm;
  margin-bottom: 1.0mm;
}}
.badge-win {{
  background: var(--teal-soft);
  color: var(--teal);
  border: 0.25mm solid #A9D6D2;
}}
.badge-err {{
  background: #FEF3E2;
  color: #B45309;
  border: 0.25mm solid #F2CE9B;
}}
.q-note {{
  font-size: 7.9pt;
  line-height: 1.28;
  color: var(--muted);
}}
.q-cell {{
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0.65mm 0.8mm;
  border-radius: 1.1mm;
}}
.q-hero-cell {{
  background: #FFF6F3;
  border: 0.45mm solid #DF9A87;
}}
.q-cell img {{
  width: 20.6mm;
  height: 20.6mm;
  object-fit: cover;
  border-radius: 0.7mm;
  border: 0.25mm solid #D6CFC5;
  display: block;
}}
.q-score {{
  font-family: "JetBrainsMono NF", "Liberation Mono", monospace;
  font-size: 7.2pt;
  color: var(--muted);
  margin-top: 0.55mm;
  line-height: 1.1;
}}
.q-hero-cell .q-score {{
  color: var(--hero);
  font-weight: 700;
}}
.dual-note {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 3.8mm;
  margin-bottom: 2.2mm;
  flex-shrink: 0;
}}
.note-box {{
  background: var(--card);
  border: 0.3mm solid var(--border);
  border-left: 1.2mm solid var(--teal);
  border-radius: 1.2mm;
  padding: 1.8mm 3.2mm;
  font-size: 8.4pt;
  line-height: 1.30;
  color: #334155;
}}
.note-box.err-bar {{
  border-left-color: #B45309;
  background: #FFFDF9;
}}

/* ---------------- SLIDE 7: TABLE & VERDICT ---------------- */
.cost-table-wrap {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-radius: 1.8mm;
  overflow: hidden;
  margin-bottom: 4.5mm;
  flex-shrink: 0;
}}
table.cost-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 9.2pt;
  font-variant-numeric: tabular-nums;
}}
.cost-table thead th {{
  background: var(--navy);
  color: #FAF8F5;
  font-weight: 700;
  text-align: left;
  padding: 2.6mm 3.0mm;
  font-size: 8.4pt;
  letter-spacing: 0.02em;
  white-space: nowrap;
}}
.cost-table thead th.num,
.cost-table tbody td.num {{
  text-align: right;
}}
.cost-table tbody td {{
  padding: 2.35mm 3.0mm;
  border-bottom: 0.3mm solid #EAE4DB;
  color: #334155;
  white-space: nowrap;
}}
.cost-table tbody tr:nth-child(even) {{
  background: #FAF8F5;
}}
.cost-table tbody tr.hero-row {{
  background: #FDEFE9;
}}
.cost-table tbody tr.hero-row td {{
  color: var(--ink);
  font-weight: 700;
  border-top: 0.5mm solid var(--hero);
  border-bottom: 0.5mm solid var(--hero);
}}
.cost-table tbody tr.hero-row td.win-val {{
  color: var(--hero);
  font-weight: 800;
}}
.verdict-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4.5mm;
  flex: 1;
  min-height: 0;
  margin-bottom: 3.0mm;
}}
.v-card {{
  background: var(--card);
  border: 0.35mm solid var(--border);
  border-top: 1.2mm solid var(--navy-mid);
  border-radius: 1.6mm;
  padding: 3.8mm 4.6mm;
  display: flex;
  flex-direction: column;
  justify-content: flex-start;
}}
.v-card.v-hero {{ border-top-color: var(--hero); }}
.v-card.v-teal {{ border-top-color: var(--teal); }}
.v-num {{
  font-family: "JetBrainsMono NF", "Liberation Mono", monospace;
  font-size: 8.8pt;
  font-weight: 700;
  color: var(--hero);
  margin-bottom: 1.4mm;
}}
.v-card.v-teal .v-num {{ color: var(--teal); }}
.v-card.v-navy .v-num {{ color: var(--navy-mid); }}
.v-title {{
  font-size: 10.6pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 1.8mm;
  line-height: 1.24;
}}
.v-body {{
  font-size: 9.0pt;
  line-height: 1.40;
  color: var(--muted);
}}
</style>
</head>
<body>

<!-- ==================== SLIDE 1: COVER ==================== -->
<section class="slide slide-cover">
  <div class="cover-spine"></div>
  <svg class="cover-grid-bg" viewBox="0 0 380 595" xmlns="http://www.w3.org/2000/svg">
    <g stroke="#FAF8F5" stroke-opacity="0.065" stroke-width="1" fill="none">
      <path d="M 40 0 V 595 M 95 0 V 595 M 150 0 V 595 M 205 0 V 595 M 260 0 V 595 M 315 0 V 595 M 370 0 V 595"/>
      <path d="M 0 55 H 380 M 0 110 H 380 M 0 165 H 380 M 0 220 H 380 M 0 275 H 380 M 0 330 H 380 M 0 385 H 380 M 0 440 H 380 M 0 495 H 380 M 0 550 H 380"/>
    </g>
    <rect x="206" y="166" width="53" height="53" fill="#C44D34" fill-opacity="0.22"/>
    <rect x="261" y="166" width="53" height="53" fill="#C44D34" fill-opacity="0.12"/>
    <rect x="206" y="221" width="53" height="53" fill="#C44D34" fill-opacity="0.14"/>
    <rect x="151" y="111" width="53" height="53" fill="#2A7B76" fill-opacity="0.11"/>
    <rect x="261" y="276" width="53" height="53" fill="#FAF8F5" fill-opacity="0.05"/>
    <rect x="206" y="166" width="53" height="53" fill="none" stroke="#C44D34" stroke-opacity="0.55" stroke-width="1.4"/>
  </svg>

  <div class="cover-body">
    <div>
      <div class="cover-kicker">BCC406 · Redes Neurais e Aprendizagem em Profundidade · DECOM / UFOP</div>
      <h1 class="cover-title">Vision Transformers na Detecção e Localização de Anomalias Industriais</h1>
      <p class="cover-sub">Trabalho Prático II (Trilha A + Bônus de Localização) — Estudo Comparativo no Benchmark VisA</p>
      <div class="cover-rule"></div>
    </div>

    <div class="cover-meta-grid">
      <div>
        <div class="meta-label">Autores</div>
        <div class="meta-val">Jordan Correa &amp; Tommy Rodriguez</div>
      </div>
      <div>
        <div class="meta-label">Docente</div>
        <div class="meta-val">Prof. Eduardo Luz</div>
      </div>
      <div>
        <div class="meta-label">Escopo Experimental</div>
        <div class="meta-val">VisA (12 cat.) · DINOv2 + SOTA 2025</div>
      </div>
      <div>
        <div class="meta-label">Ano</div>
        <div class="meta-val">2026</div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== SLIDE 2: CONTEXT, PROTOCOL & BASELINES ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Contexto, Protocolo e Baselines Oficiais</div>
    <h2 class="slide-title">Protocolo rígido no VisA compara nossa CNN do TP1 contra o SOTA de 2025</h2>
    <div class="header-rule"></div>
  </header>

  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num">12 categorias</div>
      <div class="stat-lbl">7.795 train · 864 val · 2.162 test</div>
    </div>
    <div class="stat-item">
      <div class="stat-num">77,30% → 85,92%</div>
      <div class="stat-lbl">Kit ResNet-18 → Nossa CNN (TP1)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num accent">0% vazamento</div>
      <div class="stat-lbl">Seleção só em val (R1) · Test 1× (R2)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num">2 SOTA 2025</div>
      <div class="stat-lbl">Repositórios oficiais reproduzidos</div>
    </div>
  </div>

  <div class="two-col">
    <div class="panel-card">
      <div>
        <div class="panel-h">Demanda da InspecIA &amp; Conformidade (O1–O5, R1–R4)</div>
        <ul class="clean-bullets">
          <li><strong>Objetivo prático:</strong> quantificar se migrar da CNN do TP1 (<span class="mono">SS-CDA ResNet-34</span>, <strong>85,92%</strong> Img / <strong>80,41%</strong> AU-PRO) para Vision Transformers compensa em fábrica.</li>
          <li><strong>Regime One-Class puro:</strong> treino e seleção de hiperparâmetros usam <strong>somente imagens normais</strong> dos splits oficiais <span class="mono">train</span> e <span class="mono">val</span>.</li>
          <li><strong>Avaliação idêntica (R4):</strong> todos os 5 modelos passam por <span class="mono">tp1_utils.avaliar_categoria</span> em Img AUROC, Px AUROC e AU-PRO@30%.</li>
        </ul>
      </div>
      <div class="rule-strip">
        <span class="rule-chip">O1: ViT central</span>
        <span class="rule-chip">O2: Treino próprio</span>
        <span class="rule-chip">R1–R2: Zero leakage</span>
        <span class="rule-chip">R3: Denoising limpo</span>
      </div>
    </div>

    <div class="panel-card accent-top">
      <div>
        <div class="panel-h">Baselines Oficiais Reproduzidos no Mesmo Split (O3/O4)</div>

        <div class="baseline-box">
          <div class="bl-head">
            <span class="bl-title">1. AnomalyDINO (WACV 2025)</span>
            <span class="mono">commit dd35b0f</span>
          </div>
          <p class="bl-desc">
            Backbone <span class="mono">dinov2_vits14</span> (448 menor lado), regime <em>full-shot</em> (<span class="mono">-1</span>) sem treinamento de pesos (0 diff no código). Monta banco de memória <em>k</em>-NN em GPU com máscara de fundo PCA (<em>informed</em>).
          </p>
        </div>

        <div class="baseline-box navy-bar">
          <div class="bl-head">
            <span class="bl-title">2. Dinomaly (CVPR 2025 · Unificado)</span>
            <span class="mono">commit 1f252be</span>
          </div>
          <p class="bl-desc">
            Backbone <span class="mono">dinov2_vitb14_reg</span> (<span class="mono">R448-C392</span>) com decodificador unificado de 8 camadas (~58,4M params). Treinado do zero por 5.000 iters no split <span class="mono">train</span> oficial (<span class="mono">eps=1e-6</span>, sem checkpoints externos).
          </p>
        </div>
      </div>
    </div>
  </div>

  {footer(2)}
</section>

<!-- ==================== SLIDE 3: ARCHITECTURE ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Solução Proposta · DINO-MSD-Hybrid</div>
    <h2 class="slide-title">DINO-MSD-Hybrid une autoatenção global (448×448) a um decodificador reverso</h2>
    <div class="header-rule"></div>
  </header>

  <div class="arch-stage">
    {svg_arch}
  </div>

  <div class="three-pillars">
    <div class="pillar">
      <div class="pillar-t">Quadro completo + <span class="mono">norm=False</span></div>
      <div class="pillar-b">Grade 32×32 cobre <strong>100% da imagem</strong> (sem recorte de 12,5% das bordas) e preserva o contraste de energia entre objeto e fundo liso.</div>
    </div>
    <div class="pillar p-hero">
      <div class="pillar-t">Denoising no espaço de features (R3)</div>
      <div class="pillar-b">Jitter gaussiano adaptativo + mascaramento 2×2 impedem o <em>identity shortcut</em> sem injetar defeitos sintéticos vazados do teste.</div>
    </div>
    <div class="pillar p-teal">
      <div class="pillar-t">Decodificador híbrido eleito no <span class="mono">val</span></div>
      <div class="pillar-b">4 blocos <span class="mono">LocalConvMLP 3×3</span> superaram a atenção linear em <strong>12/12 categorias no <span class="mono">val</span></strong> (<span class="mono">val_cos</span> 0,0551 → 0,0481).</div>
    </div>
  </div>

  {footer(3)}
</section>

<!-- ==================== SLIDE 4: SOTA BENCHMARK RESULTS ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Resultados Principais · Benchmark VisA (12 Categorias)</div>
    <h2 class="slide-title">DINO-MSD-Hybrid atinge 97,52% (+11,6 pp vs. TP1) e lidera localização no VisA</h2>
    <div class="header-rule"></div>
  </header>

  <div class="kpi-bar">
    <div class="kpi-pill">
      <div class="kpi-val">97,52%</div>
      <div class="kpi-txt">
        <span class="kpi-name">Img AUROC Médio</span>
        <span class="kpi-sub">+11,60 pp vs. TP1 · +0,40 pp vs. AnomalyDINO</span>
      </div>
    </div>
    <div class="kpi-pill teal">
      <div class="kpi-val">99,02%</div>
      <div class="kpi-txt">
        <span class="kpi-name">Px AUROC Médio (Bônus)</span>
        <span class="kpi-sub">#1 geral · supera Dinomaly (98,84%) e AD (98,94%)</span>
      </div>
    </div>
    <div class="kpi-pill navy">
      <div class="kpi-val">96,42%</div>
      <div class="kpi-txt">
        <span class="kpi-name">AU-PRO@30% Médio (Bônus)</span>
        <span class="kpi-sub">#1 geral · +16,01 pp sobre a CNN do TP1</span>
      </div>
    </div>
  </div>

  <div class="chart-stage">
    <img src="{chart4}" alt="Comparação Image AUROC nas 12 categorias do VisA"/>
  </div>

  {footer(4)}
</section>

<!-- ==================== SLIDE 5: ABLATIONS & CONVERGENCE ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Estudo de Ablação (O1, O2, R3) e Convergência em Validação</div>
    <h2 class="slide-title">Ablação isola o ganho do ViT (+13,8 pp), do treino (+2,5 pp) e da seleção em val</h2>
    <div class="header-rule"></div>
  </header>

  <div class="chart-stage">
    <img src="{chart5}" alt="Estudo de ablação controlado e curvas de convergência val_cos"/>
  </div>

  <div class="insight-bar">
    <strong>Prova causal sob o mesmo protocolo:</strong> substituir o ViT pela ResNet-34 derruba <strong>−13,84 pp</strong> em Img AUROC e <strong>−27,32 pp</strong> em AU-PRO (O1); remover o treino do decodificador perde <strong>−2,53 pp / −3,77 pp</strong> (O2); a arquitetura final foi escolhida <strong>12/12 vezes pela menor <span class="mono">val_cos</span></strong> (R1).
  </div>

  {footer(5)}
</section>

<!-- ==================== SLIDE 6: QUALITATIVE HEATMAPS & ERRORS ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Análise Qualitativa · Mapas de Localização e Erros Honestos</div>
    <h2 class="slide-title">Quadro completo preserva bordas; micro-defeitos explicam a margem do Dinomaly</h2>
    <div class="header-rule"></div>
  </header>

  <div class="qual-card">
    <div class="q-header">
      <div class="q-col-h" style="text-align:left; color:#52607A;">Categoria / Diagnóstico</div>
      <div class="q-col-h">Imagem Teste</div>
      <div class="q-col-h">Ground-Truth</div>
      <div class="q-col-h">AnomalyDINO</div>
      <div class="q-col-h">Dinomaly (392)</div>
      <div class="q-col-h hero-h">DINO-MSD-Hybrid</div>
    </div>
    {qual_rows}
  </div>

  <div class="dual-note">
    <div class="note-box">
      <strong>Vantagem visual nas bordas e em PCBs:</strong> o quadro completo <span class="mono">448×448</span> elimina a moldura de recorte <span class="mono">392</span> visível no Dinomaly (<span class="mono">capsules</span>) e foca o defeito real sem ruído de fundo (<span class="mono">pcb4</span>).
    </div>
    <div class="note-box err-bar">
      <strong>Análise honesta da margem (−0,90 pp):</strong> em defeitos de ~3 px sobre múltiplas peças soltas (<span class="mono">macaroni2</span>), o decodificador unificado de 8 camadas com tokens <span class="mono">[CLS]</span>+reg do Dinomaly generaliza melhor.
    </div>
  </div>

  {footer(6)}
</section>

<!-- ==================== SLIDE 7: COST & INSPECIA VERDICT ==================== -->
<section class="slide">
  <header class="slide-header">
    <div class="kicker">Custo Computacional e Recomendação Executiva</div>
    <h2 class="slide-title">Veredito para a InspecIA: migrar para ViT traz +16 pp em AU-PRO com 1 min/SKU</h2>
    <div class="header-rule"></div>
  </header>

  <div class="cost-table-wrap">
    <table class="cost-table">
      <thead>
        <tr>
          <th>Método</th>
          <th>Backbone</th>
          <th>Parâm. Trein.</th>
          <th>Treino (12 cat. · L4)</th>
          <th>Inferência (L4)</th>
          <th class="num">Img AUROC</th>
          <th class="num">Px AUROC</th>
          <th class="num">AU-PRO@30%</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Baseline do Kit</td>
          <td>ResNet-18 (CNN)</td>
          <td>0 (sem treino)</td>
          <td>&lt; 2 min</td>
          <td>~12 ms</td>
          <td class="num">77,30%</td>
          <td class="num">95,48%</td>
          <td class="num">74,24%</td>
        </tr>
        <tr>
          <td>TP1 CNN (SS-CDA)</td>
          <td>ResNet-34 (CNN)</td>
          <td>1,48M / cat</td>
          <td>~14 min</td>
          <td>~18 ms</td>
          <td class="num">85,92%</td>
          <td class="num">97,14%</td>
          <td class="num">80,41%</td>
        </tr>
        <tr>
          <td>AnomalyDINO (WACV25)</td>
          <td>DINOv2-S/14</td>
          <td>0 (k-NN)</td>
          <td>10,3 min</td>
          <td>105,8 ms</td>
          <td class="num">97,12%</td>
          <td class="num">98,94%</td>
          <td class="num">95,82%</td>
        </tr>
        <tr>
          <td>Dinomaly (CVPR25, unif.)</td>
          <td>DINOv2-B/14-reg</td>
          <td>~58,4M (único)</td>
          <td>38,5 min (5k iters)</td>
          <td>35,6 ms</td>
          <td class="num"><strong>98,42%</strong></td>
          <td class="num">98,84%</td>
          <td class="num">96,20%</td>
        </tr>
        <tr class="hero-row">
          <td>DINO-MSD-Hybrid (TP2)</td>
          <td>DINOv2-B/14-reg</td>
          <td>21,30M / cat</td>
          <td>14,8 min (~1,2m/cat)</td>
          <td>~16,5 ms (4,5+12)</td>
          <td class="num">97,52%</td>
          <td class="num win-val">99,02% (#1)</td>
          <td class="num win-val">96,42% (#1)</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="verdict-grid">
    <div class="v-card v-hero">
      <div class="v-num">01 · DECISÃO TÉCNICA</div>
      <div class="v-title">Sim — a migração de CNN para ViT compensa amplamente</div>
      <div class="v-body">Ganho estrutural em <strong>12/12 categorias</strong> (+11,60 pp em detecção e +16,01 pp em AU-PRO vs. TP1), eliminando falhas em objetos soltos e multi-instância.</div>
    </div>
    <div class="v-card v-teal">
      <div class="v-num">02 · AGILIDADE FABRIL</div>
      <div class="v-title">~1,2 min por novo SKU e inferência ~6× mais rápida</div>
      <div class="v-body">Ao lançar um novo produto, a InspecIA treina apenas um decodificador leve (21,3M) sobre fotos normais, sem retreinar nem recalibrar linhas já ativas.</div>
    </div>
    <div class="v-card v-navy">
      <div class="v-num">03 · TRADE-OFF TRANSPARENTE</div>
      <div class="v-title">DINO-MSD-Hybrid vs. Dinomaly em produção</div>
      <div class="v-body">Use <strong>DINO-MSD-Hybrid</strong> para localização líder (#1 Px/PRO), baixa latência e catálogo dinâmico; use <strong>Dinomaly</strong> em catálogo fixo se priorizar +0,9 pp em detecção global.</div>
    </div>
  </div>

  {footer(7)}
</section>

</body>
</html>
"""


def main() -> None:
    OUT_HTML.write_text(build_html(), encoding="utf-8")
    cmd = [
        "brave",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={OUT_PDF}",
        "--print-to-pdf-no-header",
        str(OUT_HTML),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Brave PDF export failed ({res.returncode}): {res.stderr}")
    info = subprocess.run(["pdfinfo", str(OUT_PDF)], capture_output=True, text=True, check=True).stdout
    print(f"Built PDF: {OUT_PDF}")
    for line in info.splitlines():
        if any(line.startswith(k) for k in ("Pages:", "Page size:", "File size:")):
            print(" ", line)


if __name__ == "__main__":
    main()
