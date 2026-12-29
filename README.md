# DINO-MSD-Hybrid — Detección Industrial de Anomalías con Vision Transformers

Sistema *one-class* de inspección visual industrial basado en **Vision Transformers (DINOv2 ViT-B/14-reg)** con decodificador Transformer reverso de atención global lineal (*Multi-Scale Denoising Reverse-Attention Transformer*), evaluado sobre las **12 categorías del benchmark VisA (10,821 imágenes)** sin fuga de datos.

> **Trabajo colaborativo (DECOM / UFOP, 2026 — Redes Neuronales y Aprendizaje en Profundidad):**  
> **Coautores:** **Tommy Rodríguez Zavaleta** ([@Tommy-Rodriguez](https://github.com/Tommy-Rodriguez)) & **Jordan Rivaldo Correa García** ([@jrcorreaga-cloud](https://github.com/jrcorreaga-cloud))

---

## Resultados Principales (Benchmark VisA — Promedio en 12 Categorías)

| Modelo | Image AUROC | Pixel AUROC | AU-PRO | Observación |
| :--- | :---: | :---: | :---: | :--- |
| **DINO-MSD-Hybrid (Nuestro — TP2)** | **97.52 %** | **99.02 % (#1)** | **96.42 % (#1)** | **16.5 ms/img en GPU NVIDIA L4 (~6× más rápido)** |
| Dinomaly *(CVPR 2025 — SOTA)* | 98.42 % | 98.84 % | 96.20 % | Referencia SOTA oficial |
| AnomalyDINO *(WACV 2025 — SOTA)* | 97.12 % | 98.94 % | 95.82 % | Referencia SOTA oficial |
| CNN Baseline *(SS-CDA ResNet-34 — TP1)* | 85.92 % | 97.14 % | 80.41 % | **+11.6 pp Image AUROC / +16.0 pp AU-PRO** al migrar a ViT + Atención |

### Comparativa frente al Estado del Arte (12 categorías VisA)
![Comparativa SOTA en 12 categorías](assets/fig_slide4_sota_12cats.png)

### Estudio de Ablación Causal y Convergencia en Validación
![Estudio de ablación y convergencia](assets/fig_slide5_ablation_convergence.png)

---

## Arquitectura y Protocolo Metodológico

- **Backbone congelado (O1):** `DINOv2 ViT-B/14` con 4 registros (preentrenado en LVD-142M, sin imágenes de anomalías), operando a resolución completa **448×448** (`32×32 = 1,024 tokens`, preservando magnitud *foreground/background*).
- **Componente entrenado desde cero (O2):** *Bottleneck* con **Feature-Space Gaussian Jitter** + **4 bloques Transformer Reversos con Atención Global Lineal (ELU+1)** entrenados exclusivamente con imágenes normales usando **Global Hard-Mining Cosine Loss** sobre representaciones multiescala (`F_high=[6..9]`, `F_low=[2..5]`).
- **Protocolo *One-Class* estricto (R1–R2):** Entrenamiento, selección de *checkpoint* (`val_cos`) y calibración usan únicamente `train` y `val`; el conjunto `test` se evalúa una única vez al final.
- **Ablaciones causales:** Validación controlada comparando ViT vs. CNN (ResNet-34) y decodificador con vs. sin atención global lineal.

---

## Cómo Explorar el Proyecto y Ver Resultados (Sin GPU)

1. **Notebook completo con gráficos y mapas de calor embebidos:**  
   Abre [`jordan-correa_tommy-rodriguez.ipynb`](jordan-correa_tommy-rodriguez.ipynb) directamente aquí en GitHub, en VS Code o en Google Colab (contiene las 8 celdas ejecutadas y las 6 visualizaciones cualitativas/cuantitativas guardadas).
2. **Resumen interactivo en terminal Python (0 dependencias externas, sin GPU):**
   ```bash
   python ver_resultados.py
   ```
3. **Presentación visual:**  
   Consulta [`jordan-correa_tommy-rodriguez-slides.pdf`](jordan-correa_tommy-rodriguez-slides.pdf) para el resumen ejecutivo y ejemplos visuales de localización de defectos.

---

## Estructura del Repositorio

```text
DINO-MSD-Hybrid/
├── README.md
├── ver_resultados.py                       # Visor rápido en Python (sin GPU)
├── jordan-correa_tommy-rodriguez.ipynb     # Notebook principal ejecutado (6 gráficos embebidos)
├── jordan-correa_tommy-rodriguez.csv       # Tabla oficial de resultados (12 categorías + MEDIA)
├── jordan-correa_tommy-rodriguez-slides.pdf# Presentación final
├── assets/                                 # Gráficos SOTA y ablaciones
├── results/                                # Resultados completos JSON/CSV (DINO-MSD, Dinomaly, AnomalyDINO)
└── scripts/                                # Scripts PyTorch de entrenamiento, ablación, evaluación y profiling
```

> **Nota sobre baselines SOTA:** Las implementaciones originales de *Dinomaly (CVPR 2025)* y *AnomalyDINO (WACV 2025)* se excluyeron como repositorios embebidos para mantener el historial limpio; en `scripts/` y `results/` se incluyen los parches, scripts de evaluación (`eval_dinomaly_kit.py`, `eval_anomalydino_kit.py`) y métricas reproducibles.
