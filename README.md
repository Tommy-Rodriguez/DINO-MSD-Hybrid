# DINO-MSD-Hybrid — Detección y Localización Industrial de Anomalías con Vision Transformers

Sistema *one-class* de inspección visual industrial que combina un **Vision Transformer congelado (`DINOv2 ViT-B/14-reg`, 12 bloques de autoatención global)** con un **decodificador reverso híbrido `LocalConvMLP` (`use_attention=False`, 21.30M parámetros entrenables)** con *denoising* en espacio de *features*, evaluado bajo protocolo estricto sin fuga de datos sobre las **12 categorías del benchmark VisA (10,821 imágenes)**.

> **Trabajo colaborativo (DECOM / UFOP, 2026 — Redes Neuronales y Aprendizaje en Profundidad):**  
> **Coautores:** **Jordan Rivaldo Correa García** ([@jrcorreaga-cloud](https://github.com/jrcorreaga-cloud)) & **Tommy Rodríguez Zavaleta** ([@Tommy-Rodriguez](https://github.com/Tommy-Rodriguez))
>
> *Nota sobre el historial de Git:* Este proyecto se desarrolló en Google Colab/entorno académico y se consolidó inicialmente como paquete reproducible final para entrega universitaria en la UFOP, por lo que su carga al portafolio parte de esa entrega consolidada. Para revisar mi historial colaborativo multi-commit en proyectos de ingeniería de software, ver [UNISpace](https://github.com/Gruner19/UNISpace) y [RepOP](https://github.com/jrcorreaga-cloud/RepOP).

---

## División Transparente de Contribuciones *(Celda 0 del Notebook)*

| Coautor | Responsabilidades Principales |
| :--- | :--- |
| **Jordan Correa** ([@jrcorreaga-cloud](https://github.com/jrcorreaga-cloud)) | Protocolo oficial de datos y *symlinks* sin fuga (`tp1_utils`, reglas R1–R2); reproducción y auditoría del baseline oficial **Dinomaly (CVPR 2025)**; diseño e implementación del extractor multiescala `DINOv2-ViT-B/14-reg` (`norm=False`, `448×448`) y del decodificador reverso **DINO-MSD-Hybrid**; optimización GPU (`bf16`/TF32) y validación punta a punta del notebook y CSV oficial. |
| **Tommy Rodríguez** ([@Tommy-Rodriguez](https://github.com/Tommy-Rodriguez)) | Reproducción y auditoría del baseline oficial **AnomalyDINO (WACV 2025)** con FAISS GPU; diseño y ejecución sistemática del **estudio de ablación causal de 5 variantes** (CNN ResNet-34 vs. ViT, DINOv2 congelado *k*-NN vs. decodificador entrenado, decodificador de atención lineal vs. híbrido `LocalConvMLP`, y efecto de *Feature Jitter* + *Block Masking*); visualizaciones cualitativas de aciertos y fallos, análisis crítico por categoría y redacción final del informe. |

---

## Resultados Principales (Benchmark VisA — Promedio en 12 Categorías)

| Modelo | Image AUROC | Pixel AUROC | AU-PRO@30% | Inferencia (GPU NVIDIA L4) | Notas de Evaluación (Protocolo `tp1_utils`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dinomaly** *(CVPR 2025 — SOTA)* | **98.42 % (#1)** | 98.84 % | 96.20 % | 35.6 ms/img | **Líder en detección de imagen** (+0.90 pp). Entrenado desde cero en nuestro protocolo por **5,000 iteraciones** unificadas *(checkpoint intermedio oficial frente a las 10,000 por defecto del paper)*. |
| **DINO-MSD-Hybrid (Nuestro — TP2)** | 97.52 % | **99.02 % (#1)** | **96.42 % (#1)** | **~16.5 ms/img** *(4.5 ms decod. + ~12 ms ViT)* | **Líder en ambas métricas de localización**; **~6.4× más rápido que AnomalyDINO** y **~2.2× más rápido que Dinomaly**. |
| **AnomalyDINO** *(WACV 2025 — SOTA)* | 97.12 % | 98.94 % | 95.82 % | 105.8 ms/img | Full-shot (`-1`) con `dinov2_vits14` sin entrenamiento (banco *k*-NN). |
| **CNN Baseline** *(SS-CDA ResNet-34 — TP1)* | 85.92 % | 97.14 % | 80.41 % | ~18.0 ms/img | Referencia convolucional del TP1 (**+11.60 pp Img AUROC / +16.01 pp AU-PRO** al pasar a TP2). |
| **Baseline Kit** *(ResNet-18)* | 77.30 % | 95.48 % | 74.24 % | — | Referencia base del enunciado. |

### Comparativa frente al Estado del Arte (12 categorías VisA)
![Comparativa SOTA en 12 categorías](assets/fig_slide4_sota_12cats.png)

---

## Estudio de Ablación Causal (5 Variantes — 12 Categorías VisA)

Una contribución clave del estudio fue aislar **de dónde proviene cada ganancia** y comparar empíricamente un decodificador con atención lineal frente a un decodificador híbrido convolucional-MLP (`use_attention=False`):

| Variante Evaluada | Image AUROC | Pixel AUROC | AU-PRO@30% | Conclusión Causal |
| :--- | :---: | :---: | :---: | :--- |
| 1. `ablation_cnn_backbone` *(ResNet-34 + mismo decod.)* | 83.68 % | 94.85 % | 69.10 % | Cambiar el backbone ViT por CNN cae **-13.84 pp Img / -27.32 pp PRO**: la autoatención global del ViT es el motor principal. |
| 2. `ablation_frozen_knn` *(DINOv2 congelado, 0 treino)* | 94.99 % | 97.54 % | 92.65 % | Sin decodificador entrenado cae **-2.53 pp Img / -3.77 pp PRO**. |
| 3. `ablation_no_jitter` *(DINO-MSD-Attn sin Jitter/Masking)* | 96.31 % | 98.95 % | 95.86 % | Quitar perturbaciones en *features* (*Regra R3*) reduce generalización (**-1.21 pp** vs. final). |
| 4. `dinomsd_attn` *(Decod. Atención Lineal, `use_attention=True`, 25.99M)* | 96.51 % | 98.99 % | 95.85 % | Variante con atención lineal (`val_cos = 0.0551`). |
| 5. **`DINO-MSD-Hybrid`** *(Decod. Híbrido `LocalConvMLP`, `use_attention=False`, 21.30M)* | **97.52 %** | **99.02 %** | **96.42 %** | **+1.01 pp sobre atención lineal** con **4.69M menos parámetros**; ganó en **12/12 categorías** en validación (`val_cos = 0.0481`). |

### Estudio de Ablación y Convergencia en Validación
![Estudio de ablación y convergencia](assets/fig_slide5_ablation_convergence.png)

---

## Arquitectura Verificada en Código (`jordan-correa_tommy-rodriguez.ipynb`)

- **Extractor Vision Transformer congelado (O1):** `DINOv2 ViT-B/14-reg` (`86.58M` parámetros, preentrenado exclusivamente en LVD-142M sin datos de anomalías) a resolución completa **448×448** (`32×32 = 1,024 tokens`, sin recorte central), extrayendo capas intermedias `[2..5]` (`F_low`) y `[6..9]` (`F_high`) con `norm=False` para preservar la energía relativa objeto vs. fondo.
- **Decodificador Reverso Híbrido entrenado (O2 — `use_attention=False`):** *Bottleneck* ruidoso con **Feature-Space Gaussian Jitter** (`0.08`), **Block Masking 2×2** (`10 %`) y `Dropout(0.25)` + 4 bloques **`LocalConvMLP`** (`21.30M` parámetros entrenables) entrenados exclusivamente sobre `train` (650 pasos/categoría, `bf16`/TF32, pérdida coseno *Global Hard-Mining*).
- **Protocolo *One-Class* sin fuga (R1–R2):** Entrenamiento y selección de *checkpoint* (`val_cos`) usan únicamente `train` y `val`; el split `test` se evalúa una sola vez al final.

---

## Cómo Explorar el Proyecto y Ver Resultados (Sin GPU)

1. **Notebook completo ejecutado (con los 6 gráficos y mapas de anomalías embebidos):**  
   Abre [`jordan-correa_tommy-rodriguez.ipynb`](jordan-correa_tommy-rodriguez.ipynb) directamente aquí en GitHub, VS Code o Google Colab.
2. **Resumen interactivo en terminal Python (0 dependencias externas, sin GPU):**
   ```bash
   python ver_resultados.py
   ```
3. **Presentación visual:**  
   Consulta [`jordan-correa_tommy-rodriguez-slides.pdf`](jordan-correa_tommy-rodriguez-slides.pdf).

---

## Estructura del Repositorio

```text
DINO-MSD-Hybrid/
├── README.md
├── ver_resultados.py                        # Visor rápido en Python (métricas, ablaciones y velocidad — sin GPU)
├── jordan-correa_tommy-rodriguez.ipynb      # Notebook principal ejecutado (6 gráficos embebidos)
├── jordan-correa_tommy-rodriguez.csv        # Tabla oficial de resultados (12 categorías + MEDIA)
├── jordan-correa_tommy-rodriguez-slides.pdf # Presentación final
├── assets/                                  # Gráficos SOTA y ablaciones
├── results/                                 # Resultados JSON/CSV y metadatos reproducibles (DINO-MSD, Dinomaly, AnomalyDINO)
└── scripts/                                 # Scripts PyTorch de entrenamiento, ablación, evaluación y profiling
```
