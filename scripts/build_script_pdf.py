#!/usr/bin/env python3
"""Build the publication-grade, 2-student spoken script PDF for the 15-min TP2 defense."""

from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

BASE = Path("/home/jordan13/Cursos2/Deep Learning/tp2")
ASSETS = BASE / "slides_assets"
OUT_HTML = ASSETS / "guion_tp2.html"
OUT_TXT = ASSETS / "guion_spoken_audit.txt"
OUT_PDF = BASE / "jordan-correa_tommy-rodriguez-guion.pdf"

SLIDES_SCRIPT = [
    {
        "num": 1,
        "slide_title": "Vision Transformers na Detecção e Localização de Anomalias Industriais",
        "speaker": "JORDAN",
        "time": "0:00 – 0:45",
        "duration": "45 s",
        "cue": "Señalar el título y presentar a ambos integrantes mirando al profesor.",
        "paragraphs": [
            "Buenas tardes, profesor Eduardo y compañeros. Somos Jordan Correa y Tommy Rodriguez. Hoy presentamos nuestro Trabajo Prático 2 de la Trilha A, incluyendo el bono de localización, enfocado en un problema concreto de la empresa InspecIA: comprobar si migrar de redes convolucionales a Vision Transformers realmente mejora la inspección industrial en el benchmark VisA.",
            "En los próximos quince minutos veremos el protocolo sin fuga de datos y los dos baselines de 2025 que reprodujimos, nuestra arquitectura DINO-MSD-Hybrid, los resultados en las doce categorías, las ablaciones causales, los mapas de calor con aciertos y errores honestos, y cerraremos con el costo computacional y la recomendación final para InspecIA.",
        ],
        "handoff": "Tommy, adelante con el contexto, el protocolo y los baselines oficiales.",
    },
    {
        "num": 2,
        "slide_title": "Protocolo rígido no VisA compara nossa CNN do TP1 contra o SOTA de 2025",
        "speaker": "TOMMY",
        "time": "0:45 – 2:45",
        "duration": "2 min 00 s",
        "cue": "Señalar primero la barra superior de métricas (77,30% → 85,92%) y luego las dos cajas de baselines a la derecha (commits dd35b0f y 1f252be).",
        "paragraphs": [
            "Gracias, Jordan. Partimos exactamente de donde cerramos el TP1. El baseline del kit con ResNet-18 marcaba 77,30% de Image AUROC y 74,24% de AU-PRO. Nuestra CNN del TP1, SS-CDA con ResNet-34, subió esos números a 85,92% en detección y 80,41% en AU-PRO. Ese es el piso que buscamos superar con Vision Transformers.",
            "Trabajamos sobre las doce categorías del VisA respetando las divisiones oficiales: 7.795 imágenes normales en train, 864 normales en val y 2.162 en test. Aquí seguimos cuatro reglas estrictas. En R1, cada decisión de diseño se tomó únicamente mirando el conjunto de validación normal. En R2, evaluamos test una sola vez al final. En R3, no inyectamos defectos sintéticos calibrados con datos de prueba. Y en R4, los cinco modelos pasaron por la misma función oficial tp1_utils.avaliar_categoria.",
            "A la derecha ven los dos baselines estado del arte de 2025 que clonamos de los repositorios originales y corrimos sobre el mismo split, sin pesos preentrenados en anomalías.",
            "Primero, AnomalyDINO de WACV 2025, commit dd35b0f, con cero cambios en el código. Usa DINOv2 ViT-S/14 a 448 píxeles en modo full-shot, sin entrenamiento de pesos: arma un banco de memoria k-NN en GPU con máscara de fondo PCA.",
            "Segundo, Dinomaly de CVPR 2025, commit 1f252be. Usa DINOv2 ViT-B/14 con registros, resolución 448 con recorte central a 392 y un decodificador unificado de ocho capas con 58,4 millones de parámetros. Lo entrenamos desde cero por cinco mil iteraciones sobre nuestras 7.795 imágenes de entrenamiento, usando el eps igual a 1e-6 que recomiendan los autores para evitar NaN.",
        ],
        "handoff": "Con el protocolo y los dos rivales claros, Jordan presenta nuestra propuesta propia.",
    },
    {
        "num": 3,
        "slide_title": "DINO-MSD-Hybrid une autoatenção global (448×448) a um decodificador reverso",
        "speaker": "JORDAN",
        "time": "2:45 – 5:30",
        "duration": "2 min 45 s",
        "cue": "Recorrer el diagrama vectorial de izquierda a derecha: Zona 1 azul (DINOv2 norm=False) → Zona 2 terracota (Denoising R3 + 4× LocalConvMLP) → Zona 3 verde (Cosseno + Mapa 256×256).",
        "paragraphs": [
            "Gracias, Tommy. En el diagrama tienen el flujo completo de nuestra solución: DINO-MSD-Hybrid. La dividimos en tres zonas para distinguir qué está congelado, qué entrenamos nosotros y cómo nace el mapa de anomalía.",
            "A la izquierda, en azul, cumplimos O1. La imagen entra en cuadro completo de 448 por 448, sin recorte central, cubriendo el 100% de la escena. Pasa por DINOv2 ViT-B/14 con cuatro tokens de registro, 100% congelado y preentrenado solo en el conjunto genérico LVD-142M. Eso produce una grilla de 32 por 32, o sea 1.024 tokens. Promediamos los bloques 2 al 5 en F_low y los bloques 6 al 9 en F_high.",
            "Aquí una decisión técnica fue clave: usar norm=False. Aplicar LayerNorm a cada token igualaría la energía del fondo vacío con la de los objetos reales, generando ruido en categorías de fondo liso como cashew o pipe_fryum. Dejar norm=False mantiene ese contraste limpio.",
            "En la zona central terracota está nuestro componente entrenado desde cero, cumpliendo O2 y R3. Fusionamos F_low y F_high en un tensor X y durante el entrenamiento aplicamos tres ruidos controlados: jitter gaussiano proporcional a la desviación por canal, mascaramento de bloques 2 por 2 sobre el 10% de los patches y un bottleneck MLP con dropout de 0,25. Sin ese ruido, el decodificador aprende un atajo de identidad y copia incluso defectos reales en prueba. Con el denoising, queda obligado a reconstruir solo la semántica normal.",
            "Luego el tensor entra a cuatro bloques residuales LocalConvMLP, combinando convolución depthwise 3 por 3 sobre la grilla 32 por 32 con MLP 1 por 1. Son 21,3 millones de parámetros por categoría, entrenados por 650 pasos con AdamW, warmup de 80 pasos y decaimiento coseno. También probamos atención lineal en el decodificador, pero elegimos LocalConvMLP mirando solo la pérdida normal val_cos: venció en las doce categorías, bajando de 0,0551 a 0,0481.",
            "A la derecha medimos la distancia coseno multi-escala con hard-mining del 10%. En inferencia interpolamos el error a 256 por 256 con filtro gaussiano sigma 4 para el mapa, y promediamos el top 1% para el score de imagen.",
        ],
        "handoff": "Ahora Tommy muestra cómo se tradujo esta arquitectura en las doce categorías del VisA.",
    },
    {
        "num": 4,
        "slide_title": "DINO-MSD-Hybrid atinge 97,52% (+11,6 pp vs. TP1) e lidera localização no VisA",
        "speaker": "TOMMY",
        "time": "5:30 – 8:15",
        "duration": "2 min 45 s",
        "cue": "Leer los 3 KPIs arriba, señalar el salto de macaroni2 (+29,2 pp), los rombos terracota (fryum, pcb4, pipe_fryum) y cerrar en la columna sombreada MÉDIA VisA.",
        "paragraphs": [
            "Aquí están los resultados finales del benchmark. Arriba ven las tres métricas promedio de DINO-MSD-Hybrid: 97,52% en Image AUROC, 99,02% en Pixel AUROC y 96,42% en AU-PRO al 30%.",
            "Destacan dos resultados claros. Primero, frente a nuestra CNN del TP1 subimos 11,60 puntos porcentuales en detección y 16,01 puntos en AU-PRO. Segundo, lideramos las dos métricas de localización del bono sobre ambos baselines de 2025: 99,02% en Pixel AUROC frente a 98,94% de AnomalyDINO y 98,84% de Dinomaly; y 96,42% en AU-PRO frente a 96,20% y 95,82%.",
            "Si recorren las barras, el color gris es el TP1 CNN, el verde es AnomalyDINO, el azul marino es Dinomaly y la barra terracota es nuestra solución. El salto frente a la CNN es enorme sobre todo en categorías multi-instancia desalineadas. En capsules pasamos de 74,47% a 97,83%, más de 23 puntos arriba. Y en macaroni2, la categoría más difícil del dataset, subimos de 63,08% a 92,25%: más de 29 puntos sobre el TP1 y 3,64 puntos por encima de AnomalyDINO.",
            "Contra AnomalyDINO ganamos en el promedio de las tres métricas y en ocho de las doce categorías de detección. Contra Dinomaly, los tres rombos terracota señalan donde vencemos directamente: fryum con 98,8%, pcb4 con 99,73% y pipe_fryum con 99,24%.",
            "En la columna final de la media se resume todo: 85,9% del TP1, 97,1% de AnomalyDINO, 97,52% nuestro y 98,42% de Dinomaly. Superamos a AnomalyDINO en todo, somos número uno en localización y quedamos a solo 0,90 puntos de Dinomaly en detección media.",
        ],
        "handoff": "Ahora Jordan demuestra con ablaciones controladas de dónde viene cada uno de esos puntos.",
    },
    {
        "num": 5,
        "slide_title": "Ablação isola o ganho do ViT (+13,8 pp), do treino (+2,5 pp) e da seleção em val",
        "speaker": "JORDAN",
        "time": "8:15 – 10:30",
        "duration": "2 min 15 s",
        "cue": "Bajar fila por fila por el Panel A (1 → 5) señalando las cajas de delta a la derecha; luego señalar el descenso monotónico en el Panel B.",
        "paragraphs": [
            "Una pregunta clave en cualquier estudio con Transformers es si la mejora viene de la autoatención, del entrenamiento propio o simplemente del backbone congelado. El panel A responde eso bajo el mismo protocolo en las doce categorías.",
            "En la primera fila cambiamos solo el backbone por una ResNet-34 manteniendo el mismo decodificador y los 650 pasos de entrenamiento. El resultado cae a 83,68% en Image AUROC y 69,10% en AU-PRO: perdemos 13,84 puntos en detección y 27,32 puntos en AU-PRO. Esa es nuestra prueba directa de O1.",
            "En la segunda fila dejamos intacto el DINOv2 ViT-B/14-reg congelado con las mismas capas a 448 píxeles, pero quitamos el decodificador entrenado y usamos k-NN directo. Quedamos en 94,99% de detección y 92,65% de AU-PRO. Agregar nuestro componente entrenado suma 2,53 puntos en detección y 3,77 puntos en AU-PRO, probando O2.",
            "En la tercera fila quitamos el jitter gaussiano y el mascaramento espacial y bajamos a 96,31%, confirmando el aporte del denoising bajo R3. Finalmente, entre las filas cuatro y cinco pasamos de atención lineal a nuestro híbrido LocalConvMLP: subimos un punto entero, de 96,51% a 97,52%, y lo importante es que elegimos esa variante sin tocar test, únicamente porque bajó val_cos de 0,0551 a 0,0481 en las doce categorías.",
            "A la derecha, en el panel B, ven esas curvas de val_cos del paso 100 al 650 en seis categorías representativas. Todas caen de forma estable después del warmup de 80 pasos, sin divergencias y respetando R1 al pie de la letra.",
        ],
        "handoff": "Pasemos ahora con Tommy a ver los mapas visuales y el análisis honesto de errores.",
    },
    {
        "num": 6,
        "slide_title": "Quadro completo preserva bordas; micro-defeitos explicam a margem do Dinomaly",
        "speaker": "TOMMY",
        "time": "10:30 – 12:45",
        "duration": "2 min 15 s",
        "cue": "Señalar el borde cuadrado azul-verde en Dinomaly (fila capsules), el foco limpio en pcb4, y el punto diminuto de ground-truth en macaroni2.",
        "paragraphs": [
            "Los números resumen el promedio, pero los mapas de anomalía muestran el comportamiento real. Aquí comparamos cinco columnas: imagen de prueba, máscara ground-truth, AnomalyDINO, Dinomaly y, resaltado en terracota, nuestro DINO-MSD-Hybrid.",
            "En la primera fila, capsules, el defecto es una cápsula manchada arriba a la izquierda. Miren la columna de Dinomaly: alrededor de las cápsulas aparece un marco cuadrado verdoso. Es el artefacto directo de recortar 448 a 392 y perder el 12,5% de los bordes. En nuestra columna derecha, como trabajamos a cuadro completo 448 por 448, ese borde desaparece y el pico de calor cae exacto sobre la cápsula defectuosa.",
            "En la segunda fila, pcb4, tenemos una placa electrónica industrial donde logramos 99,73%, superando a Dinomaly. El fondo negro permanece limpio y el mapa coincide con los pines faltantes de la máscara real. Esa nitidez explica por qué lideramos Pixel AUROC y AU-PRO.",
            "En la tercera fila mostramos con honestidad un falso negativo duro en macaroni2. Si miran la máscara ground-truth, el defecto es una micro-lasca de apenas tres píxeles sobre cuatro piezas sueltas. Todos los modelos obtienen percentiles bajos ahí, y en esta clase de variación multi-instancia Dinomaly mantiene su margen de 0,90 puntos en Image AUROC. La razón es estructural: su decodificador unificado de ocho capas y 58 millones de parámetros entrena conjuntamente las 7.795 imágenes y conserva los tokens CLS y de registro dentro del decodificador, dando una regularización global más fuerte.",
        ],
        "handoff": "Para cerrar, Jordan analiza el costo computacional en la última diapositiva y yo presento el veredicto para InspecIA.",
    },
    {
        "num": 7,
        "slide_title": "Veredito para a InspecIA: migrar para ViT traz +16 pp em AU-PRO com 1 min/SKU",
        "speaker": "JORDAN → TOMMY",
        "time": "12:45 – 14:45",
        "duration": "2 min 00 s (1m + 1m)",
        "cue": "Jordan señala las columnas Treino e Inferência de la tabla; Tommy señala las 3 tarjetas inferiores (01, 02, 03) al cerrar.",
        "split_parts": [
            {
                "speaker": "JORDAN",
                "time": "12:45 – 13:45 (1 min 00 s)",
                "paragraphs": [
                    "Para llevar esto a planta, la precisión sin costo operativo no alcanza. En la tabla comparamos los cinco modelos medidos en la misma GPU NVIDIA L4.",
                    "AnomalyDINO no entrena pesos, pero tarda 10,3 minutos en indexar el banco y 105,8 milisegundos por imagen en inferencia por la búsqueda k-NN y la máscara PCA. Dinomaly baja la inferencia a 35,6 milisegundos con un modelo único de 58,4 millones de parámetros, pero requiere 38,5 minutos de entrenamiento unificado; y cada producto nuevo obligaría a reentrenar todo el catálogo.",
                    "DINO-MSD-Hybrid entrena las doce categorías en 14,8 minutos, cerca de 1,2 minutos por producto. En inferencia tarda 16,5 milisegundos totales: 12 del encoder ViT y 4,5 del decodificador. Es seis veces más rápido que AnomalyDINO, más del doble que Dinomaly, y comparable a nuestra CNN del TP1 pero liderando localización.",
                ],
                "handoff": "Con ese balance de costo y precisión, Tommy cierra con la recomendación final para InspecIA.",
            },
            {
                "speaker": "TOMMY",
                "time": "13:45 – 14:45 (1 min 00 s)",
                "paragraphs": [
                    "Nuestra respuesta para InspecIA es directa: sí, migrar de CNNs a Vision Transformers con DINOv2 compensa ampliamente. Ganamos 11,60 puntos en detección y 16,01 puntos en AU-PRO en las doce categorías, manteniendo una latencia industrial cercana a 16,5 milisegundos por imagen.",
                    "En operación diaria, DINO-MSD-Hybrid suma una ventaja práctica clara: para incorporar un nuevo producto basta capturar fotos normales y entrenar un decodificador liviano en poco más de un minuto, sin tocar ni recalibrar las líneas ya activas.",
                    "En resumen, recomendamos DINO-MSD-Hybrid cuando InspecIA priorice localización exacta, baja latencia y catálogo dinámico; y reservar Dinomaly unificado para catálogos fijos cuyo único objetivo sea maximizar esa décima extra en detección global.",
                    "Con esto terminamos nuestra presentación. Muchas gracias, profesor Eduardo y compañeros; quedamos atentos a sus preguntas.",
                ],
                "handoff": "",
            },
        ],
    },
]

QA_BANK = [
    {
        "who": "JORDAN",
        "q": "1. ¿Por qué usaron norm=False al extraer las capas intermedias de DINOv2?",
        "a": "Aplicar LayerNorm por patch normaliza la magnitud de todos los tokens por igual. Eso hace que un patch de fondo uniforme tenga la misma energía que un objeto, amplificando ruido de fondo en categorías como cashew, macaroni2 y pipe_fryum. Con norm=False preservamos la energía natural del primer plano.",
    },
    {
        "who": "JORDAN",
        "q": "2. ¿Cómo garantizan que no hubo fuga de datos (R1–R2) al elegir LocalConvMLP sobre atención lineal?",
        "a": "Evaluamos el conjunto de prueba una única vez al final. La elección entre DINO-MSD-Attn y DINO-MSD-Hybrid se tomó exclusivamente por la distancia coseno de reconstrucción sobre imágenes normales del split val (val_cos): LocalConvMLP obtuvo menor error en las 12/12 categorías (0,0481 vs. 0,0551).",
    },
    {
        "who": "TOMMY",
        "q": "3. ¿Por qué ganan en Px AUROC (99,02%) y AU-PRO (96,42%), pero Dinomaly les gana por 0,90 pp en Image AUROC?",
        "a": "Nuestra ventaja en localización viene del cuadro completo 448×448 sin recorte de bordes (Dinomaly recorta 448→392, perdiendo 12,5% periférico) y del sesgo espacial 3×3. En cambio, Dinomaly entrena un decodificador unificado de 8 capas (~58M params) sobre las 7.795 imágenes reteniendo [CLS] y registros, lo que ayuda en defectos de 3 px sobre objetos sueltos como macaroni2 y candle.",
    },
    {
        "who": "JORDAN",
        "q": "4. ¿Cómo prueban que la mejora viene del Transformer (O1) y del entrenamiento propio (O2)?",
        "a": "Por las dos ablaciones controladas en la Diapositiva 5: cambiar DINOv2 por ResNet-34 en el mismo decodificador hace caer Image AUROC de 97,52% a 83,68% (-13,84 pp) y AU-PRO en -27,32 pp (prueba O1). Quitar el decodificador entrenado y usar k-NN congelado cae a 94,99% Img y 92,65% PRO (-2,53 pp / -3,77 pp, prueba O2).",
    },
    {
        "who": "TOMMY",
        "q": "5. ¿Qué ajustes hicieron en los baselines oficiales para mantener la comparación justa (O3/O4)?",
        "a": "AnomalyDINO corrió con 0 cambios de código (commit dd35b0f). En Dinomaly (commit 1f252be) solo añadimos el soporte de dispositivo, caché algebraico exacto del encoder congelado y el eps=1e-6 documentado en el README oficial para evitar NaN en atención lineal, entrenando desde cero únicamente en train y evaluando test una vez al final.",
    },
    {
        "who": "TOMMY",
        "q": "6. ¿Por qué conviene un decodificador por categoría en planta si Dinomaly usa un solo modelo?",
        "a": "Porque el backbone DINOv2-B/14-reg (86,6M) es compartido y congelado; cada producto solo agrega un decodificador liviano de 21,3M que se entrena en ~1,2 minutos en GPU. Cuando entra un nuevo SKU a la fábrica, no hay que reentrenar ni volver a validar los productos existentes.",
    },
]


def collect_plain_text() -> tuple[str, int, int]:
    all_lines: list[str] = []
    w_jordan = 0
    w_tommy = 0
    for s in SLIDES_SCRIPT:
        if "split_parts" in s:
            for part in s["split_parts"]:
                txt = " ".join(part["paragraphs"] + ([part["handoff"]] if part["handoff"] else []))
                wc = len(re.findall(r"\b\w+\b", txt))
                if part["speaker"] == "JORDAN":
                    w_jordan += wc
                else:
                    w_tommy += wc
                all_lines.extend(part["paragraphs"])
                if part["handoff"]:
                    all_lines.append(part["handoff"])
        else:
            txt = " ".join(s["paragraphs"] + ([s["handoff"]] if s["handoff"] else []))
            wc = len(re.findall(r"\b\w+\b", txt))
            if s["speaker"] == "JORDAN":
                w_jordan += wc
            else:
                w_tommy += wc
            all_lines.extend(s["paragraphs"])
            if s["handoff"]:
                all_lines.append(s["handoff"])
    return "\n\n".join(all_lines), w_jordan, w_tommy


def render_script_blocks() -> str:
    blocks = []
    for s in SLIDES_SCRIPT:
        if "split_parts" in s:
            inner_parts = []
            for p in s["split_parts"]:
                cls = "spk-jordan" if p["speaker"] == "JORDAN" else "spk-tommy"
                badge_cls = "b-jordan" if p["speaker"] == "JORDAN" else "b-tommy"
                paras = "".join(f"<p>{html.escape(t)}</p>" for t in p["paragraphs"])
                ho = (
                    f'<div class="handoff"><strong>Pase de palabra:</strong> “{html.escape(p["handoff"])}”</div>'
                    if p["handoff"]
                    else ""
                )
                inner_parts.append(
                    f'<div class="sub-part {cls}">'
                    f'  <div class="sub-head"><span class="spk-badge {badge_cls}">{p["speaker"]}</span>'
                    f'  <span class="time-tag">{html.escape(p["time"])}</span></div>'
                    f'  <div class="speech">{paras}</div>{ho}'
                    f'</div>'
                )
            blocks.append(
                f'<article class="slide-block split-block">'
                f'  <div class="sb-header">'
                f'    <div class="sb-left"><span class="slide-num">DIAPOSITIVA {s["num"]}</span>'
                f'      <span class="sb-title">{html.escape(s["slide_title"])}</span></div>'
                f'    <div class="sb-right"><span class="spk-badge b-both">JORDAN → TOMMY</span>'
                f'      <span class="time-tag">{html.escape(s["time"])} ({html.escape(s["duration"])})</span></div>'
                f'  </div>'
                f'  <div class="cue-line"><strong>Qué señalar en pantalla:</strong> {html.escape(s["cue"])}</div>'
                f'  {"".join(inner_parts)}'
                f'</article>'
            )
        else:
            cls = "spk-jordan" if s["speaker"] == "JORDAN" else "spk-tommy"
            badge_cls = "b-jordan" if s["speaker"] == "JORDAN" else "b-tommy"
            paras = "".join(f"<p>{html.escape(t)}</p>" for t in s["paragraphs"])
            ho = (
                f'<div class="handoff"><strong>Pase de palabra:</strong> “{html.escape(s["handoff"])}”</div>'
                if s["handoff"]
                else ""
            )
            blocks.append(
                f'<article class="slide-block {cls}">'
                f'  <div class="sb-header">'
                f'    <div class="sb-left"><span class="slide-num">DIAPOSITIVA {s["num"]}</span>'
                f'      <span class="sb-title">{html.escape(s["slide_title"])}</span></div>'
                f'    <div class="sb-right"><span class="spk-badge {badge_cls}">{s["speaker"]}</span>'
                f'      <span class="time-tag">{html.escape(s["time"])} ({html.escape(s["duration"])})</span></div>'
                f'  </div>'
                f'  <div class="cue-line"><strong>Qué señalar en pantalla:</strong> {html.escape(s["cue"])}</div>'
                f'  <div class="speech">{paras}</div>'
                f'  {ho}'
                f'</article>'
            )
    return "\n".join(blocks)


def render_qa_html() -> str:
    items = []
    for item in QA_BANK:
        bcls = "b-jordan" if item["who"] == "JORDAN" else "b-tommy"
        items.append(
            f'<div class="qa-card">'
            f'  <div class="qa-q"><span class="spk-badge {bcls}" style="margin-right:2mm;">{item["who"]}</span>{html.escape(item["q"])}</div>'
            f'  <div class="qa-a">{html.escape(item["a"])}</div>'
            f'</div>'
        )
    return "\n".join(items)


def build_html(w_jordan: int, w_tommy: int) -> str:
    w_total = w_jordan + w_tommy
    wpm = round(w_total / 14.75)
    blocks_html = render_script_blocks()
    qa_html = render_qa_html()

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Guion de Exposición Oral — TP2 BCC406 (Jordan Correa &amp; Tommy Rodriguez)</title>
<style>
@page {{
  size: A4 portrait;
  margin: 12.5mm 13.5mm 14mm 13.5mm;
  @top-left {{ content: none; }}
  @top-center {{ content: none; }}
  @top-right {{ content: none; }}
  @bottom-left {{
    content: "Guion de Exposición Oral · BCC406 TP2 (UFOP) — Jordan Correa & Tommy Rodriguez";
    font-family: "Noto Sans", "Liberation Sans", sans-serif;
    font-size: 7.4pt;
    color: #64748B;
  }}
  @bottom-right {{
    content: "Página " counter(page) " de " counter(pages);
    font-family: "Noto Sans", "Liberation Sans", sans-serif;
    font-size: 7.4pt;
    font-weight: 700;
    color: #14213D;
  }}
}}
:root {{
  --navy: #121E36;
  --navy-mid: #1E3A5F;
  --ink: #14213D;
  --muted: #4D5B72;
  --hero: #C44D34;
  --hero-soft: #FBF1EE;
  --navy-soft: #EFF4F9;
  --border: #DDD6CC;
  --bg-soft: #FAF8F5;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: "Noto Sans", "Liberation Sans", sans-serif;
  color: var(--ink);
  font-size: 8.50pt;
  line-height: 1.36;
  background: #FFFFFF;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}

/* Top editorial banner */
.doc-banner {{
  background: var(--navy);
  color: #FAF8F5;
  border-left: 4mm solid var(--hero);
  border-radius: 2mm;
  padding: 6.5mm 7.5mm;
  margin-bottom: 5.5mm;
}}
.doc-kicker {{
  font-size: 7.8pt;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: #E3A795;
  margin-bottom: 1.8mm;
}}
.doc-title {{
  font-size: 17.5pt;
  font-weight: 800;
  line-height: 1.18;
  margin-bottom: 2.2mm;
}}
.doc-meta {{
  font-size: 8.8pt;
  color: #CBD5E1;
}}

/* Split Summary Strip */
.split-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 3.5mm;
  margin-bottom: 5.5mm;
}}
.split-box {{
  background: var(--bg-soft);
  border: 0.3mm solid var(--border);
  border-top: 1mm solid var(--navy-mid);
  border-radius: 1.5mm;
  padding: 3.2mm 4mm;
}}
.split-box.t-box {{ border-top-color: var(--hero); }}
.split-box.sum-box {{ border-top-color: #2A7B76; }}
.split-lbl {{
  font-size: 7.5pt;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.8mm;
}}
.split-val {{
  font-size: 12.2pt;
  font-weight: 800;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}}
.split-sub {{
  font-size: 8.0pt;
  color: var(--muted);
  margin-top: 0.6mm;
}}

h2.sec-h {{
  font-size: 12pt;
  font-weight: 800;
  color: var(--ink);
  border-bottom: 0.5mm solid var(--navy-mid);
  padding-bottom: 1.4mm;
  margin: 4mm 0 3.5mm 0;
  page-break-after: avoid;
}}

/* Schedule table */
table.sched {{
  width: 100%;
  border-collapse: collapse;
  font-size: 8.4pt;
  margin-bottom: 5mm;
  font-variant-numeric: tabular-nums;
}}
.sched th {{
  background: var(--navy);
  color: #FAF8F5;
  text-align: left;
  padding: 2.2mm 2.6mm;
  font-weight: 700;
}}
.sched td {{
  padding: 2.1mm 2.6mm;
  border-bottom: 0.25mm solid var(--border);
  vertical-align: middle;
}}
.sched tbody tr:nth-child(even) {{ background: var(--bg-soft); }}

/* Speaker Badges */
.spk-badge {{
  display: inline-block;
  font-size: 7.3pt;
  font-weight: 800;
  letter-spacing: 0.07em;
  padding: 0.7mm 2.2mm;
  border-radius: 1mm;
  color: #FFFFFF;
  white-space: nowrap;
}}
.b-jordan {{ background: var(--navy-mid); }}
.b-tommy {{ background: var(--hero); }}
.b-both {{ background: #2A7B76; }}

.tips-box {{
  background: #F4F7FA;
  border: 0.3mm solid #CFDCE8;
  border-left: 1.2mm solid var(--navy-mid);
  border-radius: 1.4mm;
  padding: 3.2mm 4.2mm;
  font-size: 8.6pt;
  line-height: 1.45;
  color: #334155;
  margin-bottom: 4mm;
}}
.tips-box ul {{
  margin-left: 4.5mm;
  margin-top: 1.2mm;
}}
.tips-box li {{ margin-bottom: 0.8mm; }}

/* Slide Script Cards */
.page-break {{ page-break-before: always; break-before: page; }}
.slide-block {{
  border: 0.35mm solid var(--border);
  border-left: 1.6mm solid var(--navy-mid);
  border-radius: 1.6mm;
  padding: 2.7mm 3.9mm;
  margin-bottom: 3.0mm;
  background: #FFFFFF;
  page-break-inside: avoid;
  break-inside: avoid;
}}
.slide-block.spk-tommy {{ border-left-color: var(--hero); }}
.slide-block.split-block {{ border-left-color: #2A7B76; }}
.sb-header {{
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 3mm;
  padding-bottom: 1.6mm;
  margin-bottom: 1.8mm;
  border-bottom: 0.3mm solid #EAE4DB;
}}
.sb-left {{
  display: flex;
  flex-direction: column;
  gap: 0.4mm;
}}
.slide-num {{
  font-size: 7.2pt;
  font-weight: 800;
  letter-spacing: 0.1em;
  color: var(--hero);
}}
.sb-title {{
  font-size: 9.7pt;
  font-weight: 800;
  color: var(--ink);
  line-height: 1.22;
}}
.sb-right {{
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.8mm;
  flex-shrink: 0;
}}
.time-tag {{
  font-family: "JetBrainsMono NF", "Liberation Mono", monospace;
  font-size: 7.4pt;
  font-weight: 700;
  color: var(--muted);
  white-space: nowrap;
}}
.cue-line {{
  background: var(--bg-soft);
  border: 0.25mm solid #E5DED4;
  border-radius: 1mm;
  padding: 1.3mm 2.4mm;
  font-size: 7.9pt;
  color: #475569;
  margin-bottom: 2.0mm;
}}
.speech p {{
  margin-bottom: 1.5mm;
  text-align: left;
  color: #1E293B;
}}
.speech p:last-child {{ margin-bottom: 0; }}
.handoff {{
  margin-top: 2.0mm;
  padding: 1.4mm 2.4mm;
  background: #F4F8F7;
  border-left: 0.9mm solid #2A7B76;
  border-radius: 0.8mm;
  font-size: 8.3pt;
  color: #1E3A3A;
}}
.sub-part {{
  border-left: 1.1mm solid var(--navy-mid);
  padding: 1.8mm 0 1.8mm 3.2mm;
  margin-top: 2.0mm;
}}
.sub-part.spk-tommy {{ border-left-color: var(--hero); }}
.sub-head {{
  display: flex;
  align-items: center;
  gap: 2.5mm;
  margin-bottom: 1.5mm;
}}

/* QA Bank */
.qa-card {{
  border: 0.3mm solid var(--border);
  border-radius: 1.4mm;
  padding: 2.3mm 3.4mm;
  margin-bottom: 2.3mm;
  background: #FFFFFF;
  page-break-inside: avoid;
}}
.qa-q {{
  font-size: 8.7pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 0.9mm;
}}
.qa-a {{
  font-size: 8.3pt;
  line-height: 1.38;
  color: #334155;
}}
.pt-cheat {{
  background: var(--bg-soft);
  border: 0.3mm solid var(--border);
  border-left: 1.2mm solid var(--hero);
  border-radius: 1.4mm;
  padding: 2.6mm 3.8mm;
  margin-top: 2.6mm;
  font-size: 8.1pt;
  line-height: 1.40;
  page-break-inside: avoid;
}}
.pt-cheat h3 {{
  font-size: 8.9pt;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 1.2mm;
}}
</style>
</head>
<body>

<div class="doc-banner">
  <div class="doc-kicker">BCC406 · DECOM / UFOP · Trabajo Prático II (Trilha A + Bônus de Localização)</div>
  <div class="doc-title">Guion de Exposición Oral — Reparto Exacto para 2 Estudiantes (15 min)</div>
  <div class="doc-meta">Jordan Correa &amp; Tommy Rodriguez · Docente: Prof. Eduardo Luz · Diapositivas: 7 páginas (en portugués) · Benchmark VisA</div>
</div>

<div class="split-grid">
  <div class="split-box">
    <div class="split-lbl">Expositor 1 · Jordan Correa</div>
    <div class="split-val">7 min 15 s <span style="font-size:8.5pt;color:#52607A;font-weight:600;">({w_jordan} palabras)</span></div>
    <div class="split-sub">Slides 1, 3, 5 y Parte 1 del Slide 7 (Arquitectura, Ablaciones, Costo)</div>
  </div>
  <div class="split-box t-box">
    <div class="split-lbl">Expositor 2 · Tommy Rodriguez</div>
    <div class="split-val">7 min 30 s <span style="font-size:8.5pt;color:#52607A;font-weight:600;">({w_tommy} palabras)</span></div>
    <div class="split-sub">Slides 2, 4, 6 y Cierre del Slide 7 (Protocolo, SOTA, Mapas, Veredicto)</div>
  </div>
  <div class="split-box sum-box">
    <div class="split-lbl">Tiempo Total &amp; Ritmo</div>
    <div class="split-val">14 min 45 s <span style="font-size:8.5pt;color:#52607A;font-weight:600;">(~{wpm} pal/min)</span></div>
    <div class="split-sub">15 s de colchón bajo el límite de 15 min para duplas (TP2.pdf)</div>
  </div>
</div>

<h2 class="sec-h">1. Cronograma Maestro y Reparto por Diapositiva</h2>
<table class="sched">
  <thead>
    <tr>
      <th style="width:9%;">Slide</th>
      <th style="width:36%;">Contenido Principal</th>
      <th style="width:16%;">Expositor</th>
      <th style="width:15%;">Franja</th>
      <th style="width:10%;">Duración</th>
      <th style="width:14%;">Foco Visual</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>01</strong></td>
      <td>Carátula, equipo y hoja de ruta</td>
      <td><span class="spk-badge b-jordan">JORDAN</span></td>
      <td>0:00 – 0:45</td>
      <td>0:45</td>
      <td>Título + autores</td>
    </tr>
    <tr>
      <td><strong>02</strong></td>
      <td>Protocolo VisA (R1–R4) y Baselines 2025</td>
      <td><span class="spk-badge b-tommy">TOMMY</span></td>
      <td>0:45 – 2:45</td>
      <td>2:00</td>
      <td>KPIs + commits</td>
    </tr>
    <tr>
      <td><strong>03</strong></td>
      <td>Arquitectura DINO-MSD-Hybrid (O1, O2, R3)</td>
      <td><span class="spk-badge b-jordan">JORDAN</span></td>
      <td>2:45 – 5:30</td>
      <td>2:45</td>
      <td>Diagrama SVG</td>
    </tr>
    <tr>
      <td><strong>04</strong></td>
      <td>Resultados SOTA en las 12 categorías VisA</td>
      <td><span class="spk-badge b-tommy">TOMMY</span></td>
      <td>5:30 – 8:15</td>
      <td>2:45</td>
      <td>Gráfico 12 cat.</td>
    </tr>
    <tr>
      <td><strong>05</strong></td>
      <td>Estudio de Ablación y Convergencia val_cos</td>
      <td><span class="spk-badge b-jordan">JORDAN</span></td>
      <td>8:15 – 10:30</td>
      <td>2:15</td>
      <td>Paneles A y B</td>
    </tr>
    <tr>
      <td><strong>06</strong></td>
      <td>Mapas de calor (Bono) y Errores Honestos</td>
      <td><span class="spk-badge b-tommy">TOMMY</span></td>
      <td>10:30 – 12:45</td>
      <td>2:15</td>
      <td>Grilla 3×5</td>
    </tr>
    <tr>
      <td><strong>07</strong></td>
      <td>Costo en GPU L4 + Veredicto para InspecIA</td>
      <td><span class="spk-badge b-both">JORDAN → TOMMY</span></td>
      <td>12:45 – 14:45</td>
      <td>2:00</td>
      <td>Tabla + 3 cards</td>
    </tr>
  </tbody>
</table>

<div class="tips-box">
  <strong>Consejos rápidos antes de exponer (ensayo en dupla):</strong>
  <ul>
    <li><strong>Alternancia natural:</strong> nunca habla la misma persona dos diapositivas seguidas (Jordan → Tommy → Jordan → Tommy → Jordan → Tommy → cierre conjunto), manteniendo la atención alta y demostrando dominio parejo para la evaluación individual.</li>
    <li><strong>No leer los números de la pantalla en automático:</strong> usen el cursor para señalar el dato clave justo cuando lo mencionan (por ejemplo, el marco cuadrado de Dinomaly en <em>capsules</em> o el salto de +29,2 pp en <em>macaroni2</em>).</li>
    <li><strong>Control de tiempo:</strong> si al entrar a la Diapositiva 5 llevan más de 9 minutos, acorten la lectura de la fila 3 de ablaciones para llegar con holgura al cierre en la Diapositiva 7.</li>
  </ul>
</div>

<h2 class="sec-h page-break">2. Guion Exacto Palabra por Palabra (Diapositivas 1 a 7)</h2>
{blocks_html}

<div class="tips-box" style="margin-top:3.5mm; page-break-inside:avoid;">
  <strong>Tarjeta Rápida de Cifras Exactas (para responder sin mirar el notebook):</strong>
  <ul>
    <li><strong>Medias VisA (12 cat.):</strong> Kit ResNet-18 <strong>77,30%</strong> · TP1 CNN <strong>85,92%</strong> / AU-PRO <strong>80,41%</strong> · AnomalyDINO <strong>97,12%</strong> / Px 98,94% / PRO 95,82% · Dinomaly <strong>98,42%</strong> / Px 98,84% / PRO 96,20% · <strong>DINO-MSD-Hybrid 97,52% / Px 99,02% (#1) / PRO 96,42% (#1)</strong>.</li>
    <li><strong>Ablaciones causales:</strong> Sin ViT (ResNet-34) = <strong>83,68%</strong> (−13,84 pp Img / −27,32 pp PRO) · DINOv2 congelado k-NN = <strong>94,99%</strong> (−2,53 pp / −3,77 pp) · Sin Jitter/Masking = <strong>96,31%</strong> · Atenção Linear = <strong>96,51%</strong> (val_cos 0,0551) · Híbrido = <strong>97,52%</strong> (val_cos <strong>0,0481</strong>, mejor 12/12 en val).</li>
    <li><strong>Cómputo (NVIDIA L4) y Reproducibilidad:</strong> Splits 7.795 train / 864 val / 2.162 test · AnomalyDINO commit <strong>dd35b0f</strong> (10,3 min banco, 105,8 ms/img) · Dinomaly commit <strong>1f252be</strong> (38,5 min, 35,6 ms/img, ~58,4M) · DINO-MSD-Hybrid (21,30M/cat, 14,8 min = ~1,2 min/cat, ~16,5 ms/img).</li>
  </ul>
</div>

<h2 class="sec-h page-break">3. Preguntas Probables del Prof. Eduardo Luz (Defensa Oral Individual)</h2>
{qa_html}

<div class="pt-cheat">
  <h3>Chuleta rápida en Portugués (si exponen en portugués en sala)</h3>
  <p><strong>Apertura (Jordan):</strong> “Boa tarde, professor Eduardo e colegas. Somos Jordan Correa e Tommy Rodriguez e apresentamos o TP2 da Trilha A com bônus de localização no VisA.”</p>
  <p><strong>Pase de palabra:</strong> “Agora passo a palavra para o Tommy apresentar o protocolo e os baselines.” / “Agora o Jordan explica a arquitetura e as ablações.”</p>
  <p><strong>Frases técnicas clave:</strong> <em>quadro completo sem recorte</em> (448×448) · <em>atalho de identidade</em> (identity shortcut) · <em>seleção exclusivamente em validação normal (val_cos)</em> · <em>zero vazamento do conjunto de teste</em> · <em>cadastro de novo produto (SKU) em ~1,2 minuto na GPU</em>.</p>
  <p><strong>Cierre (Tommy):</strong> “Com isso concluímos nossa apresentação. Muito obrigado, professor e colegas; ficamos à disposição para perguntas.”</p>
</div>

</body>
</html>
"""


def main() -> None:
    plain_text, w_jordan, w_tommy = collect_plain_text()
    OUT_TXT.write_text(plain_text, encoding="utf-8")
    OUT_HTML.write_text(build_html(w_jordan, w_tommy), encoding="utf-8")

    cmd = [
        "brave",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={OUT_PDF}",
        "--no-pdf-header-footer",
        str(OUT_HTML),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Brave PDF export failed ({res.returncode}): {res.stderr}")

    info = subprocess.run(["pdfinfo", str(OUT_PDF)], capture_output=True, text=True, check=True).stdout
    print(f"Built Script PDF: {OUT_PDF}")
    print(f"Word split -> Jordan: {w_jordan} | Tommy: {w_tommy} | Total: {w_jordan + w_tommy} (~{round((w_jordan + w_tommy)/14.75)} wpm)")
    for line in info.splitlines():
        if any(line.startswith(k) for k in ("Pages:", "Page size:", "File size:")):
            print(" ", line)


if __name__ == "__main__":
    main()
