# Análisis Detallado e Interpretación de Resultados: Anti-Aliased MaxBlurPool (`blur_size = 2, 3, 5`) vs. Adaptive MorphPooling2d

**Carpeta analizada:** [experimentos_SOTA/reportes agregado/maxblur](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur)  
**Código de implementación evaluado:** [morph_pool_layer.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/morph_pool_layer.py), [models.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/models.py), [train_eval.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/train_eval.py)

---

## 1. Resumen Ejecutivo

Se evaluó de forma pareada el operador SOTA anti-aliased **MaxBlurPool** (*Making Convolutional Networks Shift-Invariant Again*, Zhang ICML 2019 — compuesto por `MaxPool(stride=1)` seguido de un kernel fijo binomial `blur_size ∈ {2, 3, 5}` con `stride=2`) frente a **AdaptiveMorphPooling2d (`MorphPool`)** sobre `50` épocas en GPU NVIDIA Tesla T4 (`umbral = 0.5`).

El repositorio analizado contiene **21 carpetas reales de `MaxBlurPool` (`210` semillas pareadas en total)**: `20` carpetas sobre **ISIC (`archive2`)** (`200` semillas = `130` en `CNN Simple` y `70` en `ResNet-18`, con `1,000` imágenes de test/semilla = `500` melanomas + `500` benignos) y `1` carpeta sobre **ISIC (`archive`)** (`10` semillas, `660` imágenes de test/semilla = `300` melanomas + `360` benignos). Adicionalmente, tras la última reorganización, [maxblur/resnet](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet) aloja físicamente **6 carpetas activas (y 1 vacía) de otros baselines SOTA** (`3` de **`GatedPool2d`** con `30` semillas disjuntas y `3` de **`MixedPool2d`** reubicadas desde `dpp/resnet/` con `26` semillas disjuntas + `1` carpeta vacía, totalizando `126` semillas activas físicas dentro de `maxblur/resnet/`), las cuales se detallan en las **Secciones 4.3 y 4.4** para trazabilidad del directorio, se excluyen de los agregados de `MaxBlurPool` y se consolidan por operador en [analisis_resultados_mixed_gated_tree_vs_morphpool.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/presentaciones/analisis_resultados_mixed_gated_tree_vs_morphpool.md).

### Hallazgos clave
1. **Balance global favorable a `MorphPool` en TODAS las métricas (`ISIC archive2`, `N=200`):**  
   Al consolidar las `200` corridas reales de `MaxBlurPool` en `archive2`, `MorphPool` supera a `MaxBlurPool` simultáneamente en **Sensibilidad (`87.88% -> 88.21%`, `+328 TP / -328 FN`)**, **Especificidad (`92.42% -> 92.64%`, `-210 FP`)**, **Accuracy (`90.15% -> 90.42%`, `+0.27%`)**, **F1-Score (`90.00% -> 90.28%`)**, **AUC-ROC (`0.9669 -> 0.9679`, `104-0-96`)** y **BCE Loss (`0.1283 -> 0.1267`)**, reduciendo además los colapsos de umbral de `11` (`MaxBlur`) a `7` (`MorphPool`).
2. **Hallazgo clínico clave en `ResNet-18`: el descriptor `ENT` revierte la pérdida de melanomas (`+65 TP / -65 FN`, `N=30`):**  
   Mientras que en `ResNet-18 SMO` (`N=20`) y `VAR` (`N=20`, con ventana fija `B7W0`) `MaxBlur` retiene mayor Sensibilidad (`-73 TP` y `-67 TP`), las **3 nuevas baterías `maxblur3 vs ENT` (`B2W9`, `B2W49` y `B7W0`, `N=30`)** logran el efecto exactamente opuesto y clínicamente prioritario: **`MorphPool ENT` detecta `+65` melanomas adicionales (`17` victorias - `2` empates - `11` derrotas, Sensibilidad `89.20% -> 89.63%`, mediana `89.70%`)**, eleva el **Accuracy (`92.43% -> 92.58%`, `92.63%` en `ENT B2W49` con `+33 TP`, y `92.59%` con mediana `92.75%` en `ENT B2W9`)**, mejora el **AUC (`0.9747 -> 0.9753`)** y reduce el **BCE Loss (`0.0033 -> 0.0022`)** con `0` colapsos (`0/30`).
3. **Victoria estadísticamente significativa en `CNN Simple` + `SMO` (`N=70`, `archive2`):**  
   Al usar el descriptor de homogeneidad **`SMO`** en `CNN Simple` (`112×112`), `MorphPool` logra diferencias **estadísticamente significativas ($p < 0.05$)** en las tres métricas globales principales:
   - **Accuracy:** `88.16% -> 89.67%` (**`+1.51%`**, **`p = 0.0137*`**, `39` victorias - `1` empate - `30` derrotas)
   - **F1-Score:** `88.18% -> 89.50%` (**`+1.32%`**, **`p = 0.0100*`**)
   - **AUC-ROC:** `0.9616 -> 0.9653` (**`+0.0037`**, **`p = 0.0116*`**)
   - Recorta **`854` falsos positivos** (`3,706 -> 2,852`, **`-23.0%` FP**, `Spec +2.44%`), suma **`+206 TP`** y reduce los colapsos a un tercio (`9` en MaxBlur $\rightarrow$ **`3`** en MorphPool).
4. **El filtro estándar `maxblur3` (`blur_size=3`, `N=80` en `CNN Simple`) también cae significativamente ante `MorphPool`:**  
   `MorphPool` gana en **Accuracy (`88.31% -> 89.42%`, `+1.12%`, `p = 0.0427*`)** y **F1 (`88.27% -> 89.33%`, `+1.06%`, `p = 0.0202*`)**, con tendencia positiva en **AUC (`+0.0024`, `p = 0.0547`)**, `+429 TP`, `-465 FP`, y colapsos reducidos de `11` a `4`.
5. **En `ResNet-18` agregado (`N=70`, `0` colapsos), empate en Accuracy (`92.45% -> 92.47%`) con paridad de velocidad (`1.00×`) y menor BCE Loss (`0.0039 -> 0.0032`):**  
   En el conjunto global de `ResNet-18` (`SMO + ENT + VAR`), `MorphPool` alcanza mayor **Accuracy (`92.47%`)**, **Especificidad (`95.47%`, `-93 FP`)**, **AUC (`0.9753`, `38-0-32`)** y menor pérdida (`0.0032`), entrenando en exactamente el mismo tiempo que `MaxBlurPool` (`~96.0 s` por corrida, `1.00×`), y dejando claro que la elección de descriptor (`ENT B2W49/B2W9` para maximizar `TP` y `Accuracy`, vs. `SMO B2W9` para `95.94%` Spec y `92.68%` Acc) define la ventaja clínica.

---

## 2. Auditoría de Integridad y Cobertura Experimental

| Aspecto Auditado | Detalle Observado | Impacto / Tratamiento |
| :--- | :--- | :--- |
| **Integridad JSON vs. HTML** | Las `21` carpetas de `MaxBlurPool` contienen `1` JSON, `1` HTML agregado y `10` HTML individuales con coincidencia exacta de las `10` semillas (`0` archivos huérfanos). | `100%` de consistencia formal. |
| **Carpetas de `GatedPool2d` y `MixedPool2d` alojadas en `maxblur/resnet/` (`N=56`)** | `3` carpetas `resnet18_gated_*` ([ENT B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_gated_vs_ENT_B2W49_archive2), [ENT B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_gated_vs_ENT_B7W0_archive2), [SMO B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/SMO/resnet18_gated_vs_SMO_B2W1_archive2), `N=30`) y `3` activas + `1` vacía de `resnet18_mixed_*` reubicadas desde `dpp/resnet/` ([ENT B2W9 `HTML_ONLY n=6`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_mixed_vs_ENT_B2W9_archive2), [VAR B2W9 `n=10`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W9_archive2), [VAR B2W49 `n=10`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W49_archive2) y [VAR B2W49 `archive` vacía](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W49_archive)). | Semillas **100% disjuntas** respecto a `mixed_gated_tree/`. Documentadas en **Secciones 4.3–4.4**, **excluidas** de `MaxBlurPool` y consolidadas en [analisis_resultados_mixed_gated_tree_vs_morphpool.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/presentaciones/analisis_resultados_mixed_gated_tree_vs_morphpool.md). |
| **Separación de datasets (`archive` vs. `archive2`)** | `20` carpetas usan **`ISIC (archive2)`** (`1,000` imgs test/semilla); `1` carpeta ([simple_maxblur3_vs_SMO_B2W1_archive](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W1_archive)) usa **`ISIC (archive)`** (`660` imgs test/semilla: `300` Pos + `360` Neg). | **Se separan estrictamente** para no distorsionar los agregados homogéneos de `archive2` (mostrando también el agregado total `N=210` solo como referencia). |
| **Cobertura en `ResNet-18` y brechas restantes** | Con las `5` carpetas nuevas (`ENT B2W9/B2W49/B7W0` con `maxblur3`, y `VAR B7W0` con `maxblur2` y `maxblur3`), `ResNet-18` suma `7` carpetas (`N=70`). Siguen faltando **`VAR B2W9`/`B2W49`** en `maxblur3` (en ambos backbones), `maxblur5 SMO B2W9`, y todo **`VGG-16`**. | Brechas prioritarias para cerrar comparaciones simétricas. |

---

## 3. Tablas Agregadas Globales y por Subgrupo

> **Convención:** `Baseline -> Propuesto` indica `MaxBlurPool -> AdaptiveMorphPooling2d`. `G-E-P` indica **Gana - Empata - Pierde** para MorphPool.

| Subgrupo | $N$ | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` (`G-E-P`) | F1-Score (%) | AUC-ROC `[Med]` (`G-E-P`) | Loss (`B -> M`) | Colapsos (`B/M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL `ISIC archive2`** | `200` | **`+328` (`-328`)** | **`-210`** | **`87.88 -> 88.21`** (`p=0.3262`) | **`92.42 -> 92.64`** (`p=0.7351`) | **`90.15 -> 90.42`** `[91.2->91.2]` (`92-10-98`) | **`90.00 -> 90.28`** (`p=0.2263`) | **`0.9669 -> 0.9679`** `[0.9693->0.9695]` (`104-0-96`) | **`0.1283 -> 0.1267`** | **`11 / 7`** |
| **ALL incl. `archive`** | `210` | **`+281` (`-281`)** | **`-324`** | **`87.89 -> 88.13`** (`p=0.4654`) | **`91.53 -> 91.88`** (`p=0.5568`) | **`89.68 -> 89.98`** `[91.1->91.2]` (`98-10-102`) | **`89.53 -> 89.83`** (`p=0.1860`) | **`0.9650 -> 0.9660`** `[0.9686->0.9694]` (`112-0-98`) | **`0.1363 -> 0.1349`** | **`16 / 11`** |
| **`ResNet-18` ALL (`archive2`)** | `70` | `-75` (`+75`) | **`-93`** | `89.69 -> 89.48` (`p=0.2609`) | **`95.20 -> 95.47`** (`p=0.1484`, `36-4-30`) | **`92.45 -> 92.47`** `[92.50->92.50]` (`32-6-32`) | **`92.23 -> 92.24`** (`p=0.9219`) | **`0.9749 -> 0.9753`** `[0.9753->0.9753]` (`38-0-32`) | **`0.0039 -> 0.0032`** | `0 / 0` |
| **`ResNet-18` — `SMO`** | `20` | `-73` (`+73`) | **`-77`** | `90.15 -> 89.42` (**`p=0.0088*`**) | **`94.84 -> 95.61`** (**`p=0.0242*`**, `13-0-7`) | **`92.50 -> 92.52`** `[92.40->92.45]` (`11-2-7`) | `92.31 -> 92.28` (`p=0.7160`) | `0.9759 -> 0.9753` `[0.9764->0.9753]` (`8-0-12`) | **`0.0055 -> 0.0037`** | `0 / 0` |
| **`ResNet-18` — `ENT` (Nuevo)** | **`30`** | **`+65` (`-65`)** | `+20` | **`89.20 -> 89.63`** (`p=0.2071`, `17-2-11`) | `95.65 -> 95.52` (`p=0.6300`) | **`92.43 -> 92.58`** `[92.40->92.60]` (`16-2-12`) | **`92.17 -> 92.35`** (`p=0.2298`) | **`0.9747 -> 0.9753`** `[0.9751->0.9754]` (`16-0-14`) | **`0.0033 -> 0.0022`** | `0 / 0` |
| **`ResNet-18` — `VAR` (Nuevo)** | **`20`** | `-67` (`+67`) | **`-36`** | `89.98 -> 89.31` (**`p=0.0247*`**) | **`94.88 -> 95.24`** (`p=0.3181`) | `92.43 -> 92.28` `[92.50->92.35]` (`5-2-13`) | `92.24 -> 92.04` (`p=0.1127`) | **`0.9744 -> 0.9751`** `[0.9744->0.9751]` (`14-0-6`) | `0.0032 -> 0.0042` | `0 / 0` |
| **`CNN Simple` (`archive2`)** | `130` | **`+403` (`-403`)** | **`-117`** | **`86.90 -> 87.52`** (`p=0.2185`) | **`90.93 -> 91.11`** (`p=0.8500`) | **`88.92 -> 89.32`** `[90.7->90.6]` (`60-4-66`) | **`88.80 -> 89.22`** (`p=0.2280`) | **`0.9626 -> 0.9639`** `[0.9663->0.9666]` (`66-0-64`) | **`0.1953 -> 0.1932`** | **`11 / 7`** |
| **Simple — Descriptor `SMO`** | `70` | **`+206` (`-206`)** | **`-854`** | **`86.91 -> 87.49`** (`p=0.4408`) | **`89.41 -> 91.85`** (`p=0.0704`, `38-2-30`) | **`88.16 -> 89.67`** (`+1.51%`, **`p=0.0137*`**, `39-1-30`) | **`88.18 -> 89.50`** (`+1.32%`, **`p=0.0100*`**) | **`0.9616 -> 0.9653`** (`+0.0037`, **`p=0.0116*`**, `38-0-32`) | **`0.1953 -> 0.1930`** | **`9 / 3`** |
| **Simple — Descriptor `ENT`** | `60` | **`+197` (`-197`)** | `+737` | **`86.90 -> 87.56`** (`p=0.3061`) | `92.70 -> 90.25` (`p=0.0607`, `28-0-32`) | `89.80 -> 88.90` (`-0.90%`, `p=0.1152`, `21-3-36`) | `89.51 -> 88.90` (`p=0.1881`) | `0.9639 -> 0.9623` (`-0.0016`, `p=0.1144`, `28-0-32`) | **`0.1952 -> 0.1934`** | `2 / 4` |
| **Simple — `maxblur2` (`b=2`)** | `30` | `-9` (`+9`) | **`-21`** | `86.99 -> 86.93` (`p=0.9338`) | **`92.15 -> 92.29`** (`20-0-10`) | **`89.57 -> 89.61`** `[90.80->90.45]` (`14-1-15`) | **`89.33 -> 89.43`** (`p=0.8721`) | **`0.9620 -> 0.9628`** `[0.9646->0.9662]` (`18-0-12`) | `0.1940 -> 0.1942` | `0 / 1` |
| **Simple — `maxblur3` (`b=3`)** | `80` | **`+429` (`-429`)** | **`-465`** | **`86.69 -> 87.77`** (`p=0.1184`) | **`89.92 -> 91.08`** (`p=0.3469`) | **`88.31 -> 89.42`** (`+1.12%`, **`p=0.0427*`**, `43-2-35`) | **`88.27 -> 89.33`** (`+1.06%`, **`p=0.0202*`**) | **`0.9623 -> 0.9647`** (`+0.0024`, `p=0.0547`, `40-0-40`) | **`0.1955 -> 0.1928`** | **`11 / 4`** |
| **Simple — `maxblur5` (`b=5`, `ENT`)** | `20` | `-17` (`+17`) | `+369` | `87.63 -> 87.46` (`p=0.9085`) | `93.14 -> 89.45` (`p=0.1765`) | `90.39 -> 88.45` (`-1.93%`, `p=0.1105`, `3-1-16`) | `90.11 -> 88.49` (`p=0.1076`) | `0.9649 -> 0.9623` (`p=0.1115`, `8-0-12`) | **`0.1966 -> 0.1934`** | `0 / 2` |

---

## 4. Backbone Profundo: `ResNet-18` (`SMO`, `ENT` y `VAR` — `N = 70` semillas, `0` colapsos)

### 4.1. Comparación consolidada por configuración (`archive2`, `n = 10` por carpeta)

| Carpeta (`maxblur/resnet/`) | $\Delta$ TP (`G-E-P`) | $\Delta$ FP | Sensibilidad (`p`) | Especificidad (`p`, `G-E-P`) | Accuracy `[Med]` (`p`, `G-E-P`) | F1 | AUC `[Med]` (`p`, `G-E-P`) | Loss (`B -> M`) | Tiempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [maxblur3 vs `SMO B2W1`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/SMO/resnet18_maxblur3_vs_SMO_B2W1_archive2) | `-50` (`3-0-7`) | **`-48`** | `90.42 -> 89.42%` (`p=0.0488*`) | **`94.32 -> 95.28%`** (`p=0.1179`, `6-0-4`) | `92.37 -> 92.35%` `[92.30->92.30]` (`6-1-3`) | `92.22 -> 92.12%` | **`0.9753 -> 0.9755`** `[0.9761->0.9747]` (`6-0-4`) | **`0.0063 -> 0.0032`** | `94.4 -> 94.9s` |
| [maxblur3 vs `SMO B2W9`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/SMO/resnet18_maxblur3_vs_SMO_B2W9_archive2) | `-23` (`2-1-7`) | **`-29`** | `89.88 -> 89.42%` (`p=0.0818`) | **`95.36 -> 95.94%`** (`p=0.1011`, `7-0-3`) | **`92.62 -> 92.68%`** `[92.65->92.75]` (`5-1-4`) | **`92.41 -> 92.43%`** | `0.9764 -> 0.9751` `[0.9766->0.9753]` (`2-0-8`) | **`0.0047 -> 0.0042`** | `95.0 -> 95.1s` |
| [maxblur3 vs `ENT B2W49`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B2W49_archive2) *(Nuevo)* | **`+33` (`6-2-2`)** | `+7` | **`89.24 -> 89.90%`** (`p=0.2902`) | `95.50 -> 95.36%` (`p=0.7944`) | **`92.37 -> 92.63%`** `[92.35->92.60]` (`6-0-4`) | **`92.12 -> 92.43%`** | **`0.9748 -> 0.9750`** `[0.9754->0.9758]` (`5-0-5`) | `0.0021 -> 0.0030` | `96.1 -> 96.5s` |
| [maxblur3 vs `ENT B2W9`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B2W9_archive2) *(Nuevo)* | **`+16` (`5-0-5`)** | **`-7`** | **`89.10 -> 89.42%`** (`p=0.6289`) | **`95.62 -> 95.76%`** (`p=0.7599`) | **`92.36 -> 92.59%`** `[92.30->92.75]` (`6-0-4`) | **`92.10 -> 92.34%`** | **`0.9737 -> 0.9753`** `[0.9741->0.9756]` (`7-0-3`) | **`0.0031 -> 0.0011`** | `96.0 -> 96.6s` |
| [maxblur3 vs `ENT B7W0`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B7W0_archive2) *(Nuevo)* | **`+16` (`6-0-4`)** | `+20` | **`89.26 -> 89.58%`** (`p=0.5896`) | `95.84 -> 95.44%` (`p=0.4345`) | `92.55 -> 92.51%` `[92.60->92.50]` (`4-2-4`) | `92.30 -> 92.28%` | **`0.9755 -> 0.9756`** (`4-0-6`) | **`0.0046 -> 0.0026`** | `96.1 -> 96.0s` |
| [maxblur2 vs `VAR B7W0`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_maxblur2_vs_VAR_B7W0_archive2) *(Nuevo)* | `-46` (`3-0-7`) | **`-42`** | `89.86 -> 88.94%` (`p=0.0486*`) | **`94.58 -> 95.42%`** (`p=0.2120`) | `92.22 -> 92.18%` `[92.20->92.10]` (`3-1-6`) | `92.03 -> 91.92%` | `0.9747 = 0.9747` `[0.9747->0.9750]` (`6-0-4`) | `0.0009 -> 0.0052` | `96.5 -> 96.4s` |
| [maxblur3 vs `VAR B7W0`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_maxblur3_vs_VAR_B7W0_archive2) *(Nuevo)* | `-21` (`3-1-6`) | `+6` | `90.10 -> 89.68%` (`p=0.2935`) | `95.18 -> 95.06%` (`p=0.6783`) | `92.64 -> 92.37%` `[92.65->92.50]` (`2-1-7`) | `92.45 -> 92.16%` | **`0.9740 -> 0.9755`** `[0.9742->0.9756]` (`8-0-2`, `p=0.0973`) | **`0.0055 -> 0.0032`** | `95.9 -> 96.5s` |

### 4.2. Análisis detallado y semilla por semilla de las corridas `MaxBlur` en `ResNet-18`

* **Desbloqueo clínico de la detección de melanomas con `ENT` (`+65 TP / -65 FN`, `N=30`, `17G-2E-11P`):**  
  Mientras en `SMO` (`-73 TP`, `p=0.0088*`) y `VAR B7W0` (`-67 TP`, `p=0.0247*`) `MaxBlur` conserva mayor Sensibilidad a cambio de más falsos positivos en benignos (`SMO -77 FP`, `p=0.0242*`), cambiar al descriptor de entropía **`ENT`** invierte el comportamiento y **detecta `+65` melanomas adicionales** sin ningún colapso (`0/30`):
  * **[maxblur3 vs `ENT B2W49`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B2W49_archive2) (`n=10`):** mayor ganancia de melanomas (`+33 TP`, `6G-2E-2P`), llevando la Sensibilidad a **`89.90 ± 1.07%`** y el Accuracy a **`92.63 ± 0.45%`**. Destacan **`s133` (`+20 TP`, `439 -> 459 TP`, `91.80%` Sens)**, **`s788` (`+11 TP`, `-1 FP`, `93.20%` Acc, `0.9788` AUC)** y **`s50` (`+9 TP`, `93.10%` Acc)**; solo cae fuerte en `s643` (`-14 TP`, aunque `-6 FP`).
  * **[maxblur3 vs `ENT B2W9`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B2W9_archive2) (`n=10`):** mejora simultáneamente **las 7 métricas**: **`+16 TP` (`5G-5P`)**, **`-7 FP`**, Sensibilidad (`89.10 -> 89.42%`), Especificidad (`95.62 -> 95.76%`), Accuracy (`92.36 -> 92.59%`, **mediana `92.75%`**, `6-0-4`), F1 (`92.10 -> 92.34%`), AUC (`0.9737 -> 0.9753`, **`7-0-3`**) y BCE Loss (`0.0031 -> 0.0011`). Picos individuales notables en **`s408` (`+16 TP`, `459 TP`, `93.10%` Acc)**, **`s692` (`+14 TP`, `AUC 0.9709 -> 0.9775`)** y **`s516` (`+10 TP`, `-1 FP`, `93.20%` Acc)**.
  * **[maxblur3 vs `ENT B7W0`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_maxblur3_vs_ENT_B7W0_archive2) (`n=10`):** gana **`+16 TP` (`6-0-4`)** con mediana de Sensibilidad **`89.40 -> 90.00%`** (`s350` `+14 TP`, `s753` `+11 TP`), empatando Acc (`92.55 -> 92.51%`, pico `93.00%` en `s42`) y bajando BCE Loss (`0.0046 -> 0.0026`).
* **Comportamiento de `VAR B7W0` frente a `maxblur2` y `maxblur3` (`N=20`):**  
  Con ventana fija `7×7` sin partición (`B7W0`), `MorphPool VAR` prioriza Especificidad frente a `maxblur2` (**`-42 FP`**, destacando `s430` con `Acc 91.70 -> 92.90%` al recortar `-29 FP` aunque cede `-17 TP`) y alcanza **`8-0-2` en AUC (`p = 0.0973`)** frente a `maxblur3` (pico `AUC 0.9795` y `+9 TP` en `s590`), pero cede en `TP` (`-46 TP` vs `b=2` y `-21 TP` vs `b=3`). Resta evaluar `VAR` con partición espacial `W9 / W49` en `MaxBlur` (donde frente a `Mixed/Gated` `MorphPool VAR` sí sumó `TP`).
* **Consistencia de `SMO` (`B2W1` + `B2W9`, `N=20`):**  
  `MorphPool SMO B2W9` obtiene el **Accuracy más alto de toda la serie (`92.68%` media, `92.75%` mediana, `95.94%` Spec)** con picos de **`93.10%` Acc (`s83` con `AUC 0.9783`)** y baja pérdida (`0.0047 -> 0.0042`); en `B2W1` logra **`0.9812` AUC** (`s98`) y **`93.10%` Acc (`s214`, `+3 TP`)**.
* **Cierre técnico en `MaxBlur ResNet-18` (`N=70`):** **`0` colapsos**, empate/ligera ventaja en Accuracy (`92.45 -> 92.47%`), AUC (`0.9749 -> 0.9753`, `38-0-32`), menor `BCE Loss` (`0.0039 -> 0.0032`, mejor en `5/7` carpetas) y **`1.00×`** de tiempo (`~95.7 -> ~96.0 s`).

### 4.3. Experimentos de `GatedPool2d` alojados en `maxblur/resnet/` (`N = 30` semillas disjuntas, `0` colapsos)

Dentro de las subcarpetas `ENT/` y `SMO/` de [maxblur/resnet](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet) existen `3` carpetas cuyo baseline es **`GatedPool2d`** (semillas totalmente disjuntas respecto a `mixed_gated_tree/resnet/`). Aunque están excluidas de los agregados de `MaxBlurPool`, se resumen aquí por trazabilidad física del directorio y se consolidan en [analisis_resultados_mixed_gated_tree_vs_morphpool.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/presentaciones/analisis_resultados_mixed_gated_tree_vs_morphpool.md):

| Carpeta `Gated` en `maxblur/resnet/` | $N$ | $\Delta$ TP (`G-E-P`) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy `[Med]` | AUC-ROC (`p`, `G-E-P`) | Loss (`B -> M`) | Tiempo (`Speedup`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [ENT B2W49 (`gated`)](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_gated_vs_ENT_B2W49_archive2) | `10` | **`+12`** (`6-0-4`) | `+16` | **`89.46 -> 89.70`** | `95.22 -> 94.90` | `92.34 -> 92.30` (`6-0-4`) | **`0.9745 -> 0.9764`** (**`p=0.0482*`**, **`8-0-2`**) | **`0.0080 -> 0.0030`** | `226.5 -> 93.9s` (`2.41×`) |
| [ENT B7W0 (`gated`)](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_gated_vs_ENT_B7W0_archive2) | `10` | **`+20`** (**`8-0-2`**) | `+28` | **`88.62 -> 89.02`** | `95.70 -> 95.14` | `92.16 -> 92.08` `[92.15]` | **`0.9755 -> 0.9757`** (`4-0-6`) | **`0.0078 -> 0.0063`** | `228.0 -> 94.6s` (`2.41×`) |
| [SMO B2W1 (`gated`)](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/SMO/resnet18_gated_vs_SMO_B2W1_archive2) | `10` | **`+12`** (`7-0-3`) | `+1` | **`89.10 -> 89.34`** | `95.60 -> 95.58` | **`92.35 -> 92.46`** (`6-0-4`, pico `93.50%`) | **`0.9753 -> 0.9767`** (`8-0-2`, `p=0.1038`) | **`0.0066 -> 0.0038`** | `221.6 -> 92.3s` (`2.40×`) |
| **Agregado `Gated` en `maxblur/resnet/`** | **`30`** | **`+44` (`21-0-9`)** | `+45` | **`89.06 -> 89.35`** | `95.51 -> 95.21` | `92.28 = 92.28` (`16-0-14`) | **`0.9751 -> 0.9763`** (**`p=0.0198*`**, **`20-0-10`**) | **`0.0075 -> 0.0044`** | **`225.4 -> 93.6s` (`2.41×`)** |

* **Destacado clínico (`Gated`):** sobre esas `30` semillas ubicadas en `maxblur/resnet/`, **`MorphPool` gana `21` de `30` veces en detección de melanoma (`+44 TP / -44 FN`)**, vence **`20/30` en AUC (`p = 0.0198*`)**, recorta el `BCE Loss` en un **`41%`** (`0.0075 -> 0.0044`) y entrena **`2.41×` más rápido** (con picos de `+11 TP` en `SMO s675` y `+10 TP` en `ENT B2W49 s377`).

### 4.4. Experimentos de `MixedPool2d` reubicados en `maxblur/resnet/` (`N = 26` activas + `1` vacía, `0` colapsos)

Actualmente dentro de `ENT/` y `VAR/` de [maxblur/resnet](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet) también residen las `3` carpetas activas (`26` semillas) + `1` carpeta vacía ([VAR B2W49 `archive`](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W49_archive)) de **`MixedPool2d`** reubicadas desde `dpp/resnet/`:

| Carpeta `Mixed` en `maxblur/resnet/` | $N$ | $\Delta$ TP (`G-E-P`) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy `[Med]` | AUC-ROC `[Med]` (`G-E-P`) | Tiempo (`2.31×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [ENT B2W9 *(HTML_ONLY)*](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/ENT/resnet18_mixed_vs_ENT_B2W9_archive2) | `6` | `-15` (`2-1-3`) | `+11` | `90.17 -> 89.67` | `95.13 -> 94.77` | `92.65 -> 92.22` `[92.55->92.20]` | `0.9743 = 0.9743` `[0.9748->0.9752]` (`4-0-2`) | `226.0 -> 97.9s` |
| [VAR B2W9 (`mixed`)](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W9_archive2) | `10` | **`+21`** (`5-0-5`) | `+37` | **`89.34 -> 89.76`** | `95.76 -> 95.02` | `92.55 -> 92.39` `[92.50->92.35]` | `0.9747 -> 0.9742` (pico `0.9800`) | `226.3 -> 97.7s` |
| [VAR B2W49 (`mixed`)](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet/VAR/resnet18_mixed_vs_VAR_B2W49_archive2) | `10` | `-7` (`6-0-4`) | **`-19`** | `89.54 -> 89.40` | **`95.08 -> 95.46`** | **`92.31 -> 92.43`** `[92.20->92.45]` (`6-1-3`, pico `93.80%`) | **`0.9750 -> 0.9751`** `[0.9751->0.9761]` | `227.1 -> 98.2s` |
| **Agregado `Mixed` en `maxblur/resnet/`** | **`26`** | **`-1` (`13-1-12`)** | `+29` | `89.61 -> 89.60` | `95.35 -> 95.13` | `92.48 -> 92.37` (`11-2-13`) | `0.9747 -> 0.9745` `[Med 0.9748->0.9752]` | **`226.5 -> 98.0s` (`2.31×`)** |
| **Inventario físico total `maxblur/resnet/`** *(MaxBlur+Gated+Mixed)* | **`126`** | **`-32` (`62-5-59`)** | **`-19`** | `89.53 -> 89.47` | **`95.30 -> 95.33`** | `92.42 -> 92.40` (`59-8-59`) | **`0.9749 -> 0.9753`** (`69-0-57`, `p=0.1501`) | **`153.6 -> 95.8s` (`1.60×`)** |

* **Destacado clínico (`Mixed` reubicado):** `VAR B2W9` lidera en detección de melanomas (**`+21 TP / -21 FN`**, pico `0.9800` AUC en `s505` y `93.50%` Acc en `s284`); `VAR B2W49` vence en **`6/10` semillas en `TP` y Accuracy** (`92.43%`, `-19 FP`, pico **`93.80%` Acc** en `s365`); y `ENT B2W9` (`n=6` HTML) complementa las `10` semillas disjuntas de `mixed_gated_tree/` (`+33 TP`) para lograr **`+18 TP`** y `92.49%` Acc en `N=16`. En el inventario completo de `maxblur/resnet/` (`N=126` activas, `0` colapsos), `MorphPool` reduce falsos positivos (`-19 FP`), eleva AUC (`69-0-57`) y acelera **`1.60×`**.

---

## 5. Evaluación en `CNN Simple` (`112×112`): Resultados por Descriptor y `blur_size`

### 5.1. Descriptor `SMO` sobre `ISIC archive2` (`7` carpetas, `70` semillas)

| Experimento | `blur_size` | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` (`G-E-P`) | F1 (%) | AUC-ROC `[Med]` (`G-E-P`) | Loss (`B -> M`) | Colapsos (`B/M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [SMO B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur2_vs_SMO_B2W49_archive2) | `2` | `-3` (`+3`) `[1-0-9]` | **`-216`** | `86.40 -> 86.34` (`p=0.9739`) | **`90.24 -> 94.56`** (`p=0.0510`, **`8-0-2`**) | **`88.32 -> 90.45`** `[90.00->90.60]` (`6-0-4`, `p=0.0740`) | **`88.15 -> 90.03`** | **`0.9591 -> 0.9666`** `[0.9661->0.9671]` (**`8-0-2`**, `p=0.0680`) | `0.1937 -> 0.1940` | `0 / 0` |
| [SMO B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W1_archive2) | `3` | **`+300` (`-300`)** `[5-1-4]` | `+105` | **`79.08 -> 85.08`** (`+6.00%`, `p=0.1821`) | `95.30 -> 93.20` (`3-0-7`) | **`87.19 -> 89.14`** `[89.70->89.85]` (`5-0-5`) | **`85.53 -> 88.62`** | **`0.9611 -> 0.9653`** `[0.9658->0.9678]` (`4-0-6`) | **`0.1958 -> 0.1936`** | **`3 / 1`** |
| [SMO B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W9_archive2) | `3` | `-45` (`+45`) `[6-0-4]` | **`-293`** | `87.66 -> 86.76` (`p=0.3131`) | **`88.66 -> 94.52`** (`+5.86%`, `3-2-5`) | **`88.16 -> 90.64`** `[90.95->90.70]` (`5-0-5`) | **`88.47 -> 90.26`** | **`0.9602 -> 0.9631`** `[0.9658->0.9665]` (`5-0-5`) | **`0.1950 -> 0.1918`** | **`2 / 0`** |
| [SMO B2W25](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W25_archive2) | `3` | **`+28` (`-28`)** `[4-0-6]` | **`-132`** | **`89.66 -> 90.22`** (`p=0.6571`) | **`86.32 -> 88.96`** (`6-0-4`) | **`87.99 -> 89.59`** `[90.10->90.45]` (`5-0-5`) | **`88.45 -> 89.71`** | **`0.9619 -> 0.9658`** `[0.9660->0.9662]` (**`7-0-3`**) | **`0.1942 -> 0.1908`** | **`2 / 0`** |
| [SMO B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W49_archive2) | `3` | `-54` (`+54`) `[4-0-6]` | **`-48`** | `87.36 -> 86.28` (`p=0.4127`) | **`91.06 -> 92.02`** (**`7-0-3`**) | `89.21 -> 89.15` `[90.35->89.70]` (`4-1-5`) | `89.14 -> 88.82` | **`0.9633 -> 0.9651`** `[0.9668->0.9659]` (`3-0-7`) | **`0.1987 -> 0.1959`** | **`1 / 0`** |
| [SMO B3W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B3W0_archive2) | `3` | `-15` (`+15`) `[4-0-6]` | **`-24`** | `88.98 -> 88.68` (`p=0.8035`) | **`90.08 -> 90.56`** (**`7-0-3`**) | **`89.53 -> 89.62`** `[90.10->91.35]` (**`8-0-2`**) | **`89.54 -> 89.79`** | **`0.9659 -> 0.9670`** `[0.9670->0.9693]` (`5-0-5`) | **`0.1956 -> 0.1917`** | `0 / 1` |
| [SMO B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B7W0_archive2) | `3` | `-5` (`+5`) `[5-0-5]` | **`-246`** | `89.20 -> 89.10` (`p=0.9343`) | **`84.22 -> 89.14`** (`4-0-6`) | **`86.71 -> 89.12`** `[90.90->90.70]` (`6-0-4`) | **`88.00 -> 89.30`** | **`0.9596 -> 0.9642`** `[0.9667->0.9674]` (`6-0-4`) | **`0.1943 -> 0.1931`** | `1 / 1` |

**Interpretación de `SMO` (`archive2`):**
* **Dominio en AUC en las `7` de `7` configuraciones:** Sin excepción, `MorphPool SMO` supera a `MaxBlurPool` en AUC-ROC promedio en todas las escalas (`B2W1`, `B2W9`, `B2W25`, `B2W49`, `B3W0`, `B7W0`), logrando además menor `BCE Loss` en las `6` de `maxblur3`.
* **Consistencia de `B2W9`, `B2W25` y `B3W0`:**
  * `B2W9` obtiene el Accuracy más alto de toda la serie en `CNN Simple` (**`90.64 ± 1.02%`** con **`0` colapsos** frente al `6.15%` de desviación estándar de `MaxBlur3`).
  * `B2W25` combina mejoras simultáneas en las **5 métricas** (`+28 TP`, `-132 FP`, `Acc +1.60%`, `F1 +1.26%`, `AUC +0.0039`, `0` colapsos vs. `2`), demostrando que la partición intermedia `5×5` (`W25`) equilibra muy bien sensibilidad (`90.22%`) y estabilidad.
  * `B3W0` vence en **`8/10` semillas en Accuracy** (`Clean N=9`: `90.22% -> 91.24%`, `8-0-1`), con mediana de **`91.35%` Acc** y **`0.9693` AUC**.
* **`maxblur2` vs. `SMO B2W49` (`0` colapsos en ambos):** Con un kernel blur `2×2` sin centro impar (`MaxBlur2` introduce un desfase de medio píxel / caja `2×2`), `MorphPool SMO B2W49` aplasta la variabilidad (`std AUC 0.0138 -> 0.0041`), gana `8-0-2` en Especificidad (`-216 FP`, `p = 0.0510`) y `8-0-2` en AUC (`+0.0075`, `p = 0.0680`).

---

### 5.2. Experimento en dataset `ISIC (archive)` (`simple_maxblur3_vs_SMO_B2W1_archive`, `n = 10`)

Carpeta: [simple_maxblur3_vs_SMO_B2W1_archive](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W1_archive) (`660` imágenes test/semilla: `300` melanomas + `360` benignos).

| Método | TP / FP | Sensibilidad | Especificidad | Accuracy `[Med]` | F1 | AUC-ROC `[Med]` | BCE Loss | Colapsos | Tiempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MaxBlur3** | `2643` / `953` | `88.10 ± 11.56%` | `73.53 ± 15.55%` | `80.15 ± 4.48%` `[81.52%]` | `80.17%` | `0.9269 ± 0.0064` `[0.9289]` | `0.2968` | `5/10` | `12.49 s` |
| **MorphPool (`SMO B2W1`)** | `2596` / `839` (`-114 FP`) | `86.53 ± 10.89%` | **`76.69 ± 15.34%`** (`+3.17%`, `p=0.0731`, `7-0-3`) | **`81.17 ± 4.30%`** (`+1.02%`, `6-0-4`, **`[83.03%]`**) | **`80.77%`** | **`0.9278 ± 0.0082`** (**`8-0-2`**, `[0.9297]`) | `0.2985` | **`4/10`** | `11.75 s` (`1.06×`) |

En el dataset clásico `archive` (más pequeño y desbalanceado `300/360`), `MorphPool` confirma su ventaja en discriminación (`8/10` victorias en AUC), mediana de Accuracy (`+1.51%`) y contención de falsos positivos (`-114 FP`, `7/10` victorias en Especificidad).

---

### 5.3. Descriptor `ENT` sobre `ISIC archive2` (`6` carpetas, `60` semillas)

| Experimento | `blur_size` | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` (`G-E-P`) | F1 (%) | AUC-ROC `[Med]` (`G-E-P`) | Loss (`B -> M`) | Colapsos (`B/M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [ENT B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur2_vs_ENT_B2W1_archive2) | `2` | `-34` (`+34`) `[2-0-8]` | `+182` | `88.52 -> 87.84` | `91.62 -> 87.98` (`6-0-4`) | `90.07 -> 87.91` `[90.90->89.90]` (`2-1-7`) | `89.97 -> 88.19` | `0.9653 -> 0.9591` (`3-0-7`) | `0.1941 -> 0.1943` | `0 / 1` (`s877`) |
| [ENT B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur2_vs_ENT_B7W0_archive2) | `2` | **`+28` (`-28`)** `[5-1-4]` | `+13` | **`86.04 -> 86.60`** | `94.60 -> 94.34` (`6-0-4`) | **`90.32 -> 90.47`** `[90.90->90.65]` (`6-0-4`) | **`89.87 -> 90.08`** | **`0.9615 -> 0.9628`** `[0.9629->0.9649]` (**`7-0-3`**) | `0.1942 -> 0.1944` | **`0 / 0`** |
| [ENT B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_ENT_B2W1_archive2) | `3` | **`+56` (`-56`)** `[5-0-5]` | `+17` | **`86.38 -> 87.50`** | `91.18 -> 90.84` (`5-0-5`) | **`88.78 -> 89.17`** `[90.70->89.75]` (`4-1-5`) | **`88.54 -> 89.01`** | `0.9630 -> 0.9615` (`4-0-6`) | **`0.1934 -> 0.1906`** | **`1 / 0`** (`s842`) |
| [ENT B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_ENT_B7W0_archive2) | `3` | **`+164` (`-164`)** (**`7-0-3`**) | `+156` | **`85.22 -> 88.50`** (`p=0.0818`) | `92.54 -> 89.42` (`3-0-7`) | **`88.88 -> 88.96`** `[90.00->90.60]` (`6-0-4`) | **`88.49 -> 89.12`** | **`0.9636 -> 0.9656`** `[0.9643->0.9662]` (`6-0-4`) | **`0.1966 -> 0.1946`** | `1 / 1` |
| [ENT B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur5_vs_ENT_B2W1_archive2) | `5` | `-76` (`+76`) `[5-0-5]` | `+4` | `86.14 -> 84.62` | `95.10 -> 95.02` (`5-0-5`) | `90.62 -> 89.82` `[91.10->90.60]` (`2-1-7`) | `90.14 -> 89.11` | `0.9656 -> 0.9647` (`5-0-5`) | **`0.1966 -> 0.1932`** | `0 / 1` (`s466`) |
| [ENT B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur5_vs_ENT_B7W0_archive2) | `5` | **`+59` (`-59`)** (**`7-0-3`**) | `+365` | **`89.12 -> 90.30`** | `91.18 -> 83.88` (`3-0-7`) | `90.15 -> 87.09` `[90.85->90.00]` (`1-0-9`) | `90.08 -> 87.87` | `0.9642 -> 0.9599` (`3-0-7`) | **`0.1966 -> 0.1935`** | `0 / 1` (`s605`) |

**Interpretación de `ENT`:**
* **Efecto consistente de `B7W0` frente a `B2W1`:** Dentro de `maxblur2` y `maxblur3`, la vecindad local **`B7W0`** supera sistemáticamente a `B2W1`: en `maxblur2 ENT B7W0` gana con `0` colapsos en `TP`, `Acc`, `F1` y `AUC` (`7-0-3`); y en `maxblur3 ENT B7W0` suma **`+164 TP` (`7/10`, `Sens +3.28%`, `p=0.0818`)**, elevando la media limpia (`N=8`) de `89.72% -> 90.90%` Acc y `0.9643 -> 0.9679` AUC.
* **Desempeño frente a `MaxBlur5` (`blur_size=5`):** Un filtro gaussiano `5×5` (`[1,4,6,4,1]`) suaviza fuertemente el mapa después del `MaxPool` de stride 1, elevando la estabilidad de `MaxBlur5` en `ENT` (`0` colapsos en `20` corridas, `Acc > 90%` en ambas carpetas). Aunque `MorphPool` conserva ventaja de TP en `B7W0` (`+59 TP`), sufre un colapso severo en `s605` (`Spec 90.0 -> 40.8%`) y cede en `9/10` semillas de Accuracy en `ENT B7W0`.

---

## 6. Diagnóstico de Colapsos de Semilla, Medianas y Subconjuntos Limpios

A diferencia de la comparación con `DPP` —donde `MorphPool` sufrió más colapsos (`18` vs. `12`)—, **frente a `MaxBlurPool`, `MorphPool` colapsa significativamente MENOS veces**:
* **`ISIC archive2` (`N=150`):** **`MaxBlurPool = 11` colapsos (`7.3%`)** vs. **`MorphPool = 7` colapsos (`4.7%`)**. En `CNN Simple SMO` (`N=70`), la diferencia es de **`9` (`12.9%`)** en `MaxBlur` contra apenas **`3` (`4.3%`)** en `MorphPool`.
* **Rescates extremos de `MorphPool` sobre colapsos de `MaxBlur3` (`Spec < 65%` o `Sens < 65%` en MaxBlur):**
  * `maxblur3 SMO B7W0 s411`: MaxBlur `Spec = 8.00%` (`Acc 53.10%`, `AUC 0.8924`) $\rightarrow$ MorphPool `Spec = 64.80%` (`Acc 80.10%`, **`+27.00%`**, `AUC 0.9548`).
  * `maxblur3 SMO B2W9 s895`: MaxBlur `Spec = 60.60%` (`Acc 78.00%`) $\rightarrow$ MorphPool `Spec = 92.40%` (`Acc 91.20%`, **`+13.20%`**, `AUC +0.0215`).
  * `maxblur3 SMO B2W9 s52`: MaxBlur `Spec = 58.80%` (`Acc 75.20%`) $\rightarrow$ MorphPool `Spec = 89.40%` (`Acc 88.10%`, **`+12.90%`**).
  * `maxblur3 SMO B2W25 s55`: MaxBlur `Spec = 63.20%` (`Acc 79.20%`) $\rightarrow$ MorphPool `Spec = 90.60%` (`Acc 90.40%`, **`+11.20%`**) y `s199` (`Acc 78.00 -> 85.40%`, `+7.40%`).
  * `maxblur3 SMO B2W1 s985` y `s417`: MaxBlur cae por **Sensibilidad** (`62.80%` y `59.60%`) $\rightarrow$ MorphPool los rescata a **`85.00%`** (`Acc +9.90%`) y **`93.00%`** (`Acc +8.40%`, `AUC +0.0477`).
* **Colapsos propios de `MorphPool`:**
  * `maxblur5 ENT B7W0 s605`: `Acc 89.80 -> 68.60%` (`-21.20%`, `Spec 90.00 -> 40.80%`, `Sens 96.40%`).
  * `maxblur2 ENT B2W1 s877`: `Acc 91.10 -> 73.00%` (`-18.10%`, `Spec 92.60 -> 50.60%`).
  * `maxblur3 ENT B7W0 s568`: `Acc 89.20 -> 78.20%` (`-11.00%`, `Spec 87.40 -> 62.20%`).
  * `maxblur3 SMO B3W0 s126`: `Acc 83.30 -> 75.00%` (`-8.30%`, `Spec 71.80 -> 53.40%`).
  * `maxblur5 ENT B2W1 s466`: `Acc 90.80 -> 82.60%` (`-8.20%`, único colapso por `Sens`: `86.80 -> 65.20%`, `Spec 100.00%`).

### Resumen de subconjuntos sin colapso (`Sens >= 70%` y `Spec >= 70%` en ambos métodos)

| Subgrupo (`archive2`) | `N` Total $\rightarrow$ Limpio | Sens Limpio | Spec Limpio | Acc Limpio (`G-E-P`) | F1 Limpio | AUC Limpio (`G-E-P`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL `archive2`** | `200 -> 183` | `88.12 -> 88.22%` | `93.83 -> 93.87%` | `90.98 -> 91.05%` (`81-10-92`) | `90.72 -> 90.80%` | `0.9685 -> 0.9689` (`94-0-89`) |
| **Simple `ALL`** | `130 -> 113` | `87.15 -> 87.44%` | `92.99 -> 92.88%` | `90.07 -> 90.16%` (`49-4-60`) | `89.79 -> 89.91%` | `0.9645 -> 0.9649` (`56-0-57`) |
| **Simple `SMO`** | `70 -> 59` | `87.41 -> 87.29%` | **`92.81 -> 93.32%`** | **`90.11 -> 90.31%`** (`30-1-28`) | **`89.86 -> 90.02%`** | **`0.9651 -> 0.9663`** (`29-0-30`) |
| **Simple `ENT`** | `60 -> 54` | `86.86 -> 87.61%` | `93.18 -> 92.40%` | `90.02 -> 90.01%` (`19-3-32`) | `89.71 -> 89.79%` | `0.9639 -> 0.9634` (`27-0-27`) |
| **Simple `maxblur2`** | `30 -> 29` | `86.90 -> 86.63%` | **`92.14 -> 93.73%`** | **`89.52 -> 90.18%`** (`14-1-14`) | **`89.27 -> 89.83%`** | **`0.9618 -> 0.9638`** (`18-0-11`) |
| **Simple `maxblur3`** | `80 -> 66` | `87.14 -> 87.59%` | `93.30 -> 92.87%` | `90.22 -> 90.23%` (`32-2-32`) | `89.92 -> 89.99%` | `0.9656 -> 0.9657` (`30-0-36`) |

> **Lectura clave:** Incluso eliminando todas las semillas colapsadas (`N=59` en `SMO`, `N=29` en `maxblur2`, `N=66` en `maxblur3`, `N=183` global en `archive2`), **`MorphPool` conserva su superioridad en TP (`+93`), Accuracy (`90.98 -> 91.05%`), F1 y AUC**, demostrando que su ventaja frente a `MaxBlurPool` no depende únicamente de rescatar fallos extremos del baseline, sino también de un desempeño sólido en régimen normal.

---

## 7. Interpretación Teórica y Síntesis Comparativa

1. **Ordenamiento morfológico RGB (`SMO`) vs. anti-aliasing gaussiano (`MaxBlurPool`):**  
   `MaxBlurPool` toma primero el máximo local (`MaxPool` 2×2 stride 1) y luego aplica un filtro pasa-bajos espacial fijo (`blur_size × blur_size`) antes de submuestrear. Ese paso de suavizado atenúa artefactos de aliasing traslacional, pero **sacrifica la relación espectral exacta entre canales R, G, B y los bordes microscópicos de pigmentación** en dermatoscopía. Por el contrario, `AdaptiveMorphPooling2d` con descriptor de homogeneidad **`SMO`** selecciona píxeles reales sin alterar ni difuminar los vectores RGB originales, razón por la cual vence de forma estadísticamente significativa en `CNN Simple SMO` (**`p = 0.0137`** Acc, **`p = 0.0100`** F1, **`p = 0.0116`** AUC) y consigue además **`BCE Loss` inferior (`-0.0021` global)**.
2. **Interacción `SMO` vs. `ENT` frente al suavizado espacial:**  
   Mientras `SMO` mide suavidad cromática coherente con los bordes de la lesión, la entropía escalar (`ENT`) puede asignar valores extremos tanto a textura maligna heterogénea como a ruido de vello o burbujas en lesiones benignas. Frente a un operador muy suavizado como `MaxBlur5` (`5×5`), esa sensibilidad de `ENT` al ruido puntual aumenta los falsos positivos (`+365 FP` en `ENT B7W0`); en cambio, usando `SMO` (o `ENT B7W0` frente a `maxblur2/3`), el equilibrio clínico es superior.
3. **Implicación directa para la tesis (comparación cruzada de paradigmas SOTA):**  
   * Frente a **`MaxBlurPool`** (operador clásico anti-aliasing **sin parámetros aprendibles**): `MorphPool` **gana globalmente (`N=200`), gana significativamente en `CNN Simple SMO` (`p = 0.0137*`) y `maxblur3` (`p = 0.0427*`), reduce los colapsos (`11 -> 7`), mejora el `BCE Loss`, empata en tiempo de ejecución (`1.00×`), y en `ResNet-18` (`N=70`) vence en `TP (+65)` con `ENT` y en `Especificidad (p=0.0242*)` con `SMO`**.
   * Frente a **`Detail-Preserving Pooling` (`dpp_sym` / `dpp_asym`)**: en `CNN Simple`, `dpp_asym` explota pesos por píxel/canal entrenables (`α_c, λ_c`), pero en **`ResNet-18`**, `MorphPool` vuelve a imponerse en todas las métricas (`Acc 92.30%`, `AUC 0.9750`) siendo además **`2.94×` más rápido**.

---

## 8. Conclusiones y Próximos Pasos Recomendados

1. **Resultado defendible para avance de tesis:** Con `MaxBlurPool` (en especial `maxblur3`, la configuración canonizada de Zhang 2019), la hipótesis de la tesis queda sólidamente respaldada en `CNN Simple` (`SMO`: `+1.51%` Acc, `p = 0.0137*`; `+0.0037` AUC, `p = 0.0116*`; `-854 FP`) y muestra doble ventaja en `ResNet-18`: **`ENT B2W49/B2W9/B7W0` para maximizar detección de melanomas (`+65 TP / -65 FN`, hasta `92.63%` Acc)** y **`SMO B2W9` para máxima Especificidad y Accuracy (`92.68%` Acc, `95.94%` Spec)**.
2. **Higiene y consistencia del reporte:** Reubicar hacia [mixed_gated_tree/resnet/](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/mixed_gated_tree/resnet) tanto las `3` carpetas de `GatedPool2d` (`ENT_B2W49`, `ENT_B7W0`, `SMO_B2W1`) como las `3` activas + `1` vacía de `MixedPool2d` (`ENT_B2W9`, `VAR_B2W9`, `VAR_B2W49`, `VAR_B2W49_archive`) alojadas actualmente dentro de `maxblur/resnet/`, y mantener [simple_maxblur3_vs_SMO_B2W1_archive](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/simple/simple_maxblur3_vs_SMO_B2W1_archive) separada como dataset **`archive`** (`660` imágenes test) frente a los `20` experimentos de **`archive2`**.
3. **Experimentos faltantes de mayor valor para cerrar la matriz de `MaxBlurPool`:**
   - Evaluar **`VAR B2W9` / `B2W49`** frente a `maxblur3` en `CNN Simple` y `ResNet-18` (ya se comprobó `VAR B7W0`, falta evaluar ventana particionada `W9/W49`).
   - Evaluar **`maxblur5` con `SMO B2W9`** para separar el efecto real de `blur_size=5` del efecto del descriptor `ENT`.
   - Evaluar **`VGG-16`** con `maxblur3` vs `SMO B2W9` y `ENT B2W49`.
