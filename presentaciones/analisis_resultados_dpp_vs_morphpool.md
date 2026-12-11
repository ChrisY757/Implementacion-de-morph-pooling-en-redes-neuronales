# Análisis Detallado e Interpretación de Resultados: Detail-Preserving Pooling (`dpp_sym` / `dpp_asym`) vs. Adaptive MorphPooling2d

**Carpeta analizada:** [experimentos_SOTA/reportes agregado/dpp](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp)  
**Código de implementación evaluado:** [morph_pool_layer.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/morph_pool_layer.py), [models.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/models.py), [train_eval.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/train_eval.py)  

---

## 1. Resumen Ejecutivo

Se evaluó de forma pareada el bloque de pooling SOTA **Detail-Preserving Pooling (`Lite-DPP`, CVPR 2018)** —en sus dos variantes oficiales, simétrica (`dpp_sym`) y asimétrica (`dpp_asym`)— frente al operador propuesto **AdaptiveMorphPooling2d (`MorphPool`)** sobre el conjunto de prueba de **ISIC (`archive2`)** (`500` melanomas + `500` lesiones benignas = `1,000` imágenes por semilla, `50` épocas, GPU NVIDIA Tesla T4, `pool_scope = "first"`, `blur_size = 3`, umbral de decisión `0.5`, y `weight_decay = 0.0` en parámetros de pooling).

El repositorio analizado contiene **23 carpetas experimentales activas** (`22` experimentos propios de **DPP** —`214` semillas oficiales más `1` semilla HTML extra fuera de JSON— y `1` carpeta residual de `MixedPool2d` dentro de `dpp/simple/SMO/` que duplica a su homónima en `mixed_gated_tree/`). **Actualización de organización del repositorio:** las carpetas `resnet18_mixed_*` fueron reubicadas fuera de [dpp/resnet](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet) (ahora alojadas en [maxblur/resnet](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/maxblur/resnet)), por lo que `dpp/resnet/` queda dedicado exclusivamente al experimento [resnet18_dpp_sym_vs_SMO_B2W1_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2) (`N=10`) junto con su reporte [evaluacion_colores_falsos.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2/evaluacion_colores_falsos.md).

### Hallazgos clave
1. **Superioridad integral y aceleración 2.94× en `ResNet-18` (`dpp_sym` vs. `SMO B2W1`, `n=10`):**  
   Sobre el backbone profundo (`224×224`), `MorphPool` supera a `dpp_sym` en **todas las métricas clínicas y agregadas** sin ningún colapso (`0/10`): reduce falsos negativos (`+8 TP / -8 FN`), recorta falsos positivos en **12.2%** (`263 -> 231`, `-32 FP`), eleva la Especificidad en `+0.64%` (`8` victorias vs. `2` derrotas, `p = 0.0868`), el Accuracy en `+0.40%` (`91.90% -> 92.30%`, `6G-2E-2P`), el F1 en `+0.39%` (`91.66% -> 92.06%`) y el AUC-ROC en `+0.0018` (`0.9733 -> 0.9750`, `8` victorias vs. `2` derrotas), reduciendo además el tiempo por corrida de **`282.13 s` a `95.97 s` (`2.94×` más rápido)**.
2. **En `CNN Simple` (`112×112`), `MorphPool` empata estadísticamente con `dpp_sym` pero queda por debajo de `dpp_asym` en medias globales:**
   - Contra **`dpp_sym` (`N=100` en CNN Simple):** empate técnico completo en Accuracy media (`88.63% -> 88.66%`, `+0.03%`, `p = 0.9523`), **mediana de Accuracy idéntica (`90.70% -> 90.70%`)**, **mediana de AUC superior para `MorphPool` (`0.9668 -> 0.9676`, `+0.0008`)**, menor tasa de falsos positivos (`-371 FP`, Especificidad `+0.74%`) y **misma cantidad de colapsos (`8` vs. `8`)**, entrenando **`1.60×` más rápido** con cero parámetros aprendibles de pooling.
   - Contra **`dpp_asym` (`N=100` JSON / `N=104` con `B7W0 ENT`):** `dpp_asym` actúa como un realzador adaptativo de picos positivos (`(I - Î)_+^{λ_c}`), obteniendo ventaja estadística en CNN Simple sobre los 100 runs JSON (`Accuracy -1.24%`, `p = 0.0207`; `F1 -1.04%`, `p = 0.0144`; `AUC -0.0029`, `p = 0.0108`), aunque sufre en `B7W0 ENT` (`4` semillas HTML), donde `MorphPool` gana `4/4` veces en AUC (`p = 0.0510`) y `+0.72%` en Accuracy.
3. **Máxima ganancia clínica de Sensibilidad con descriptor `VAR` (`+209 TP` en `B2W1 + B2W49`):**  
   Los pares `dpp_asym` vs. `VAR B2W1` (`+103 TP`, `8G-1E-1P`, `Sens +2.06%`, `p = 0.0445*`) y `dpp_asym` vs. `VAR B2W49` (`+106 TP`, `8G-0E-2P`, `Sens +2.12%`, `p = 0.0869`) produjeron la mayor reducción de melanomas perdidos (`-209 FN` combinados), a costa de una caída de Especificidad concentrada en semillas con desplazamiento del umbral `0.5`.
4. **Los colapsos de umbral en `CNN Simple` distorsionan fuertemente las medias:**  
   En `CNN Simple`, la ausencia de calibración y el cuello de botella denso provocan colapsos con AUC alto (`>0.92`) pero `Sens` o `Spec < 70%` en **ambos métodos** (`12/200` en DPP vs. `18/200` en MorphPool). Al analizar **medianas** y **subconjuntos libres de colapso (`N=174`)**, la brecha en Accuracy de `CNN Simple` se comprime de `-0.62%` a `-0.26%` (y a `0.00%` en `dpp_sym`).

---

## 2. Auditoría de Integridad de Datos y Cobertura Experimental

Antes de interpretar cualquier agregado, se auditaron los archivos `.json`, `_agregado.html` y HTML individuales de las `23` carpetas actualmente presentes dentro de [experimentos_SOTA/reportes agregado/dpp](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp).

| Hallazgo de Auditoría | Carpeta Afectada | Detalle Verificado | Tratamiento en el Análisis |
| :--- | :--- | :--- | :--- |
| **JSON completo (`n=10`)** | 21 carpetas DPP (`20` Simple + `1` ResNet-18) | Tienen `1` JSON, `1` HTML agregado y `10` HTML individuales pareados (`210` corridas oficiales). | Incluidas íntegramente en los agregados DPP (`N=214`). |
| **Solo HTML parcial (`HTML_ONLY`, `n=4`)** | [simple_dpp_asym_vs_ENT_B7W0_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_asym_vs_ENT_B7W0_archive2) | `0` JSON, `0` HTML agregado, **`4` HTML individuales** (semillas `115, 732, 904, 996`). | Parseada desde HTML, reportada en subgrupo `ALL DPP (N=214)` y marcada como parcial (`n=4`). |
| **Semilla extra HTML fuera del JSON (`11` vs. `10`)** | [simple_dpp_sym_vs_SMO_B2W9_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_sym_vs_SMO_B2W9_archive2) | El JSON oficial registra `10` semillas; existe `1` HTML adicional (**semilla `590`**). | Reportado tanto el oficial (`N=214`) como el impacto de incluir la `590` (`N=215`), detallándola por separado. |
| **Directorio `dpp/resnet/` depurado** | [resnet18_dpp_sym_vs_SMO_B2W1_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2) | Las carpetas `resnet18_mixed_*` (`VAR B2W9/B2W49`, `ENT B2W9` y `VAR B2W49 archive`) fueron movidas fuera de `dpp/resnet/` hacia `maxblur/resnet/`. Solo permanece `dpp_sym SMO B2W1` (`n=10`) + [evaluacion_colores_falsos.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2/evaluacion_colores_falsos.md). | `dpp/resnet/` ahora refleja 100% experimentos `DPP`. Las corridas `Mixed` reubicadas se reportan en `maxblur/` y `mixed_gated_tree/`. |
| **Experimento no-DPP duplicado en `dpp/simple/SMO/`** | [simple_mixed_vs_SMO_B2W9_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_mixed_vs_SMO_B2W9_archive2) | Copia exacta de las mismas `10` semillas de `MixedPool2d` que ya existen en `mixed_gated_tree/simple/SMO/`. | **Excluido** de DPP (detallado en **Sección 6**) y deduplicado en el total global. |

### Cobertura de la matriz experimental (`archive2`, 50 épocas, `scope=first`)

* **`ResNet-18` (`224×224`):** Cuenta con `1` configuración completa **`dpp_sym vs SMO B2W1` (`n=10`)**. Siguen faltando en `ResNet-18` todo **`dpp_asym`** y `dpp_sym` para `SMO B2W9/B2W49`, `VAR` y `ENT`, además de **`VGG-16`**.
* **`CNN Simple` (`112×112`):**
  * **`SMO` (`9` carpetas):** `dpp_sym` (`B2W9, B2W49, B3W0, B7W0` — falta `B2W1`) y `dpp_asym` completo (`B2W1, B2W9, B2W49, B3W0, B7W0`).
  * **`VAR` (`5` carpetas):** `dpp_sym` (`B2W1, B2W49` — faltan `B2W9, B3W0, B7W0`) y `dpp_asym` (`B2W1, B2W9, B2W49` — faltan `B3W0, B7W0`).
  * **`ENT` (`7` carpetas):** `dpp_sym` (`B2W1, B2W9, B2W49, B7W0` — falta `B3W0`) y `dpp_asym` (`B2W9, B2W49` completas + `B7W0` parcial `4/10` — faltan `B2W1, B3W0` y 6 semillas de `B7W0`).

---

## 3. Tablas Agregadas Globales y por Subgrupo (DPP vs. MorphPool)

> **Convención en todo el documento:** En `Baseline -> Propuesto`, el valor izquierdo corresponde al método SOTA (**DPP** o **Mixed**) y el derecho a **AdaptiveMorphPooling2d (MorphPool)**. `G-E-P` indica **Gana - Empata - Pierde** para MorphPool frente al baseline. Los deltas `d` positivos en TP, Sens, Spec, Acc, F1 y AUC favorecen a MorphPool; deltas negativos en FN, FP, Loss y Tiempo favorecen a MorphPool.

| Subgrupo | Semillas ($N$) | $\Delta$ TP / ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) | F1-Score (%) | AUC-ROC | Tiempo / run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL DPP (Oficial JSON + `B7W0 ENT`)** | `214` | `-524` (`+524`) `[93-6-115]` | `+695` | `87.29 -> 86.80` (`-0.49%`, `p=0.2461`) | `91.46 -> 90.81` (`-0.65%`, `p=0.4087`) | `89.38 -> 88.81` (`-0.57%`, `p=0.1205`) | `89.31 -> 88.75` (`-0.56%`, `p=0.0775`) | `0.9645 -> 0.9629` (`-0.0016`, `p=0.0687`) | `73.80s -> 42.21s` (**`1.75×`**) |
| **ALL DPP (+ semilla extra `590`)** | `215` | `-518` (`+518`) `[94-6-115]` | `+715` | `87.30 -> 86.82` (`-0.48%`, `p=0.2516`) | `91.47 -> 90.81` (`-0.67%`, `p=0.3955`) | `89.39 -> 88.81` (`-0.57%`, `p=0.1163`) | `89.32 -> 88.75` (`-0.56%`, `p=0.0746`) | `0.9645 -> 0.9629` (`-0.0016`, `p=0.0627`) | `73.76s -> 42.19s` (**`1.75×`**) |
| **ResNet-18 (`dpp_sym SMO B2W1`)** | `10` | **`+8` (`-8`)** `[4-2-4]` | **`-32`** | **`89.06 -> 89.22`** (`+0.16%`, `p=0.6857`) | **`94.74 -> 95.38`** (`+0.64%`, `p=0.0868`, `8-0-2`) | **`91.90 -> 92.30`** (`+0.40%`, `p=0.1066`, `6-2-2`) | **`91.66 -> 92.06`** (`+0.39%`, `p=0.1282`) | **`0.9733 -> 0.9750`** (`+0.0018`, `p=0.1219`, `8-0-2`) | `282.13s -> 95.97s` (**`2.94×`**) |
| **CNN Simple DPP (Todas)** | `204` | `-532` (`+532`) `[89-4-111]` | `+727` | `87.20 -> 86.68` (`-0.52%`, `p=0.2386`) | `91.30 -> 90.59` (`-0.71%`, `p=0.3874`) | `89.25 -> 88.63` (`-0.62%`, `p=0.1086`) | `89.19 -> 88.58` (`-0.61%`, `p=0.0680`) | `0.9641 -> 0.9623` (`-0.0018`, `p=0.0551`) | `63.58s -> 39.57s` (**`1.61×`**) |
| **CNN Simple — `dpp_sym`** | `100` | `-338` (`+338`) `[41-1-58]` | **`-371`** | `87.33 -> 86.65` (`-0.68%`, `p=0.3352`) | **`89.93 -> 90.68`** (`+0.74%`, `p=0.5009`, `55-3-42`) | **`88.63 -> 88.66`** (`+0.03%`, `p=0.9523`, `47-4-49`) | `88.75 -> 88.60` (`-0.16%`, `p=0.7609`) | `0.9631 -> 0.9625` (`-0.0006`, `p=0.7035`) | `63.10s -> 39.43s` (**`1.60×`**) |
| **CNN Simple — `dpp_asym` (incl. `B7W0`)** | `104` | `-194` (`+194`) `[48-3-53]` | `+1098` | `87.09 -> 86.72` (`-0.37%`, `p=0.4988`) | `92.61 -> 90.50` (`-2.11%`, `p=0.0839`) | `89.85 -> 88.61` (`-1.24%`, **`p=0.0207*`**) | `89.61 -> 88.57` (`-1.04%`, **`p=0.0144*`**) | `0.9650 -> 0.9620` (`-0.0029`, **`p=0.0108*`**) | `64.05s -> 39.71s` (**`1.61×`**) |
| **CNN Simple — Descriptor `SMO`** | `90` | `-438` (`+438`) `[35-0-55]` | `+456` | `87.29 -> 86.32` (`-0.97%`, `p=0.1725`) | `92.11 -> 91.10` (`-1.01%`, `p=0.4206`) | `89.70 -> 88.71` (`-0.99%`, `p=0.1055`) | `89.52 -> 88.56` (`-0.96%`, `p=0.0865`) | `0.9654 -> 0.9635` (`-0.0018`, `p=0.1296`) | `64.28s -> 39.91s` (**`1.61×`**) |
| **CNN Simple — Descriptor `VAR`** | `50` | **`+99` (`-99`)** `[27-2-21]` | `+602` | **`87.34 -> 87.74`** (`+0.40%`, `p=0.4451`) | `92.16 -> 89.75` (`-2.41%`, `p=0.1029`) | `89.75 -> 88.74` (`-1.01%`, `p=0.0970`) | `89.68 -> 88.93` (`-0.75%`, `p=0.0960`) | `0.9646 -> 0.9621` (`-0.0025`, `p=0.1529`) | `64.09s -> 39.87s` (**`1.61×`**) |
| **CNN Simple — Descriptor `ENT`** | `64` | `-193` (`+193`) `[27-2-35]` | **`-331`** | `86.98 -> 86.38` (`-0.60%`, `p=0.5102`) | **`89.48 -> 90.52`** (`+1.03%`, `p=0.5134`) | **`88.23 -> 88.45`** (`+0.22%`, `p=0.7706`) | `88.35 -> 88.35` (`-0.00%`, `p=0.9938`) | `0.9618 -> 0.9607` (`-0.0011`, `p=0.5832`) | `62.21s -> 38.87s` (**`1.60×`**) |

> **Nota sobre `dpp_asym` (`N=104` vs. JSON `N=100`):** En los `100` runs JSON de `CNN Simple dpp_asym`, las métricas sin las `4` semillas de `ENT B7W0` fueron: Accuracy `89.87% -> 88.55%`, AUC `0.9651 -> 0.9619`; el efecto de `B7W0` (`+0.0034` AUC, `+0.72%` Acc) modera ligeramente la media aunque los p-valores reportados arriba corresponden a los `104` pares completos (`p = 0.0207` Acc, `p = 0.0144` F1, `p = 0.0108` AUC).

---

## 4. Backbone Profundo: `ResNet-18` (`dpp_sym` vs. `SMO B2W1`)

Archivo fuente: [resnet18_dpp_sym_vs_SMO_B2W1_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2)

En la única prueba disponible sobre arquitectura profunda (`ResNet-18`, resolución `224×224`, reemplazo de la primera capa `maxpool` según `pool_scope=first`), `AdaptiveMorphPooling2d (SMO B2W1)` obtiene un resultado **consistentemente favorable** frente a `Lite-DPP Sym`:

### Tabla 4.1 — Resultados semilla por semilla (`ResNet-18`, `n = 10`)

| Semilla | AUC (`dpp_sym -> Morph`) | Accuracy (`dpp_sym -> Morph`) | Sensibilidad (`TP -> TP`) | Especificidad (`FP -> FP`) | BCE Loss (`dpp_sym -> Morph`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `252` | `0.9683 -> 0.9767` (**`+0.0084`**) | `91.40% -> 92.20%` (`+0.80%`) | `88.60% -> 88.20%` (`443 -> 441`) | `94.20% -> 96.20%` (`29 -> 19`) | `0.0059 -> 0.0057` |
| `83` | `0.9751 -> 0.9794` (`+0.0043`) | `92.70% -> 92.60%` (`-0.10%`) | `89.80% -> 89.80%` (`449 -> 449`) | `95.60% -> 95.40%` (`22 -> 23`) | `0.0152 -> 0.0210` |
| `419` | `0.9762 -> 0.9781` (`+0.0019`) | `91.50% -> 92.70%` (`+1.20%`) | `88.20% -> 88.60%` (`441 -> 443`) | `94.80% -> 96.80%` (`26 -> 16`) | `0.0019 -> 0.0009` |
| `269` | `0.9695 -> 0.9717` (`+0.0022`) | `91.70% -> 91.70%` (`0.00%`) | `89.00% -> 88.60%` (`445 -> 443`) | `94.40% -> 94.80%` (`28 -> 26`) | `0.0232 -> 0.0170` |
| `820` | `0.9714 -> 0.9673` (`-0.0041`) | `91.60% -> 90.80%` (`-0.80%`) | `90.60% -> 88.20%` (`453 -> 441`) | `92.60% -> 93.40%` (`37 -> 33`) | `0.0022 -> 0.0083` |
| `176` | `0.9730 -> 0.9748` (`+0.0018`) | `91.80% -> 92.80%` (`+1.00%`) | `87.00% -> 88.80%` (`435 -> 444`) | `96.60% -> 96.80%` (`17 -> 16`) | `0.0012 -> 0.0008` |
| `204` | `0.9780 -> 0.9770` (`-0.0010`) | `92.30% -> 92.60%` (`+0.30%`) | `90.20% -> 90.00%` (`451 -> 450`) | `94.40% -> 95.20%` (`28 -> 24`) | `0.0001 -> 0.0001` |
| `787` | `0.9729 -> 0.9745` (`+0.0016`) | `91.80% -> 91.80%` (`0.00%`) | `88.80% -> 90.20%` (`444 -> 451`) | `94.80% -> 93.40%` (`26 -> 33`) | `0.0002 -> 0.0007` |
| `875` | `0.9745 -> 0.9768` (`+0.0023`) | `91.70% -> 93.20%` (**`+1.50%`**) | `88.80% -> 90.20%` (`444 -> 451`) | `94.60% -> 96.20%` (`27 -> 19`) | `0.0002 -> 0.0001` |
| `483` | `0.9739 -> 0.9740` (`+0.0001`) | `92.50% -> 92.60%` (`+0.10%`) | `89.60% -> 89.60%` (`448 -> 448`) | `95.40% -> 95.60%` (`23 -> 22`) | `0.0029 -> 0.0025` |
| **Resumen (`N=10`)** | **`0.9733 -> 0.9750`** (`p=0.1219`, **`8-0-2`**) | **`91.90% -> 92.30%`** (`p=0.1066`, **`6-2-2`**) | **`89.06% -> 89.22%`** (`4453 -> 4461`, **`+8 TP`**) | **`94.74% -> 95.38%`** (`263 -> 231`, **`-32 FP`**, **`8-0-2`**) | `0.0053 -> 0.0057` |

**Interpretación:**
* **Estabilidad perfecta (`0` colapsos):** La desviación estándar de `MorphPool` en Accuracy (`±0.70%`) y Sensibilidad (`±0.82%`) confirma que la combinación de bloques residuales + entrada `224×224` elimina completamente la inestabilidad de umbral observada en `CNN Simple`.
* **Medianas aún mejores que la media:** `MedAcc 91.75% -> 92.60%` (**`+0.85%`**), `MedAUC 0.9734 -> 0.9757` (`+0.0023`), alcanzando un techo individual de **`93.20%` Accuracy** (semilla `875`) y **`0.9794` AUC** (semilla `83`).
* **Ventaja computacional masiva (`2.94×`):** En `ResNet-18`, el mapa de entrada al bloque `layer1` tras `conv1` tiene `64` canales a resolución `112×112 -> 56×56`. `dpp_sym` debe calcular filtros promedio gaussianos/locales `AvgPool2d`, restas, potencias `(d^2 + eps2)^{λ/2}` en FP32 y gradientes de `α_c, λ_c` por cada canal y época (`282.13 s/run`), mientras que `MorphPool` realiza los cálculos en tensores precomputados estáticamente y reduce el tiempo a **`95.97 s/run`** (ahorro de **`31 minutos`** en solo 10 semillas).

### Tabla 4.2 — Evaluación Intrínseca de Señal RGB (`evaluacion_colores_falsos.md`, `1,000` imágenes de test)

Dentro de [resnet18_dpp_sym_vs_SMO_B2W1_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2) se incluye [evaluacion_colores_falsos.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/resnet/resnet18_dpp_sym_vs_SMO_B2W1_archive2/evaluacion_colores_falsos.md), que cuantifica la generación de **colores sintéticos** y distorsión cromática ($\Delta E_{\min}$ y PSNR) sobre las `1,000` imágenes de evaluación a ambas resoluciones (`224×224 -> 112×112` y `112×112 -> 56×56`):

| Operador de Pooling | % Colores Falsos (`224→112` / `112→56`) | $\Delta E_{\min}$ (`0..255`) | PSNR vs Area (`dB`) |
| :--- | :---: | :---: | :---: |
| **`MorphPool (SMO B2W1)`** | **`0.00%` / `0.00%`** | **`0.0000` / `0.0000`** | `34.86 / 32.92` |
| `MaxPool2d (Marginal)` | `15.25%` / `16.81%` | `0.2016` / `0.2506` | `34.82 / 32.88` |
| `Lite-DPP Sym (CVPR 2018)` | `91.48%` / `94.45%` | `1.8706` / `2.3947` | `78.39 / 77.00` |
| `Lite-DPP Asym (CVPR 2018)` | `91.49%` / `94.43%` | `1.8657` / `2.3920` | `65.96 / 66.94` |
| `MixedPool2d (AISTATS 2016)` | `93.49%` / `95.67%` | `1.5825` / `2.0827` | `40.84 / 38.90` |
| `GatedPool2d (AISTATS 2016)` | `93.97%` / `95.96%` | `1.5365` / `2.0308` | `39.86 / 37.96` |
| `MaxBlurPool2d (Tri-3, 2019)` | `95.21%` / `96.81%` | `1.5870` / `2.0906` | `35.02 / 32.98` |

> **Lectura empírica:** Todos los operadores SOTA interpolados generan entre **`91.48%` y `95.21%`** de píxeles RGB inexistentes en la imagen original (`224×224 -> 112×112`), mientras `MorphPool` preserva exactamente **`0.00%` de colores falsos** (`ΔE_min = 0.0000`).

---

## 5. Evaluación en `CNN Simple` (`112×112`): Análisis por Descriptor

### 5.1. Descriptor `SMO` (Smoothness / Homogeneidad — 9 carpetas DPP)

| Experimento | Variante | $N$ | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` | F1 (%) | AUC-ROC `[Med]` (`G-E-P`) | Colapsos (`B/M`) | Tiempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [SMO B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_sym_vs_SMO_B2W49_archive2) | `dpp_sym` | 10 | `-183` (`+183`) `[6-0-4]` | `0` | `86.86 -> 83.20` (`p=0.4705`) | `92.92 -> 92.92` (`p=1.0000`) | `89.89 -> 88.06` `[90.95 -> 90.65]` | `89.55 -> 86.73` | `0.9663 -> 0.9652` `[0.9659 -> 0.9699]` (`6-0-4`) | `0 / 1` (`s284`) | `63.9s -> 39.8s` |
| [SMO B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_sym_vs_SMO_B2W9_archive2) | `dpp_sym` | 10 | `-8` (`+8`) `[4-0-6]` | **`-27`** | `88.08 -> 87.92` (`p=0.8520`) | **`93.48 -> 94.02`** (`p=0.6222`) | **`90.78 -> 90.97`** `[91.25 -> 91.25]` (`7-0-3`) | **`90.53 -> 90.68`** | **`0.9688 -> 0.9688`** `[0.9701 -> 0.9705]` (`5-0-5`) | `0 / 0` | `62.2s -> 38.5s` |
| *(+ extra HTML `s590`)* | `dpp_sym` | +1 | `+6` (`+448->454`) | `+20` (`31->51`) | `89.60 -> 90.80` | `93.80 -> 89.80` | `91.70 -> 90.30` | — | `0.9702 -> 0.9622` | `0 / 0` | — |
| [SMO B3W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_sym_vs_SMO_B3W0_archive2) | `dpp_sym` | 10 | `-40` (`+40`) `[2-0-8]` | `+83` | `85.68 -> 84.88` (`p=0.4801`) | `93.80 -> 92.14` (`p=0.7151`) | `89.74 -> 88.51` `[90.55 -> 91.05]` (`6-1-3`) | `89.23 -> 88.39` | `0.9637 -> 0.9581` `[0.9650 -> 0.9656]` (`5-0-5`) | `1 / 1` (`s56`, `s148`) | `64.3s -> 40.1s` |
| [SMO B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_sym_vs_SMO_B7W0_archive2) | `dpp_sym` | 10 | `-69` (`+69`) `[3-0-7]` | **`-88`** | `87.88 -> 86.50` (`p=0.3394`) | **`92.00 -> 93.76`** (`p=0.3499`) | **`89.94 -> 90.13`** `[90.95 -> 90.60]` (`3-0-7`) | `89.81 -> 89.72` | **`0.9655 -> 0.9672`** `[0.9677 -> 0.9679]` (`5-0-5`) | `0 / 0` | `64.4s -> 40.4s` |
| [SMO B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_asym_vs_SMO_B2W1_archive2) | `dpp_asym` | 10 | `-64` (`+64`) `[3-0-7]` | **`-65`** | `88.50 -> 87.22` (`p=0.5398`) | **`87.72 -> 89.02`** (`p=0.7933`) | **`88.11 -> 88.12`** `[90.65 -> 90.45]` (`4-0-6`) | `88.71 -> 88.03` | `0.9656 -> 0.9649` `[0.9672 -> 0.9666]` (`6-0-4`) | `1 / 2` (`s126`, `s753`) | `64.7s -> 40.0s` |
| [SMO B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_asym_vs_SMO_B2W49_archive2) | `dpp_asym` | 10 | `-16` (`+16`) `[4-0-6]` | `+278` | `88.78 -> 88.46` (`p=0.8527`) | `90.92 -> 85.36` (`p=0.2722`) | `89.85 -> 86.91` `[91.25 -> 89.60]` (`3-0-7`) | `89.81 -> 87.50` | `0.9655 -> 0.9617` `[0.9702 -> 0.9667]` (`5-0-5`) | `0 / 2` (`s178`, `s602`) | `64.9s -> 40.2s` |
| [SMO B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_asym_vs_SMO_B2W9_archive2) | `dpp_asym` | 10 | `-66` (`+66`) `[3-0-7]` | **`-43`** | `85.86 -> 84.54` (`p=0.3060`) | **`95.10 -> 95.96`** (`p=0.4077`) | `90.48 -> 90.25` `[90.80 -> 90.65]` (`4-0-6`) | `90.00 -> 89.59` | `0.9641 -> 0.9626` `[0.9675 -> 0.9674]` (`4-0-6`) | `0 / 0` | `64.5s -> 39.8s` |
| [SMO B3W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_asym_vs_SMO_B3W0_archive2) | `dpp_asym` | 10 | `-54` (`+54`) `[5-0-5]` | `+35` | `86.30 -> 85.22` (`p=0.3931`) | `95.74 -> 95.04` (`p=0.5143`) | `91.02 -> 90.13` `[91.15 -> 90.80]` (`3-1-6`) | `90.58 -> 89.63` | `0.9690 -> 0.9660` (`p=0.0233*`, `0-0-10`) | `0 / 0` | `64.8s -> 40.1s` |
| [SMO B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_dpp_asym_vs_SMO_B7W0_archive2) | `dpp_asym` | 10 | **`+62` (`-62`)** `[5-0-5]` | `+283` | **`87.68 -> 88.92`** (`p=0.6231`) | `87.34 -> 81.68` (`p=0.4842`) | `87.51 -> 85.30` `[89.10 -> 90.60]` (`4-0-6`) | `87.51 -> 86.79` | `0.9598 -> 0.9573` `[0.9609 -> 0.9596]` (`5-0-5`) | `2 / 2` | `65.0s -> 40.3s` |

**Interpretación de `SMO`:**
* **El mejor punto operativo de `MorphPool` en `SMO` sobre `CNN Simple` es `B2W9` (`3×3` sub-regiones) y `B7W0` (`7×7` vecindad local) frente a `dpp_sym`:**
  * En `dpp_sym vs SMO B2W9` (JSON `n=10`), `MorphPool` logra **mejor Accuracy (`90.78 -> 90.97%`, `7/10` victorias)**, **mejor F1 (`90.53 -> 90.68%`)**, **mayor Especificidad (`-27 FP`)**, **`0` colapsos**, y empate exacto en AUC (`0.9688` en media, con mediana superior `0.9705` vs `0.9701`). Incluso al incorporar la semilla extra `590` (`91.70->90.30%`, `+6 TP`, `+20 FP`), `MorphPool` mantiene la ventaja en `Acc` global y `FP`.
  * En `dpp_sym vs SMO B7W0`, `MorphPool` logra **mejor AUC medio (`0.9655 -> 0.9672`)**, mejor `Acc` (`89.94 -> 90.13%`), **`-88 FP`** y **`0` colapsos**.
* **Sensibilidad extrema de la media a una sola semilla colapsada:** En `dpp_sym SMO B2W49`, `MorphPool` ganaba en `6/10` semillas en AUC (`MedAUC 0.9659 -> 0.9699`, `+0.0040`), pero la semilla `284` colapsó (`Sens 87.0 -> 42.6%`, `Spec 96.0 -> 100%`, `-20.2%` Acc) arrastrando el promedio completo de Accuracy (`-1.83%`). Algo análogo ocurre en `dpp_sym SMO B3W0` (semilla `148`: `Spec 89.0 -> 50.2%`), donde **la mediana de Accuracy favorece a `MorphPool` (`90.55% -> 91.05%`, `6-1-3` victorias)** pese a que la media refleja `-1.23%`.
* **Comportamiento sistemático en `dpp_asym SMO B3W0`:** Es la única configuración del repositorio donde `dpp_asym` supera a `MorphPool` en las **`10/10` semillas en AUC (`0.9690 -> 0.9660`, `p = 0.0233*`)** sin un solo colapso, sugiriendo que el ordenamiento por suavidad `SMO` en ventana deslizante `3×3` suaviza localmente los bordes finos que `dpp_asym` explota mediante $(I(p)-\hat{I}(p))_+^{\lambda}$.

---

### 5.2. Descriptor `VAR` (Varianza / Contraste Local — 5 carpetas DPP)

| Experimento | Variante | $N$ | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` | F1 (%) | AUC-ROC `[Med]` (`G-E-P`) | Colapsos (`B/M`) | Tiempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [VAR B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/VAR/simple_dpp_sym_vs_VAR_B2W1_archive2) | `dpp_sym` | 10 | `-54` (`+54`) `[4-1-5]` | **`-55`** | `88.04 -> 86.96` (`p=0.4322`) | **`86.02 -> 87.12`** (`p=0.5398`, `7-0-3`) | **`87.03 -> 87.04`** `[89.90 -> 90.65]` (`6-0-4`) | `87.86 -> 87.71` | **`0.9584 -> 0.9608`** `[0.9625 -> 0.9680]` (`6-0-4`) | `1 / 1` (`s411`) | `64.2s -> 40.2s` |
| [VAR B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/VAR/simple_dpp_sym_vs_VAR_B2W49_archive2) | `dpp_sym` | 10 | `-2` (`+2`) `[4-0-6]` | **`-3`** | `87.46 -> 87.42` (`p=0.9730`) | **`94.06 -> 94.12`** (`p=0.9568`, `6-0-4`) | **`90.76 -> 90.77`** `[90.95 -> 90.85]` (`5-1-4`) | `90.45 -> 90.44` | `0.9683 -> 0.9666` `[0.9679 -> 0.9691]` (`4-0-6`) | **`0 / 0`** | `64.1s -> 39.8s` |
| [VAR B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/VAR/simple_dpp_asym_vs_VAR_B2W1_archive2) | `dpp_asym` | 10 | **`+103` (`-103`)** **`[8-1-1]`** | `+353` | **`87.48 -> 89.54`** (**`p=0.0445*`**) | `93.06 -> 86.00` (`p=0.2441`, `1-1-8`) | `90.27 -> 87.77` `[91.10 -> 91.00]` (`3-1-6`) | `90.07 -> 88.47` | `0.9653 -> 0.9585` `[0.9680 -> 0.9693]` (`6-0-4`) | `0 / 2` (`s931`, `s280`) | `63.7s -> 39.4s` |
| [VAR B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/VAR/simple_dpp_asym_vs_VAR_B2W49_archive2) | `dpp_asym` | 10 | **`+106` (`-106`)** **`[8-0-2]`** | `+325` | **`86.30 -> 88.42`** (`p=0.0869`) | `96.00 -> 89.50` (`p=0.1007`, `2-0-8`) | `91.15 -> 88.96` `[91.45 -> 90.80]` (`3-1-6`) | `90.70 -> 89.15` | `0.9673 -> 0.9665` `[0.9678 -> 0.9693]` (`5-1-4`) | `0 / 1` (`s575`) | `64.2s -> 40.1s` |
| [VAR B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/VAR/simple_dpp_asym_vs_VAR_B2W9_archive2) | `dpp_asym` | 10 | `-54` (`+54`) `[3-0-7]` | **`-18`** | `87.42 -> 86.34` (`p=0.3113`) | **`91.64 -> 92.00`** (`p=0.7398`, `5-1-4`) | `89.53 -> 89.17` `[89.80 -> 89.90]` (`2-2-6`) | `89.30 -> 88.88` | `0.9640 -> 0.9582` (`p=0.0501`, `3-0-7`) | **`0 / 0`** | `64.4s -> 39.9s` |

**Interpretación de `VAR`:**
* **El mayor salto de Sensibilidad / detección de melanoma en todo el bloque DPP:** Al combinar `MorphPool` con ordenamiento por **Varianza (`VAR`)** en partición global (`B2W1`) y fina (`B2W49`) frente a `dpp_asym`, `MorphPool` logra **`+103 TP` (`8/10` victorias, `p = 0.0445*`)** y **`+106 TP` (`8/10` victorias, `p = 0.0869`)**, respectivamente (`+209` casos positivos adicionales detectados entre ambos). La **mediana de AUC** también favorece a `MorphPool` en ambos (`0.9680 -> 0.9693` y `0.9678 -> 0.9693`).
* **¿Por qué cae la media de Especificidad en `VAR B2W1` y `B2W49`?** No se trata de pérdida de capacidad discriminativa real (la mediana de AUC sube), sino de tres desplazamientos agresivos del umbral `0.5` hacia la clase melanoma: semilla `931` en `B2W1` (`Spec 91.6 -> 41.4%`, `+251 FP`), semilla `280` en `B2W1` (`Spec 90.0 -> 68.8%`, `+106 FP`), y semillas `575` (`88.0 -> 55.6%`) y `981` (`95.2 -> 76.2%`) en `B2W49`. Curiosamente, `VAR` ordenado de menor a mayor o mayor a menor en estructuras con textura heterogénea introduce un sesgo positivo en el logit de la capa final cuando trabaja en resolución `112×112`.
* **Equilibrio casi idéntico frente a `dpp_sym`:** En `VAR B2W49 vs dpp_sym` (`0` colapsos en ambos), ambos métodos alcanzan prácticamente el mismo punto exacto (`TP 4373 -> 4371`, `FP 297 -> 294`, `Acc 90.76 -> 90.77%`, `F1 90.45 -> 90.44%`, `MedAUC 0.9679 -> 0.9691`), logrando `MorphPool` todo eso `1.61×` más rápido. En `VAR B2W1 vs dpp_sym`, `MorphPool` lidera en `MedAcc` (`89.90 -> 90.65%`) y `MedAUC` (`0.9625 -> 0.9680`, `6-0-4`).

---

### 5.3. Descriptor `ENT` (Entropía de Shannon — 6 carpetas completas + 1 parcial `HTML_ONLY`)

| Experimento | Variante | $N$ | $\Delta$ TP ($\Delta$ FN) | $\Delta$ FP | Sensibilidad (%) | Especificidad (%) | Accuracy (%) `[Med]` | F1 (%) | AUC-ROC `[Med]` (`G-E-P`) | Colapsos (`B/M`) | Tiempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [ENT B2W1](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_sym_vs_ENT_B2W1_archive2) | `dpp_sym` | 10 | **`+103` (`-103`)** `[5-0-5]` | **`-3`** | **`83.22 -> 85.28`** (`p=0.6073`) | **`92.32 -> 92.38`** (`p=0.9854`) | **`87.77 -> 88.83`** `[90.25 -> 90.65]` (`3-2-5`) | **`87.01 -> 88.46`** | `0.9632 -> 0.9594` `[0.9663 -> 0.9682]` (`4-0-6`) | **`2 / 0`** (`s754`, `s185` DPP) | `62.2s -> 39.2s` |
| [ENT B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_sym_vs_ENT_B2W49_archive2) | `dpp_sym` | 10 | `-99` (`+99`) `[4-0-6]` | **`-332`** | `88.10 -> 86.12` (`p=0.1344`) | **`85.60 -> 92.24`** (`p=0.2924`) | **`86.85 -> 89.18`** `[90.90 -> 90.40]` (`4-0-6`) | **`87.98 -> 88.89`** | **`0.9598 -> 0.9650`** `[0.9682 -> 0.9686]` (`5-0-5`) | `1 / 1` (`s684`) | `61.9s -> 38.8s` |
| [ENT B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_sym_vs_ENT_B2W9_archive2) | `dpp_sym` | 10 | `-30` (`+30`) `[4-0-6]` | `+229` | `88.60 -> 88.00` (`p=0.7213`) | `88.22 -> 83.64` (`p=0.4732`) | `88.41 -> 85.82` `[91.30 -> 89.55]` (`1-0-9`) | `88.73 -> 86.79` | `0.9580 -> 0.9536` `[0.9665 -> 0.9635]` (`2-0-8`) | `1 / 2` | `62.0s -> 38.7s` |
| [ENT B7W0](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_sym_vs_ENT_B7W0_archive2) | `dpp_sym` | 10 | **`+44` (`-44`)** `[5-0-5]` | **`-175`** | **`89.34 -> 90.22`** (`p=0.5155`) | **`80.92 -> 84.42`** (`p=0.3438`) | **`85.13 -> 87.32`** `[88.50 -> 90.70]` (**`7-0-3`**) | **`86.39 -> 88.15`** | **`0.9590 -> 0.9608`** `[0.9640 -> 0.9625]` (`5-0-5`) | `2 / 2` | `62.0s -> 38.8s` |
| [ENT B2W49](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_asym_vs_ENT_B2W49_archive2) | `dpp_asym` | 10 | `-100` (`+100`) `[3-1-6]` | `+16` | `84.86 -> 82.86` (`p=0.5975`) | `94.44 -> 94.12` (`p=0.8809`) | `89.65 -> 88.49` `[91.45 -> 89.85]` (`1-0-9`) | `88.90 -> 87.35` | `0.9640 -> 0.9609` `[0.9692 -> 0.9625]` (`2-0-8`) | `1 / 1` | `62.5s -> 38.7s` |
| [ENT B2W9](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_asym_vs_ENT_B2W9_archive2) | `dpp_asym` | 10 | `-56` (`+56`) `[6-0-4]` | `+18` | `87.64 -> 86.52` (`p=0.3350`) | `94.58 -> 94.22` (`p=0.8254`) | `91.11 -> 90.37` `[91.05 -> 90.75]` (`3-1-6`) | `90.79 -> 89.98` | `0.9664 -> 0.9623` `[0.9671 -> 0.9650]` (`3-0-7`) | **`0 / 0`** | `62.5s -> 38.7s` |
| [ENT B7W0 *(HTML_ONLY)*](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/ENT/simple_dpp_asym_vs_ENT_B7W0_archive2) | `dpp_asym` | **4** | `-55` (`+55`) `[0-1-3]` | **`-84`** | `87.25 -> 84.50` (`p=0.0628`) | **`91.55 -> 95.75`** (`p=0.0761`, `3-0-1`) | **`89.40 -> 90.12`** `[89.35 -> 90.55]` (`3-0-1`) | **`89.11 -> 89.48`** | **`0.9624 -> 0.9658`** (`p=0.0510`, **`4-0-0`**) | **`0 / 0`** | `62.8s -> 39.3s` |

#### Desglose del experimento parcial `HTML_ONLY` (`dpp_asym vs ENT B7W0`, `n = 4`)

| Semilla | AUC (`dpp_asym -> Morph`) | Accuracy (`dpp_asym -> Morph`) | Sensibilidad (`TP -> TP`) | Especificidad (`FP -> FP`) | Loss (`dpp_asym -> Morph`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `115` | `0.9644 -> 0.9665` (`+0.0021`) | `88.20% -> 88.10%` (`-0.10%`) | `76.80% -> 76.80%` (`384 -> 384`) | `99.60% -> 99.40%` (`2 -> 3`) | `0.1901 -> 0.1888` |
| `732` | `0.9606 -> 0.9625` (`+0.0019`) | `91.00% -> 91.30%` (`+0.30%`) | `90.20% -> 86.40%` (`451 -> 432`) | `91.80% -> 96.20%` (`41 -> 19`) | `0.1873 -> 0.1916` |
| `904` | `0.9572 -> 0.9637` (`+0.0065`) | `87.90% -> 90.00%` (`+2.10%`) | `91.60% -> 88.60%` (`458 -> 443`) | `84.20% -> 91.40%` (`79 -> 43`) | `0.1908 -> 0.1956` |
| `996` | `0.9675 -> 0.9705` (`+0.0030`) | `90.50% -> 91.10%` (`+0.60%`) | `90.40% -> 86.20%` (`452 -> 431`) | `90.60% -> 96.00%` (`47 -> 20`) | `0.1909 -> 0.1940` |

**Interpretación de `ENT`:**
* **Único descriptor que gana en `Accuracy` y `Especificidad` agregadas en `CNN Simple` (`N=64`):** `ENT` reduce `331` falsos positivos (`+1.03% Spec`), eleva `Acc` de `88.23% -> 88.45%` y empata `F1` (`88.35%`).
* **Frente a `dpp_sym`, `ENT` domina en 3 de 4 configuraciones:**
  * En **`B2W1`**: `MorphPool` obtiene `+103 TP`, `Acc +1.06%`, `F1 +1.45%`, `MedAUC +0.0019` y **elimina los 2 colapsos de `dpp_sym`** (`s754` salta de `76.7 -> 91.1%`, `+14.4%`; `s185` salta de `76.6 -> 86.0%`, `+9.4%`).
  * En **`B7W0`**: `MorphPool` vence en **las 5 métricas** (`+44 TP`, `-175 FP`, `Acc 85.13 -> 87.32%`, `7/10` victorias, `MedAcc +2.20%`, `F1 +1.76%`, `AUC +0.0018`).
  * En **`B2W49`**: `MorphPool` sube `Acc` en `+2.33%` y `AUC` en `+0.0052` (impulsado por el rescate en `s684`: `Acc 53.7 -> 81.3%`, `Spec 9.2 -> 67.8%`).
  * La excepción es `ENT B2W9 vs dpp_sym`, donde `MorphPool` pierde `9/10` semillas en Accuracy por dos colapsos propios (`s603` con `Spec 24.2%` y `s399` con `Spec 68.4%`).
* **Consistencia de `ENT B7W0` frente a `dpp_asym` (aunque parcial `n=4`):** Es la única corrida contra `dpp_asym` donde `MorphPool` gana `4/4` en AUC (`p = 0.0510`) y recorta el `50%` de los falsos positivos (`169 -> 85`). Se recomienda completar las `6` semillas faltantes y regenerar su JSON.

---

## 6. Experimento Residual Fuera de DPP en `dpp/simple/`: `MixedPool2d` (`SMO B2W9`)

Tras reubicar las carpetas `resnet18_mixed_*` desde `dpp/resnet/` hacia `maxblur/resnet/` (ver análisis consolidado en [analisis_resultados_mixed_gated_tree_vs_morphpool.md](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/presentaciones/analisis_resultados_mixed_gated_tree_vs_morphpool.md)), el único experimento no-DPP que permanece dentro de `dpp/` es la copia duplicada en `CNN Simple` ([simple_mixed_vs_SMO_B2W9_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_mixed_vs_SMO_B2W9_archive2), idéntica a la de `mixed_gated_tree/simple/SMO/`):

### 6.1. `CNN Simple`: [simple_mixed_vs_SMO_B2W9_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_mixed_vs_SMO_B2W9_archive2) (`SMO B2W9`, `n = 10`, idéntico al de `mixed_gated_tree/`)

| Métrica | MixedPool2d (`Baseline`) | MorphPool (`SMO B2W9`) | Diferencia / `W-T-L` | `p-valor` / Mediana |
| :--- | :---: | :---: | :---: | :---: |
| **TP / FN / FP / TN** | `4398` / `602` / `344` / `4656` | `4286` / `714` / `418` / `4582` | `-112 TP`, `+74 FP` | TP W-T-L: `3-1-6` |
| **Sensibilidad** | `87.96 ± 3.12%` | `85.72 ± 7.09%` | `-2.24%` | `p = 0.2041` |
| **Especificidad** | `93.12 ± 5.20%` | `91.64 ± 13.29%` | `-1.48%` (`6-1-3`) | `p = 0.6843` |
| **Accuracy** | `90.54 ± 1.35%` | `88.68 ± 5.08%` | `-1.86%` (`3-1-6`) | `p = 0.2377` \| **Med: `90.75 -> 90.85%`** |
| **F1-Score** | `90.31%` | `88.48%` | `-1.83%` | `p = 0.1624` |
| **AUC-ROC** | `0.9667 ± 0.0040` | `0.9657 ± 0.0083` | `-0.0010` (`5-0-5`) | `p = 0.6229` \| **Med: `0.9671 -> 0.9686`** |
| **BCE Loss / Tiempo** | `0.1931` / `48.03 s` | `0.1936` / `40.27 s` | `+0.0005` / **`1.19×` más rápido** | — |

**Lectura crítica:** Al igual que en el resto de `CNN Simple`, las **`8` semillas limpias** de este experimento empatan o benefician ligeramente a `MorphPool` (`MedAcc 90.75 -> 90.85%`, `MedAUC 0.9671 -> 0.9686`, `Spec 6-1-3`), pero **exactamente `2` semillas colapsadas** explican todo el déficit promedio: semilla `759` (`Acc 88.8 -> 75.4%`, `Spec 86.4 -> 54.8%`) y semilla `150` (`Acc 90.5 -> 84.7%`, `Sens 82.0 -> 69.6%`). Se recomienda mover esta carpeta a su propio directorio fuera de `dpp/`.

---

## 7. Diagnóstico de Colapsos de Semilla, Desplazamiento de Umbral y Mediana

Un análisis superficial basado únicamente en promedios oculta la principal patología de entrenamiento de `CNN Simple` (`112×112`):

### 7.1. Frecuencia de colapsos (`Sens < 70%` o `Spec < 70%`) en los `200` experimentos JSON de `CNN Simple`
* **DPP (`dpp_sym + dpp_asym`):** `12` colapsos de `200` corridas (**`6.0%`**; `8/100` en `dpp_sym`, `4/100` en `dpp_asym`; `4/90` en `SMO`, `1/50` en `VAR`, `7/60` en `ENT`).
* **MorphPool:** `18` colapsos de `200` corridas (**`9.0%`**; `8/100` en `dpp_sym`, `10/100` en `dpp_asym`; `8/90` en `SMO`, `4/50` en `VAR`, `6/60` en `ENT`).
* **ResNet-18:** **`0` colapsos de `10`** en ambos métodos (**`0.0%`**).

### 7.2. Evidencia de que son colapsos de calibración (`p = 0.5`), no pérdida de discriminación
Al observar los casos más extremos (`|\Delta Acc| \ge 5%` o `< 70%`), la caída de Accuracy casi siempre conserva un **AUC > 0.92–0.96**:
* **Rescates espectaculares de `MorphPool` cuando DPP colapsa:**
  * `dpp_sym ENT B2W49 s684`: DPP `Spec = 9.2%` (`Acc 53.7%`, `AUC 0.8843`) $\rightarrow$ MorphPool `Spec = 67.8%` (`Acc 81.3%`, **`+27.6%`**, `AUC 0.9487`).
  * `dpp_asym SMO B2W1 s126`: DPP `Spec = 30.2%` (`Acc 64.2%`) $\rightarrow$ MorphPool `Spec = 66.6%` (`Acc 81.1%`, **`+16.9%`**).
  * `dpp_sym ENT B2W1 s754`: DPP `Sens = 54.0%` (`Acc 76.7%`) $\rightarrow$ MorphPool `Sens = 88.8%` (`Acc 91.1%`, **`+14.4%`**, `AUC +0.0326`).
  * `dpp_sym ENT B2W9 s383`: DPP `Spec = 54.8%` (`Acc 75.9%`) $\rightarrow$ MorphPool `Spec = 80.4%` (`Acc 87.0%`, **`+11.1%`**).
  * `dpp_asym SMO B7W0 s888`: DPP `Spec = 62.8%` (`Acc 79.1%`) $\rightarrow$ MorphPool `Spec = 90.4%` (`Acc 90.4%`, **`+11.3%`**) y `s259`: DPP `Sens = 64.0%` $\rightarrow$ MorphPool `Sens = 84.4%` (`Acc +9.8%`).
* **Colapsos propios de `MorphPool` con DPP sano:**
  * `dpp_asym SMO B7W0 s481`: `Acc 88.8 -> 62.6%` (`-26.2%`, `Spec 86.0 -> 28.4%`, aunque `Sens 96.8%` y `AUC 0.9256`).
  * `dpp_asym VAR B2W1 s931`: `Acc 89.2 -> 66.3%` (`-22.9%`, `Spec 91.6 -> 41.4%`, único caso con caída fuerte de AUC `0.9389 -> 0.8653`).
  * `dpp_sym SMO B2W49 s284`: `Acc 91.5 -> 71.3%` (`-20.2%`, `Sens 87.0 -> 42.6%`, `Spec 100.0%`, `AUC 0.9380`).
  * `dpp_sym SMO B3W0 s148`: `Acc 90.5 -> 70.7%` (`-19.8%`, `Spec 89.0 -> 50.2%`).
  * `dpp_sym ENT B2W9 s603`: `Acc 78.4 -> 59.3%` (`-19.1%`, `Spec 71.8 -> 24.2%`).
  * `dpp_asym SMO B7W0 s553`: `Acc 84.0 -> 66.0%` (`-18.0%`, `Spec 72.0 -> 34.0%`, `Sens 98.0%`, **`AUC 0.9451`**).

### 7.3. Comparación por Mediana y por Subconjunto Limpio (`Sens >= 70%` y `Spec >= 70%` en ambos)

| Subgrupo (`CNN Simple` JSON) | `N` Total $\rightarrow$ Limpio | Mediana Acc (`DPP -> Morph`) | Mediana AUC (`DPP -> Morph`) | Media Acc Limpio (`G-E-P`) | Media AUC Limpio (`G-E-P`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Simple DPP ALL** | `200 -> 174` | `90.90% -> 90.65%` (`-0.25%`) | `0.9675 -> 0.9673` (`-0.0002`) | `90.45% -> 90.19%` (`66-10-98`) | `0.9665 -> 0.9651` (`75-0-99`) |
| **Simple `dpp_sym`** | `100 -> 87` | **`90.70% -> 90.70%` (`0.00%`)** | **`0.9668 -> 0.9676` (`+0.0008`)** | **`90.29% -> 90.29%` (`40-4-43`)** | `0.9665 -> 0.9657` (`40-0-47`) |
| **Simple `dpp_asym`** | `100 -> 87` | `91.00% -> 90.60%` (`-0.40%`) | `0.9679 -> 0.9665` (`-0.0014`) | `90.62% -> 90.10%` (`26-6-55`) | `0.9665 -> 0.9645` (`35-0-52`) |
| **Simple `SMO`** | `90 -> 79` | `90.85% -> 90.70%` (`-0.15%`) | `0.9676 -> 0.9674` (`-0.0002`) | `90.38% -> 90.24%` (`35-2-42`) | `0.9662 -> 0.9661` (`38-0-41`) |
| **Simple `VAR`** | `50 -> 46` | `90.90% -> 90.80%` (`-0.10%`) | **`0.9676 -> 0.9684` (`+0.0008`)** | `90.41% -> 90.30%` (`19-5-22`) | `0.9665 -> 0.9651` (`23-0-23`) |
| **Simple `ENT`** | `60 -> 49` | `90.95% -> 90.50%` (`-0.45%`) | `0.9671 -> 0.9658` (`-0.0013`) | `90.61% -> 90.02%` (`12-3-34`) | `0.9671 -> 0.9634` (`14-0-35`) |

> **Lectura clave de esta tabla:** En `dpp_sym` (`100` corridas), **tanto la mediana global (`90.70% = 90.70%`) como la media limpia (`90.29% = 90.29%`) dan un empate exacto al centésimo**, mientras que la **mediana global de AUC favorece a `MorphPool` (`+0.0008`)** y la Especificidad limpia mejora en **`+0.80%`** (`93.44% -> 94.24%`). En `ENT`, al contrario, la ventaja media de `MorphPool` (`+0.22%` Acc) proviene de rescatar las `7` semillas donde `dpp_sym` colapsó gravemente, mientras que en las `49` corridas limpias `dpp_asym/sym` rinden `+0.60%` mejor.

---

## 8. Interpretación Teórica, Matemática y Computacional

### 8.1. ¿Por qué `dpp_asym` supera a `dpp_sym` como competidor en `CNN Simple`?
En `Lite-DPP` ([morph_pool_layer.py](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/morph_pool_layer.py)), los pesos adaptativos por píxel $p$ y canal $c$ se calculan como:
* **`dpp_sym`:** $W_c(p) = \alpha_c + \left((I_c(p) - \hat{I}_c(p))^2 + \varepsilon^2\right)^{\lambda_c / 2}$ (trata por igual desviaciones oscuras y claras respecto al fondo local suavizado $\hat{I}$).
* **`dpp_asym`:** $W_c(p) = \alpha_c + \left(\operatorname{ReLU}(I_c(p) - \hat{I}_c(p))^2 + \varepsilon^2\right)^{\lambda_c / 2}$ (penaliza las regiones por debajo de la media local y realza exclusivamente picos positivos de activación).

Después de la primera convolución + `ReLU` de `CNN Simple`, las características relevantes de textura/borde aparecen como activaciones positivas esparcidas. `dpp_asym` actúa en la práctica como un **`MaxPool` suave calibrado por canal** mediante $(\alpha_c, \lambda_c)$ aprendibles durante backpropagation, mientras que **`MorphPool` en `pool_scope=first` opera sin parámetros aprendibles sobre un ordenamiento total RGB determinista**. En una red de apenas 2 bloques convolucionales (`CNN Simple`), contar con `α_c, λ_c` aprendibles extra compensa la escasa capacidad representacional de la red. En cambio, en **`ResNet-18`**, donde la capacidad profunda sobra para aprender invariancias en `layer1..layer4`, la preservación exacta de color/morfología de `MorphPool` sin ruido de optimización vuelve a imponerse (`8/10` victorias en AUC y Especificidad).

### 8.2. Diferencia sistemática en BCE Loss (`0.190 -> 0.193`)
En las `20` configuraciones JSON de `CNN Simple`, `MorphPool` presenta consistentemente una pérdida de prueba (`BCE Loss`) ligeramente mayor (`~0.1905` en DPP vs. `~0.1932` en MorphPool, diferencia de `+0.002` a `+0.003`; y en `ResNet-18` de `0.0053 -> 0.0057`). Esto indica que los logits producidos tras el pooling morfológico discreto son levemente menos confiados (menor calibración de temperatura) incluso cuando el ranking AUC-ROC de `MorphPool` empata o gana (`MedAUC` superior en `ResNet-18`, `dpp_sym`, `VAR`, `SMO B2W9`). Es precisamente esa ligera diferencia en la distribución de logits la que explica por qué un desplazamiento pequeño puede cruzar el umbral duro `p = 0.5` en `CNN Simple`.

### 8.3. Eficiencia computacional observada en GPU Tesla T4
* **`CNN Simple` (`N=204`):** `63.58 s` (DPP) vs. **`39.57 s`** (MorphPool) $\rightarrow$ **`1.61×` de aceleración** (`37.8%` menos tiempo de GPU). Tiempo total acumulado en las `204` corridas pareadas: **`3.60 h` en DPP vs. `2.24 h` en MorphPool**.
* **`ResNet-18` (`N=10`):** `282.13 s` (DPP) vs. **`95.97 s`** (MorphPool) $\rightarrow$ **`2.94×` de aceleración** (`66%` menos tiempo de cómputo).
* **Total de la batería DPP medida (`214` semillas):** **`4.39 horas` de cómputo para DPP vs. `2.51 horas` para MorphPool** (`1.75×` speedup global), debido a que `AdaptiveMorphPooling2d` elimina el grafo de backpropagation de pooling y reutiliza índices precomputados por imagen.

---

## 9. Conclusiones para la Tesis y Pasos Recomendados

1. **Alineación con el comportamiento SOTA previo:** Los resultados frente a `Detail-Preserving Pooling` confirman el patrón arquitectónico central de la tesis: en redes superficiales (`CNN Simple`, `112×112`), operadores parametrizados con pesos por píxel/canal aprendibles como `dpp_asym` aprovechan esos grados de libertad extra para compensar la falta de profundidad, generando alta varianza por semilla en ambos bandos. Al escalar a un backbone moderno (`ResNet-18`, `224×224`), `MorphPool` **no solo recupera la ventaja sino que vence en TP, FP, Sensibilidad, Especificidad, Accuracy, F1 y AUC-ROC**, siendo además **`2.94×` más rápido** y libre de parámetros extra.
2. **Selección de descriptor según objetivo clínico:**
   * **`SMO B2W9` (`CNN Simple` y `ResNet-18`):** mejor equilibrio general (`Acc +0.19%` / `7/10` en `dpp_sym`, y victoria global en `ResNet-18 B2W1`).
   * **`VAR B2W1 / B2W49`:** mayor potencia de cribado / detección de melanomas (`+103 TP` con `p = 0.0445*` y `+106 TP` frente a `dpp_asym`), requiriendo ajuste de umbral de decisión o uso en backbone profundo para contener falsos positivos.
   * **`ENT B7W0 / B2W49`:** mejor regulador de Especificidad y rescate de colapsos extremos (`-331 FP` agregados, `4/4` en AUC en `ENT B7W0 asym`).
3. **Acciones inmediatas recomendadas sobre el repositorio y experimentos faltantes:**
   * **Higiene del directorio:** Con `dpp/resnet/` ya depurado, queda por eliminar la copia duplicada [simple_mixed_vs_SMO_B2W9_archive2](file:///c:/Users/Christian%20Yegros/Desktop/FP/TESIS/21-10/experimentos_SOTA/reportes%20agregado/dpp/simple/SMO/simple_mixed_vs_SMO_B2W9_archive2) dentro de `dpp/simple/SMO/` (ya existente en `mixed_gated_tree/simple/SMO/`), revisar el JSON de `dpp_sym SMO B2W9` (decidir si regenerar incluyendo semilla `590`) y completar las `6` semillas restantes de `dpp_asym ENT B7W0`.
   * **Prioridad #1 de nuevos experimentos (mayor retorno científico para la tesis):** Ejecutar **`ResNet-18` con `dpp_sym` y `dpp_asym` sobre `SMO B2W9`, `VAR B2W9/B2W49` y `ENT B7W0`**, ya que actualmente `ResNet-18` solo cuenta con `1` configuración **propiamente DPP** (`SMO B2W1` vs `dpp_sym`), además de **`VGG-16`** si el tiempo lo permite.
   * **Análisis complementario:** Evaluar el efecto de calibración de umbral (p. ej. índice de Youden sobre validación) para cuantificar cuánto del deterioro aparente en `VAR B2W1/B2W49` y `SMO B2W49` desaparece al eliminar el sesgo del umbral fijo `0.5`.
