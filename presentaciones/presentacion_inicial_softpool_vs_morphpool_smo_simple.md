# Presentación Inicial y Hallazgos: SoftPool (ICCV 2021) vs. Adaptive MorphPool RGB

> **Estado del documento:** Corte completo de **SoftPool vs. Adaptive MorphPool RGB (`SMO`, `VAR`, `MEAN`, `MIN`, `ENT`)** — **567 corridas pareadas** analizadas en `CNN Simple`, `ResNet-18` y `VGG-16`.  
> Listo para servir de base a la presentación definitiva (y para contrastar posteriormente con `MaxBlurPool`, `MixedPool`, `GatedPool` y `TreePool`).

---

## Parte I — Presentación Breve del Experimento (Explicación Simple)

### 1. ¿Qué estamos comparando?
Evaluamos si nuestra propuesta de reducción espacial (**Adaptive MorphPool RGB**) supera a un método de referencia del Estado del Arte (**SoftPool**, Stergiou et al., *ICCV 2021*) en la detección binaria de **melanoma vs. lesión benigna** sobre imágenes dermatoscópicas (datasets ISIC).

### 2. La diferencia fundamental entre ambos métodos
* **SoftPool (`SoftPool2d`):**
  * Trabaja **canal por canal** (R, G y B por separado).
  * En cada ventana $2\times 2$, calcula un **promedio ponderado exponencial** (tipo *softmax* local).
  * *Consecuencia:* al mezclar intensidades de los 4 píxeles, **interpola** y puede crear colores RGB que no existían en la imagen original.
* **MorphPool (`AdaptiveMorphPooling2d`):**
  * Trabaja de forma **vectorial** sobre los 3 canales RGB en conjunto.
  * Calcula un descriptor estadístico $\phi$ sobre un dominio $\mathcal{D}_m$ (vecindad local `W0` o sub-regiones `W1..W49`), pondera los canales ($\psi$) y selecciona **intacto el píxel ganador** de la ventana $2\times 2$:
    * **`SMO` (Suavidad Relativa):** $\phi_{\text{SMO}} = 1 - \frac{1}{1 + \sigma^2} = \frac{\sigma^2}{1 + \sigma^2} \in [0, 1)$. Comprime varianzas altas.
    * **`VAR` (Varianza Poblacional):** $\phi_{\text{VAR}} = \sigma^2 \in [0, +\infty)$ (`torch.var(..., unbiased=False)`). Mide directamente la dispersión sin compresión no lineal y es invariante al centrado de media (clave en entradas normalizadas con ImageNet como `ResNet-18`).
    * **`MEAN` (Media Aritmética):** $\phi_{\text{MEAN}} = \mu = \frac{1}{|\mathcal{D}_m|}\sum x_i$ (`torch.mean`). Pondera por intensidad media de canal; en entradas normalizadas con ImageNet (centradas en $0$ y con valores negativos), `train_eval.py` advierte que cuando $\sum \phi_c \le 10^{-8}$ hace *fallback* a pesos uniformes $1/3$.
    * **`MIN` (Mínimo):** $\phi_{\text{MIN}} = \min_{x \in \mathcal{D}_m} x$ (`torch.min`). Al evaluarse sobre entradas normalizadas ImageNet (`ResNet-18`), los mínimos regionales son casi siempre negativos ($\sum \phi_c \le 10^{-8}$), activando mayoritariamente el respaldo uniforme $\psi = [1/3, 1/3, 1/3]$ (ordenamiento por luminancia RGB sin colores falsos).
    * **`ENT` (Entropía de Shannon 0–255):** $\phi_{\text{ENT}} = -\sum_{i=0}^{255} p(i)\log_2 p(i)$ (`_compute_entropy`). Restituye automáticamente la escala $[0,1]$ si el tensor viene normalizado con ImageNet (`_quantize_255`), cuantiza a 8 bits y mide la complejidad/riqueza informativa real de cada canal en $\mathcal{D}_m$ (usando sub-regiones `W9`, `W25`, `W49` para evitar saturación del histograma).
  * *Consecuencia:* **0% de colores falsos**; preserva la cromaticidad real de la lesión dermatoscópica.

### 3. ¿Cómo se implementó la comparación justa (Diseño A/B)?
Para aislar exclusivamente el impacto del operador de pooling (*ceteris paribus*):
1. **Mismo punto de aplicación:** El pooling experimental se ubica **únicamente en la capa de entrada RGB** (reducción $2\times 2$, stride $2$), tanto en `CNNClassifier` (`simple`, $112\times 112$, `lr=1e-3`) como en `PretrainedWithPool` ($224\times 224$ normalizado ImageNet, `lr=1e-4`): en `resnet18` (`conv1..layer2` congelados y `layer3..layer4` + clasificador entrenables) y en `vgg16` (`bb.features[:17]` congeladas —incluyendo 3 `MaxPool2d` internos— y `bb.features[17:]` + clasificador entrenables). Las capas de `MaxPool2d` internas permanecen idénticas en ambos brazos.
2. **Cero parámetros entrenables en el pooling:** Tanto `SoftPool2d` como `AdaptiveMorphPooling2d` se precalculan **una sola vez en precisión exacta `FP32`** al inicio de cada experimento (junto a la etapa congelada en `ResNet-18`).
3. **Condiciones idénticas por semilla:** Cada par SoftPool vs. MorphPool se entrena durante **50 épocas** con la **misma semilla**, idéntica inicialización de pesos, el mismo orden de mini-lotes (`torch.randperm` en CPU), optimizador `AdamW`, pérdida `BCEWithLogitsLoss` y `batch_size`.
4. **Validación estadística:** Se ejecutan múltiples semillas independientes (10 semillas por experimento en los conjuntos completos) y se aplica un ***paired Student's t-test*** ($\alpha = 0.05$) sobre `AUC-ROC`, `Accuracy`, `Sensibilidad` y `Especificidad`.

```
Imagen RGB (112×112 o 224×224)
   ├── Brazo Baseline:  SoftPool2d (2×2, s=2)         ──┐
   └── Brazo Propuesto: MorphPool SMO/VAR (2×2, s=2)  ──┼──► CNNClassifier / ResNet-18 / VGG-16 (mismo backbone y MaxPool internos)
                                                        │    (Mismos pesos iniciales, lotes y 50 épocas)
                                                        ▼
                                       Métricas Test + Matriz Confusión (TP, FN, FP, TN) + t-test
```

### 4. Foco clínico de la evaluación
En el diagnóstico de melanoma, el error más grave es el **Falso Negativo (FN)** (un melanoma clasificado como benigno). Por ello, además del `AUC-ROC` y la `Accuracy`, evaluamos prioritariamente:
* **Incremento de Verdaderos Positivos (TP) y reducción de Falsos Negativos (FN)** (Sensibilidad).
* Equilibrio con la **Especificidad** para evitar colapsos hacia falsas alarmas masivas (FP).

---

## Parte II — Hallazgos Detallados: `softpool_SMO / simple`

Fuente analizada: `experimentos_SOTA/Finale/softpool_SMO/simple/`

### 1. Auditoría de carpetas y completitud
Se inspeccionaron las **15 carpetas** del directorio:
* **13 carpetas completas:** 10 semillas + reporte agregado HTML + respaldo `.json` (`130` corridas).
* **1 carpeta parcial sin agregado:** `simple_soft_vs_SMO_B2W9_archive2` contiene **5 reportes HTML individuales** (`seeds 60, 181, 270, 681, 690`), pero **no tiene `.json` ni HTML agregado**.
* **1 carpeta vacía:** `simple_soft_vs_SMO_B2W4_archive` (`0` archivos).
* **Total analizado:** **14 experimentos con datos**, equivalentes a **135 corridas pareadas** (SoftPool vs. MorphPool).

---

### 2. Tabla comparativa por experimento (TP, FN, FP, Sensibilidad, Especificidad, Accuracy y AUC-ROC)

> **Convención:** `Δ` = `MorphPool - SoftPool`. En clínica, **$\Delta$TP > 0** y **$\Delta$FN < 0** indican mejora en detección de melanoma.  
> Victorias por semilla en TP/FN se expresan como `Ganadas-Empates-Perdidas` (`G-E-P`).

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive`** | 10 | 2555 → 2343 (**-212 / +212**) | 796 → 711 (-85) | 3-0-7 | 85.17% → 78.10% | 77.89% → 80.25% | 81.20% → 79.27% | 0.9269 → 0.9205 [0.090] |
| **`B2W9` / `archive`** | 10 | 2524 → 2534 (**+10 / -10**) | 893 → 750 (-143) | **6-0-4** | 84.13% → **84.47%** | 75.19% → **79.17%** | 79.26% → **81.58%** | 0.9146 → **0.9293** [0.285] |
| **`B2W25` / `archive`** | 10 | 2604 → 2589 (**-15 / +15**) | 860 → 953 (+93) | 4-1-5 | 86.80% → 86.30% | 76.11% → 73.53% | 80.97% → 79.33% | 0.9272 → 0.9223 [0.429] |
| **`B2W49` / `archive`** | 10 | 2456 → 2505 (**+49 / -49**) | 613 → 768 (+155) | **6-1-3** | 81.87% → **83.50%** | 82.97% → 78.67% | 82.47% → 80.86% | 0.9334 → 0.9218 [**0.003** ⚠️] |
| **`B3W0` / `archive`** | 10 | 2653 → 2531 (**-122 / +122**) | 796 → 747 (-49) | 3-1-6 | 88.43% → 84.37% | 77.89% → 79.25% | 82.68% → 81.58% | 0.9323 → 0.9228 [**0.009** ⚠️] |
| **`B5W0` / `archive`** | 10 | 2584 → 2525 (**-59 / +59**) | 962 → 822 (-140) | 3-0-7 | 86.13% → 84.17% | 73.28% → **77.17%** | 79.12% → **80.35%** | 0.9146 → **0.9204** [0.712] |
| **`B7W0` / `archive`** | 10 | 2640 → 2551 (**-89 / +89**) | 932 → 1008 (+76) | 5-0-5 | 88.00% → 85.03% | 74.11% → 72.00% | 80.42% → 77.92% | 0.9166 → 0.9049 [0.191] |
| **`B2W1` / `archive_2k`** | 10 | 2366 → 2191 (**-175 / +175**) | 801 → 627 (-174) | 3-2-5 | 78.87% → 73.03% | 73.30% → **79.10%** | 76.08% → 76.07% | 0.9357 → **0.9384** [0.439] |
| **`B2W1` / `archive_2k_2`** | 10 | 2040 → 2003 (**-37 / +37**) | 313 → 357 (+44) | **6-0-4** | 68.00% → 66.77% | 89.57% → 88.10% | 78.78% → 77.43% | 0.9347 → **0.9368** [0.546] |
| **`B2W1` / `archive11k_1`** | 10 | 5554 → 5539 (**-15 / +15**) | 1242 → 755 (**-487**) | 3-0-7 | 79.34% → 79.13% | 82.26% → **89.21%** | 80.80% → **84.17%** | 0.9540 → **0.9544** [0.942] |
| **`B2W1` / `archive11k_2`** | 10 | 4704 → 4960 (**+256 / -256**) | 320 → 297 (-23) | **6-0-4** | 67.20% → **70.86%** | 95.43% → **95.76%** | 81.31% → **83.31%** | 0.9522 → **0.9548** [0.315] |
| **`B2W1` / `archive2`** | 10 | 4294 → 4210 (**-84 / +84**) | 533 → 282 (**-251**) | 3-0-7 | 85.88% → 84.20% | 89.34% → **94.36%** | 87.61% → **89.28%** | 0.9589 → **0.9618** [0.686] |
| **`B2W9` / `archive2`** *(sin agregado)* | 5 | 2162 → 2062 (**-100 / +100**) | 109 → 42 (-67) | 1-0-4 | 86.48% → 82.48% | 95.64% → **98.32%** | 91.06% → 90.40% | 0.9685 → 0.9670 [0.434] |
| **`B2W49` / `archive2`** | 10 | 4459 → 4438 (**-21 / +21**) | 433 → 450 (+17) | 4-0-6 | 89.18% → 88.76% | 91.34% → 91.00% | 90.26% → 89.88% | 0.9658 → **0.9675** [0.079] |

*(⚠️ En `B2W49 / archive` y `B3W0 / archive`, la caída de AUC-ROC de MorphPool resulta estadísticamente significativa con $\alpha = 0.05$; en el resto de métricas y experimentos las diferencias no son estadísticamente significativas.)*

---

### 3. Análisis por bloques y comportamiento semilla a semilla

#### A. Efecto de la partición de dominio en `archive` (2,637 train / 660 test)
* **`B2W9` (3×3 sub-regiones)** es el **único dominio** sobre `archive` donde MorphPool mejora simultáneamente las 4 métricas (`+10` TP / `-10` FN, `-143` FP, Spec `+3.97%`, Acc `+2.32%`, AUC `+0.0146`) y gana en **6/10** semillas en detección de melanoma.
* **`B2W49` (7×7 sub-regiones)** logra reducir los falsos negativos en suma (`+49` TP / `-49` FN, ganando 6/10 semillas), pero a costa de `+155` FP y una caída significativa en AUC (`-0.0116`, $p = 0.0032$).
* **Vecindades locales (`B3W0`, `B5W0`, `B7W0`) y global (`B2W1`):** en el dataset pequeño `archive`, MorphPool acumula menos TP que SoftPool (`-59` a `-212` TP). En `B3W0`, además, la caída de AUC es significativa ($p = 0.0091$).

#### B. Efecto del tamaño del dataset (`B2W1` entre `2k`, `archive`, `11k` y `archive2`)
* **Datasets pequeños (`archive`, `archive_2k`, `archive_2k_2`):** Alta variabilidad entre semillas. Destaca **`archive_2k_2`**, donde MorphPool gana en **6/10 semillas** en TP/FN (p. ej. semilla `134`: `+97` TP), aunque dos semillas adversas (`290`: `-102` TP; `329`: `-66` TP) inclinan el total a `-37` TP.
* **Datasets grandes (`archive11k_1`, `archive11k_2`, `archive2` — 9,605 imágenes de entrenamiento):** MorphPool iguala o supera ligeramente el AUC medio de SoftPool en todos los casos con `B2W1` y `B2W49`:
  * **`B2W1 / archive11k_2` es el mejor resultado clínico del bloque:** **+256 TP (-256 FN)** (25.6 melanomas más detectados por semilla en promedio) y **-23 FP**, ganando en **6/10 semillas en todas las métricas** (destacan `961`: `+219` TP y `653`: `+149` TP).
  * **`B2W1 / archive11k_1`** empata prácticamente en sensibilidad (`-15` TP sobre 7,000 positivos, $-0.21\%$) mientras recorta **-487 FP** (`Spec: 82.26% → 89.21%`, `Acc: 80.80% → 84.17%`).
  * **`B2W1 / archive2`** reduce **-251 FP** (`Spec: 89.34% → 94.36%`) a cambio de `-84` TP.

#### C. Fenómenos detectados al inspeccionar las semillas individuales (lo que el agregado oculta)
1. **Colapsos de especificidad en SoftPool:** En varias semillas aisladas, SoftPool desplaza su frontera de decisión al extremo positivo (casi 100% Sensibilidad a costa de clasificar la mayoría de lunares benignos como melanoma):
   * `B2W9 / archive` (seed `695`): SoftPool cae a **Spec 5.56%** (340 FP, AUC `0.7933`) vs. MorphPool **Spec 63.33%** (AUC `0.9216`).
   * `B5W0 / archive` (seed `912`): SoftPool **Spec 8.06%** (331 FP, AUC `0.7772`) vs. MorphPool **Spec 42.50%** (AUC `0.9159`).
   * `B2W1 / archive11k_1` (seed `915`): SoftPool **Spec 15.57%** (591 FP) vs. MorphPool **Spec 81.00%** (133 FP, Acc `88.93%`).
   * `B2W1 / archive2` (seed `745`): SoftPool **Spec 37.40%** (313 FP, AUC `0.9063`) vs. MorphPool **Spec 92.60%** (37 FP, AUC `0.9643`).
2. **Desplazamiento de umbral (`0.5`) en lugar de pérdida de separación:** En varias semillas donde MorphPool pierde TP, su **AUC-ROC es igual o superior** al de SoftPool (ejemplo extremo en `B2W1 / archive_2k`, seed `577`: MorphPool baja de `295 → 114` TP, pero su Especificidad sube de `49.67% → 99.00%` y su **AUC sube de `0.9268 → 0.9514`**). Esto demuestra que la red separa mejor las clases, pero sus probabilidades crudas quedan calibradas por debajo del umbral fijo `0.5`.

---

### 4. Agregado Global (135 corridas pareadas)

| Métrica / Conteo | SoftPool2d (Baseline) | MorphPool SMO (Propuesto) | Diferencia ($\Delta$) | p-value |
| :--- | :---: | :---: | :---: | :---: |
| **TP acumulados** | **43,595** | 42,981 | **-614 TP** | — |
| **FN acumulados** | **9,905** | 10,519 | **+614 FN** | — |
| **FP acumulados** | 9,603 | **8,569** | **-1,034 FP** | — |
| **TN acumulados** | 48,097 | **49,131** | **+1,034 TN** | — |
| **Sensibilidad media** | **82.39% ± 16.32%** | 80.73% ± 17.47% | -1.65% | $0.0858$ (NS) |
| **Especificidad media** | 81.96% ± 18.11% | **83.46% ± 16.26%** | +1.50% | $0.1745$ (NS) |
| **Accuracy media** | 81.96% ± 8.00% | 81.94% ± 7.45% | -0.02% | $0.9718$ (NS) |
| **AUC-ROC medio** | **0.9371 ± 0.0277** | 0.9362 ± 0.0242 | -0.0009 | $0.6383$ (NS) |

---

## Parte III — Hallazgos Detallados: `softpool_VAR` (`ResNet-18` y `CNN Simple`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_VAR/`

### 1. Implementación y comportamiento esperado del descriptor `VAR`
En `morph_pool_layer.py` (`_compute_phi`), `VAR` calcula la varianza poblacional directa sobre el dominio $\mathcal{D}_m$ de cada canal RGB (`torch.var(x_stat, dim=-1, keepdim=True, unbiased=False)`):
* En `CNNClassifier` (`simple`, entradas en $[0, 1]$), $\sigma^2 \ll 1$, por lo que $\frac{\sigma^2}{1+\sigma^2} \approx \sigma^2$ (`SMO` y `VAR` mantienen un comportamiento muy similar).
* En **`ResNet-18`** (entradas normalizadas con ImageNet, media $0$ y rango aprox. $[-2.1, +2.6]$), las varianzas son mucho mayores: `VAR` evita la compresión/saturación de `SMO`, conserva el contraste lineal entre canales y además es invariante al desplazamiento de media de ImageNet.

### 2. Auditoría de carpetas y hallazgos de archivo
Se inspeccionaron las **10 carpetas** (`6` en `resnet/`, `4` en `simple/`):
* **`resnet/` (6 carpetas):**
  * 5 carpetas completas con 10 semillas + `.json` + HTML agregado.
  * **`resnet18_soft_vs_VAR_B3W0_archive2`** contiene **20 reportes HTML individuales** (dos tandas de 10 semillas en la misma carpeta), pero su `.json` y HTML agregado solo registran **10 semillas** (`[112, 151, 162, 311, 430, 443, 573, 634, 845, 896]`), dejando fuera otras 10 semillas válidas (`[11, 306, 375, 492, 567, 767, 807, 812, 928, 949]`). Aquí se reportan ambos cortes (10 JSON y 20 HTML).
* **`simple/` (4 carpetas):**
  * 3 carpetas completas con 10 semillas + `.json` + HTML agregado (`B2W49`, `B3W0`, `B7W0` en `archive2`).
  * **`simple_soft_vs_VAR_B2W1_archive2`** contiene **4 reportes HTML individuales** (`seeds 572, 900, 919, 952`) y **no tiene `.json` ni HTML agregado**.
* **Total analizado:** **94 corridas** según los JSON (contando los 4 HTML de `simple/B2W1`) y **104 corridas pareadas reales** al incluir los 10 HTML adicionales de `resnet/B3W0` (**70 en `ResNet-18`** + **34 en `simple`**).

---

### 3. Tabla comparativa por experimento (`softpool_VAR`)

#### A. Bloque `ResNet-18` (`resnet/` — 6 carpetas)

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive2`** | 10 | 4465 → 4468 (**+3 / -3**) | 226 → 229 (+3) | 4-1-5 | 89.30% → **89.36%** | 95.48% → 95.42% | 92.39% → 92.39% | 0.9736 → **0.9762** [**0.021** ✅] |
| **`B2W9` / `archive2`** | 10 | 4439 → 4471 (**+32 / -32**) | 228 → 225 (-3) | **5-1-4** | 88.78% → **89.42%** | 95.44% → **95.50%** | 92.11% → **92.46%** | 0.9738 → **0.9749** [0.517] |
| **`B2W49` / `archive2`** | 10 | 4465 → 4474 (**+9 / -9**) | 207 → 226 (+19) | **7-0-3** | 89.30% → **89.48%** | 95.86% → 95.48% | 92.58% → 92.48% | 0.9732 → **0.9755** [0.055] |
| **`B3W0` / `archive2` (JSON)** | 10 | 4448 → 4473 (**+25 / -25**) | 237 → 221 (-16) | **8-0-2** | 88.96% → **89.46%** [**p=0.011** ✅] | 95.26% → **95.58%** | 92.11% → **92.52%** [**p=0.004** ✅] | 0.9747 → **0.9750** [0.816] |
| **`B3W0` / `archive2` (10 HTML extra)** | 10 | 4488 → 4513 (**+25 / -25**) | 250 → 248 (-2) | **7-0-3** | 89.76% → **90.26%** [0.222] | 95.00% → **95.04%** | 92.38% → **92.65%** [**p=0.031** ✅] | 0.9729 → **0.9752** [**0.010** ✅] |
| **`B3W0` / `archive2` (20 HTML total)** | **20** | 8936 → 8986 (**+50 / -50**) | 487 → 469 (**-18**) | **15-0-5** | 89.36% → **89.86%** [**p=0.022** ✅] | 95.13% → **95.31%** | 92.25% → **92.59%** [**p=0.0002** ✅] | 0.9738 → **0.9751** [0.079] |
| **`B7W0` / `archive2`** | 10 | 4459 → 4510 (**+51 / -51**) | 219 → 272 (+53) | **8-1-1** | 89.18% → **90.20%** [**p=0.027** ✅] | 95.62% → 94.56% [**p=0.030** ⚠️] | 92.40% → 92.38% | 0.9752 → **0.9763** [0.129] |
| **`B7W0` / `archive_2k_2`** | 10 | 2576 → 2545 (**-31 / +31**) | 139 → 143 (+4) | 3-1-6 | 85.87% → 84.83% [0.318] | 95.37% → 95.23% | 90.62% → 90.03% | 0.9724 → 0.9717 [0.664] |

#### B. Bloque `CNN Simple` (`simple/` — 4 carpetas, `archive2`)

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive2`** *(sin agregado)* | 4 | 1677 → 1714 (**+37 / -37**) | 77 → 149 (+72) | 2-2-0 | 83.85% → **85.70%** | 96.15% → 92.55% | 90.00% → 89.13% | 0.9672 → 0.9653 [0.482] |
| **`B2W49` / `archive2`** | 10 | 4331 → 4261 (**-70 / +70**) | 795 → 412 (**-383**) | 4-0-6 | 86.62% → 85.22% | 84.10% → **91.76%** | 85.36% → **88.49%** | 0.9633 → **0.9640** [0.888] |
| **`B3W0` / `archive2`** | 10 | 4286 → 4286 (**0 / 0**) | 237 → 245 (+8) | 4-0-6 | 85.72% → 85.72% | 95.26% → 95.10% | 90.49% → 90.41% | 0.9636 → 0.9632 [0.708] |
| **`B7W0` / `archive2`** | 10 | 4462 → 4353 (**-109 / +109**) | 814 → 464 (**-350**) | 4-0-6 | 89.24% → 87.06% | 83.72% → **90.72%** | 86.48% → **88.89%** | 0.9576 → **0.9605** [0.459] |

*(✅ = mejora estadísticamente significativa con $\alpha=0.05$; ⚠️ = caída estadísticamente significativa con $\alpha=0.05$.)*

---

### 4. Análisis detallado de hallazgos (`softpool_VAR`)

1. **Consistencia clínica en `ResNet-18` sobre `archive2` (reducción de Falsos Negativos en los 5 dominios):**
   * En los 5 dominios probados sobre `archive2` (`B2W1`, `B2W9`, `B2W49`, `B3W0`, `B7W0`), MorphPool `VAR` **siempre detecta más melanomas (TP)** que SoftPool y **siempre mejora el AUC-ROC promedio** (sumando las 60 corridas de `archive2`: **+145 TP / -145 FN**).
   * **`B3W0 / archive2` (20 semillas HTML)** muestra el comportamiento más sólido y completo: **15/20 victorias en TP/FN**, reduce **-50 FN** y también **-18 FP**, logrando significancia estadística simultánea en **Sensibilidad (`89.36% → 89.86%`, $p=0.0219$)** y **Accuracy (`92.25% → 92.59%`, $p=0.0002$)**.
   * **`B7W0 / archive2`** consigue la mayor reducción puntual de falsos negativos por cada 10 semillas (**+51 TP / -51 FN**, 8G-1E-1P, **Sensibilidad `+1.02%`, $p=0.0271$**), aunque intercambiando sensibilidad por especificidad (`-1.06%`, $p=0.0304$).
   * **`B2W1 / archive2`** logra ganancia significativa en **AUC-ROC (`0.9736 → 0.9762`, $p=0.0211$, 8/10 semillas)** manteniendo empate en Accuracy (`92.39%`) y +3 TP.
   * La única excepción en `ResNet-18` es el dataset pequeño **`archive_2k_2` (`B7W0`)**, donde MorphPool pierde `-31` TP (`3G-1E-6P`, NS).
2. **Estabilidad frente a colapsos en `CNN Simple + VAR`:**
   * Al igual que en `SMO`, en `simple` sobre `archive2` la CNN ligera sufre colapsos severos de especificidad bajo **SoftPool** (`B2W49` s185: **Spec 10.00% → 83.60%** con MorphPool, Acc `54.40% → 88.50%`, AUC `0.9344 → 0.9703`; `B7W0` s825: **Spec 22.20% → 93.80%**, Acc `60.20% → 92.20%`, AUC `0.9435 → 0.9701`).
   * Gracias a esa estabilidad, MorphPool `VAR` en `simple` recorta **-653 FP totales** (`-383` en `B2W49` y `-350` en `B7W0`) y sube la Accuracy media `+1.50%`, aunque en TP acumulados quede `-142` (`B3W0` empata exactamente `4286 → 4286`; `B2W1` en 4 semillas gana `+37` TP).

---

### 5. Agregados de `softpool_VAR` (por arquitectura y global)

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-18` (JSON oficial)** | 60 | 24,852 → 24,941 (**+89 / -89**) | 1,256 → 1,316 (+60) | 88.56% → **88.79%** [0.311] | 95.50% → 95.30% [0.248] | 92.03% → **92.04%** [0.927] | 0.9738 → **0.9749** [**0.032** ✅] |
| **`ResNet-18` (Todos HTML)** | **70** | 29,340 → 29,454 (**+114 / -114**) | 1,506 → 1,564 (+58) | 88.74% → **89.00%** [0.183] | 95.43% → 95.26% [0.280] | 92.08% → **92.13%** [0.606] | 0.9737 → **0.9750** [**0.006** ✅] |
| **`CNN Simple` (HTML)** | 34 | 14,756 → 14,614 (-142 / +142) | 1,923 → 1,270 (**-653**) | 86.80% → 85.96% [0.361] | 88.69% → **92.53%** [0.273] | 87.74% → **89.25%** [0.328] | 0.9622 → **0.9629** [0.691] |
| **Global `softpool_VAR` (JSON+4)** | 94 | 39,608 → 39,555 (-53 / +53) | 3,179 → 2,586 (**-593**) | 87.93% → 87.77% [0.662] | 93.04% → **94.30%** [0.320] | 90.48% → **91.03%** [0.321] | 0.9696 → **0.9706** [0.180] |
| **Global `softpool_VAR` (HTML)** | **104** | 44,096 → 44,068 (-28 / +28) | 3,429 → 2,834 (**-595**) | 88.10% → 88.01% [0.774] | 93.23% → **94.37%** [0.318] | 90.67% → **91.19%** [0.296] | 0.9699 → **0.9710** [0.098] |

---

## Parte IV — Hallazgos Detallados: `softpool_SMO / resnet` (`ResNet-18`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_SMO/resnet/`

### 1. Auditoría de completitud
* **8 carpetas totales**, todas **100% completas**: cada una cuenta con **10 reportes HTML individuales**, 1 HTML agregado y 1 `.json` con coincidencia exacta de semillas (**80 corridas pareadas** en total: 40 en `archive2` y 40 en `archive_2k`).

### 2. Tabla comparativa por experimento (`softpool_SMO / resnet`)

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive2`** | 10 | 4461 → 4491 (**+30 / -30**) | 242 → 231 (**-11**) | **7-0-3** | 89.22% → **89.82%** | 95.16% → **95.38%** | 92.19% → **92.60%** | 0.9738 → **0.9745** [0.668] |
| **`B2W9` / `archive2`** | 10 | 4447 → 4452 (**+5 / -5**) | 211 → 199 (**-12**) | 5-0-5 | 88.94% → **89.04%** | 95.78% → **96.02%** | 92.36% → **92.53%** | 0.9734 → **0.9755** [0.097] |
| **`B2W49` / `archive2`** | 10 | 4415 → 4480 (**+65 / -65**) | 199 → 204 (+5) | **7-1-2** | 88.30% → **89.60%** [**p=0.017** ✅] | 96.02% → 95.92% | 92.16% → **92.76%** [**p=0.026** ✅] | 0.9746 → **0.9760** [0.161] |
| **`B7W0` / `archive2`** | 10 | 4444 → 4483 (**+39 / -39**) | 224 → 231 (+7) | **6-0-4** | 88.88% → **89.66%** [0.115] | 95.52% → 95.38% | 92.20% → **92.52%** [**p=0.032** ✅] | 0.9759 → **0.9760** [0.921] |
| **`B2W1` / `archive_2k`** | 10 | 2559 → 2583 (**+24 / -24**) | 178 → 164 (**-14**) | **7-0-3** | 85.30% → **86.10%** | 94.07% → **94.53%** | 89.68% → **90.32%** | 0.9711 → **0.9728** [0.179] |
| **`B2W9` / `archive_2k`** | 10 | 2540 → 2568 (**+28 / -28**) | 159 → 147 (**-12**) | **6-2-2** | 84.67% → **85.60%** [**p=0.032** ✅] | 94.70% → **95.10%** | 89.68% → **90.35%** [**p=0.005** ✅] | 0.9722 → **0.9741** [**p=0.002** ✅] |
| **`B2W25` / `archive_2k`** | 10 | 2567 → 2521 (**-46 / +46**) | 189 → 142 (**-47**) | 2-0-8 | 85.57% → 84.03% [0.116] | 93.70% → **95.27%** [0.054] | 89.63% → **89.65%** | 0.9712 → **0.9721** [0.601] |
| **`B2W49` / `archive_2k`** | 10 | 2546 → 2528 (**-18 / +18**) | 157 → 151 (**-6**) | **5-1-4** | 84.87% → 84.27% [0.588] | 94.77% → **94.97%** | 89.82% → 89.62% | 0.9710 → **0.9719** [0.497] |

### 3. Análisis detallado de hallazgos (`softpool_SMO / resnet`)

1. **Mejora uniforme en todos los dominios de `archive2` (+139 TP / -139 FN y -11 FP):**
   * En las 40 corridas de `archive2` (`B2W1`, `B2W9`, `B2W49`, `B7W0`), MorphPool `SMO` **supera a SoftPool en detección de melanoma (TP) y en AUC-ROC promedio en los 4 experimentos**, además de reducir simultáneamente los FP en `B2W1` (-11) y `B2W9` (-12).
   * **`B2W49 / archive2`** logra la mayor reducción de falsos negativos del bloque (**+65 TP / -65 FN**, 7G-1E-2P; destaca semilla `815`: +20 TP y `659`: +12 TP), con ganancias **estadísticamente significativas** en **Sensibilidad (`+1.30%`, $p=0.0169$)** y **Accuracy (`+0.60%`, $p=0.0258$)** sin deterioro en Especificidad (`96.02% → 95.92%`).
   * **`B7W0 / archive2`** aporta **+39 TP / -39 FN** (6G-0E-4P) y mejora significativamente en **Accuracy ($p=0.0321$)**.
2. **Desempeño en el dataset pequeño `archive_2k` (2,274 train / 600 test):**
   * **`B2W9 / archive_2k`** es el **resultado más completo de todo el bloque**: reduce **-28 FN** y **-12 FP** (6G-2E-2P) y alcanza **significancia estadística simultánea en 3 métricas**: **Sensibilidad (`84.67% → 85.60%`, $p=0.0319$)**, **Accuracy (`89.68% → 90.35%`, $p=0.0050$)** y **AUC-ROC (`0.9722 → 0.9741`, $p=0.0024$, ganando en 9/10 semillas)**, además de subir Especificidad (`+0.40%`).
   * **`B2W1 / archive_2k`** también mejora las 4 métricas (`+24 TP / -24 FN`, `-14 FP`, 7G-0E-3P).
   * En **`B2W25 / archive_2k`** (`-46 TP`, `2G-0E-8P`) y **`B2W49 / archive_2k`** (`-18 TP`, `5G-1E-4P`), las sub-regiones muy finas sobre un dataset pequeño vuelven al clasificador ligeramente más conservador, recortando falsos positivos (`-47 FP` y `-6 FP`) mientras **mejoran el AUC-ROC promedio en ambos casos**. (Ejemplo en `B2W25` s923 y `B2W49` s336: cae el TP bajo umbral `0.5`, pero MorphPool sube el AUC en `+0.0113` y `+0.0088` respectivamente y sube la Especificidad en ~`+3.7%`.)
3. **Agregado Global `softpool_SMO / resnet` (80 corridas pareadas):**

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global `softpool_SMO / resnet`** | **80** | 27,979 → 28,106 (**+127 / -127**) | 1,559 → 1,469 (**-90**) | **45G-4E-31P** | 86.97% → **87.27%** [0.208] | 94.96% → **95.32%** [**0.029** ✅] | 90.97% → **91.29%** [**0.0005** ✅] | 0.9729 → **0.9741** [**0.0047** ✅] |

*(En el conjunto de las 80 corridas, MorphPool `SMO` reduce simultáneamente **127 falsos negativos** y **90 falsos positivos**, con significancia estadística global en **Especificidad**, **Accuracy** y **AUC-ROC**, ganando en AUC en 48/80 semillas exactas / 47 con 1 empate a 4 decimales en `B7W0` s636.)*

---

## Parte V — Hallazgos Detallados: `softpool_SMO / vgg` (`VGG-16`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_SMO/vgg/`

### 1. Auditoría de completitud
* **9 carpetas totales** (**86 corridas pareadas**):
  * **8 carpetas completas** con 10 semillas + HTML agregado + `.json` (sin discrepancias de semillas).
  * **`vgg16_soft_vs_SMO_B2W1_archive2`** contiene **6 reportes HTML individuales** (`seeds 98, 218, 288, 404, 596, 727`) y **no tiene `.json` ni HTML agregado**.
* **Distribución por dataset:** `50` corridas en `archive` (2,637 train / 660 test), `20` en `archive11k_2` (9,605 train / 1,400 test) y `16` en `archive2` (9,605 train / 1,000 test).

### 2. Tabla comparativa por experimento (`softpool_SMO / vgg`)

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive`** | 10 | 2717 → 2686 (**-31 / +31**) | 415 → 427 (+12) | 2-0-8 | 90.57% → 89.53% [0.071] | 88.47% → 88.14% | 89.42% → 88.77% [**p=0.027** ⚠️] | 0.9589 → 0.9575 [0.302] |
| **`B2W9` / `archive`** | 10 | 2698 → 2671 (**-27 / +27**) | 402 → 406 (+4) | 3-0-7 | 89.93% → 89.03% [0.107] | 88.83% → 88.72% | 89.33% → 88.86% [**p=0.036** ⚠️] | 0.9606 → 0.9547 [**p=0.006** ⚠️] |
| **`B2W49` / `archive`** | 10 | 2716 → 2689 (**-27 / +27**) | 424 → 414 (-10) | 4-1-5 | 90.53% → 89.63% [0.162] | 88.22% → **88.50%** | 89.27% → 89.02% | 0.9587 → 0.9577 [0.490] |
| **`B3W0` / `archive`** | 10 | 2710 → 2692 (**-18 / +18**) | 423 → 418 (-5) | 3-1-6 | 90.33% → 89.73% [0.287] | 88.25% → **88.39%** | 89.20% → 89.00% | 0.9586 → 0.9570 [0.339] |
| **`B7W0` / `archive`** | 10 | 2700 → 2679 (**-21 / +21**) | 417 → 416 (-1) | 3-0-7 | 90.00% → 89.30% [0.132] | 88.42% → **88.44%** | 89.14% → 88.83% | 0.9581 → 0.9566 [0.424] |
| **`B2W1` / `archive11k_2`** | 10 | 6666 → 6661 (-5 / +5) | 367 → 335 (**-32**) | 3-1-6 | 95.23% → 95.16% [0.596] | 94.76% → **95.21%** [0.089] | 94.99% → **95.19%** [0.096] | 0.9868 → **0.9871** [0.673] |
| **`B2W49` / `archive11k_2`** | 10 | 6666 → 6636 (**-30 / +30**) | 339 → 353 (+14) | 1-1-8 | 95.23% → 94.80% [0.068] | 95.16% → 94.96% | 95.19% → 94.88% [0.073] | 0.9870 → **0.9874** [0.708] |
| **`B2W1` / `archive2`** *(sin agregado)* | 6 | 2686 → 2689 (**+3 / -3**) | 140 → 147 (+7) | **4-0-2** | 89.53% → **89.63%** [0.756] | 95.33% → 95.10% | 92.43% → 92.37% | 0.9750 → **0.9752** [0.907] |
| **`B2W9` / `archive2`** | 10 | 4488 → 4507 (**+19 / -19**) | 237 → 252 (+15) | **7-0-3** | 89.76% → **90.14%** [0.176] | 95.26% → 94.96% | 92.51% → **92.55%** | 0.9760 → **0.9765** [0.436] |

### 3. Análisis detallado de hallazgos (`softpool_SMO / vgg`)

1. **Comportamiento opuesto en `archive` vs. `archive2`:**
   * En **`archive` (2,637 train — 50 corridas, 58% de todo el bloque `vgg`)**, SoftPool supera a MorphPool en los **5 dominios** (`-124 TP / +124 FN` acumulados), con caídas estadísticamente significativas en Accuracy en `B2W1` ($p=0.0272$) y en Accuracy + AUC en `B2W9` ($p=0.0361$ y $p=0.0055$).
   * En **`archive11k_2` (9,605 train — 20 corridas)**, ambos alcanzan sensibilidad/AUC altísimos (`~95%` / `0.987`): con `B2W1`, MorphPool prácticamente empata en TP (`-5`) mientras reduce `-32 FP` y mejora Especificidad, Accuracy y AUC; con `B2W49`, MorphPool pierde `-30 TP` ($p=0.0677$) aunque mantiene AUC ligeramente superior (`0.9874`).
   * En **`archive2` (9,605 train — 16 corridas)**, al igual que ocurrió en `ResNet-18`, **MorphPool vuelve a ganar en TP/FN y AUC en ambos dominios probados**: `B2W1` (`+3 TP`, 4/6 victorias) y `B2W9` (`+19 TP / -19 FN`, 7/10 victorias; destaca semilla `367` con `+12 TP`).
2. **¿Por qué `VGG-16` responde distinto a `ResNet-18`?**
   * En `models.py`, la etapa congelada de `VGG-16` (`bb.features[:17]`) encadena **bloques `Conv 3×3` secuenciales sin conexiones residuales y 3 `MaxPool2d(2, 2)` internos** sobre una entrada ya reducida a $112\times 112$, por lo que las características congeladas de ImageNet son más rígidas que el bloque residual de `ResNet-18` ante cambios en el patrón de bordes de entrada.
   * Además, el dataset `archive` (donde `VGG-16` concentra la mayoría de corridas, a diferencia de `ResNet-18` que solo se evaluó en `archive2` y `archive_2k`) muestra una ventaja consistente del suavizado exponencial de `SoftPool2d`.
3. **Agregado Global `softpool_SMO / vgg` (86 corridas pareadas):**

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global `softpool_SMO / vgg`** | **86** | 34,047 → 33,910 (**-137 / +137**) | 3,164 → 3,168 (+4) | 30G-4E-52P | 91.31% → 90.83% [**0.0010** ⚠️] | 91.23% → 91.21% [0.844] | 91.22% → 90.99% [**0.0013** ⚠️] | 0.9686 → 0.9674 [**0.0144** ⚠️] |

---

## Parte VI — Hallazgos Detallados: `softpool_MEAN` (`ResNet-18`, `VGG-16` y `CNN Simple`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_MEAN/`

### 1. Auditoría de completitud y nota metodológica
* **8 carpetas totales**, **todas sobre `archive2`** (`9,605` train / `1,000` test, `500` melanomas/semilla) $\rightarrow$ **77 corridas pareadas**:
  * **`resnet/` (5 carpetas completas):** `B2W1`, `B2W9`, `B2W25`, `B2W49`, `B3W0`, cada una con 10 HTML individuales + HTML agregado + `.json` (**50 corridas**).
  * **`simple/` (1 carpeta completa):** `B7W0`, con 10 HTML individuales + HTML agregado + `.json` (**10 corridas**).
  * **`vgg/` (2 carpetas sin archivos agregados):** `vgg16_soft_vs_MEAN_B2W1_archive2` contiene **7 HTML individuales** (`28, 36, 88, 267, 431, 629, 957`, sin JSON ni agregado) y `vgg16_soft_vs_MEAN_B2W49_archive2` contiene **10 HTML individuales** (sin JSON ni agregado) (**17 corridas**).
* **Nota metodológica (`train_eval.py` / `morph_pool_layer.py`):** Aunque `train_eval.py` advierte que `MEAN` en tensores normalizados con ImageNet (`ResNet-18` y `VGG-16`) opera sobre valores centrados en $0$ (con regiones negativas donde $\sum \phi_c \le 10^{-8}$ cae en pesos uniformes $1/3$), los resultados empíricos sobre `archive2` muestran una mejora notablemente consistente en `AUC-ROC` y reducción de `FN`.

### 2. Tabla comparativa por experimento (`softpool_MEAN` sobre `archive2`)

| Arquitectura / Experimento | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 `B2W1`** | 10 | 4463 → 4461 (-2 / +2) | 245 → 241 (-4) | 5-0-5 | 89.26% → 89.22% | 95.10% → **95.18%** | 92.18% → **92.20%** | 0.9718 → **0.9742** [0.213] |
| **ResNet-18 `B2W9`** | 10 | 4455 → 4483 (**+28 / -28**) | 234 → 237 (+3) | **7-0-3** | 89.10% → **89.66%** [0.130] | 95.32% → 95.26% | 92.21% → **92.46%** [0.293] | 0.9744 → **0.9762** [0.200] |
| **ResNet-18 `B2W25`** | 10 | 4448 → 4466 (**+18 / -18**) | 212 → 224 (+12) | **6-0-4** | 88.96% → **89.32%** [0.457] | 95.76% → 95.52% | 92.36% → **92.42%** | 0.9720 → **0.9756** [0.058] |
| **ResNet-18 `B2W49`** | 10 | 4448 → 4456 (**+8 / -8**) | 221 → 230 (+9) | 5-0-5 | 88.96% → **89.12%** [0.755] | 95.58% → 95.40% | 92.27% → 92.26% | 0.9733 → **0.9743** [0.400] |
| **ResNet-18 `B3W0`** | 10 | 4443 → 4455 (**+12 / -12**) | 212 → 213 (+1) | **6-0-4** | 88.86% → **89.10%** [0.490] | 95.76% → 95.74% | 92.31% → **92.42%** | 0.9744 → **0.9756** [0.220] |
| **VGG-16 `B2W1`** *(7 HTML)* | 7 | 3125 → 3126 (**+1 / -1**) | 160 → 163 (+3) | **3-2-2** | 89.29% → **89.31%** [0.887] | 95.43% → 95.34% | 92.36% → 92.33% | 0.9749 → **0.9780** [**p=0.003** ✅] |
| **VGG-16 `B2W49`** *(10 HTML)* | 10 | 4474 → 4482 (**+8 / -8**) | 217 → 217 (0) | **5-1-4** | 89.48% → **89.64%** [0.309] | 95.66% → 95.66% | 92.57% → **92.65%** | 0.9752 → **0.9763** [0.197] |
| **CNN Simple `B7W0`** | 10 | 4361 → 4344 (-17 / +17) | 507 → 396 (**-111**) | 4-0-6 | 87.22% → 86.88% [0.811] | 89.86% → **92.08%** [0.208] | 88.54% → **89.48%** [0.298] | 0.9663 → **0.9665** [0.923] |

### 3. Análisis detallado y agregados (`softpool_MEAN`)

1. **Mejora universal en AUC-ROC promedio (8 de 8 experimentos):**
   * En **los 8 experimentos** de `softpool_MEAN` (tanto `ResNet-18`, `VGG-16` como `CNN Simple`), el `AUC-ROC` promedio es superior con MorphPool `MEAN`.
   * Destaca **`VGG-16 B2W1`** (7/7 semillas ganadas en AUC, $0.9749 \to 0.9780$, **$p = 0.0032$**) y **`ResNet-18 B2W25`** (8/10 semillas ganadas en AUC, $0.9720 \to 0.9756$, $p = 0.0575$).
2. **Detección de melanoma (TP y reducción de FN):**
   * En **`ResNet-18` (`N=50`)**, MorphPool `MEAN` reduce FN en 4 de 5 dominios (y empata en `B2W1` con `-2` TP), acumulando **+64 TP / -64 FN** (`22,257 → 22,321`) con una mejora global altamente significativa en **AUC-ROC (`0.9732 → 0.9752`, $p = 0.0020$)**. Destaca **`B2W9`** (`+28 TP`, 7/10 victorias).
   * En **`VGG-16` (`N=17`)**, MorphPool `MEAN` reduce FN en ambos dominios (`+9 TP / -9 FN`), mejora **AUC-ROC significativamente (`0.9751 → 0.9770`, $p = 0.0041$)** ganando en **14/17 semillas** en AUC.
   * En **`CNN Simple` (`B7W0`, `N=10`)**, repite exactamente el patrón de `SMO` y `VAR`: pierde ligeramente en TP (`-17`), pero recorta **-111 FP** (atenuando el colapso de SoftPool en la semilla `708`: Spec `51.20% → 64.60%`, Acc `73.80% → 80.40%`) y gana en **8/10 semillas en AUC**.
3. **Agregados de `softpool_MEAN` (por arquitectura y global):**

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-18` (`MEAN`)** | 50 | 22,257 → 22,321 (**+64 / -64**) | 1,124 → 1,145 (+21) | 89.03% → **89.28%** [0.188] | 95.50% → 95.42% [0.586] | 92.27% → **92.35%** [0.324] | 0.9732 → **0.9752** [**0.0020** ✅] |
| **`VGG-16` (`MEAN`, HTML)** | 17 | 7,599 → 7,608 (**+9 / -9**) | 377 → 380 (+3) | 89.40% → **89.51%** [0.372] | 95.56% → 95.53% [0.875] | 92.48% → **92.52%** [0.744] | 0.9751 → **0.9770** [**0.0041** ✅] |
| **`CNN Simple` (`MEAN`)** | 10 | 4,361 → 4,344 (-17 / +17) | 507 → 396 (**-111**) | 87.22% → 86.88% [0.811] | 89.86% → **92.08%** [0.208] | 88.54% → **89.48%** [0.298] | 0.9663 → **0.9665** [0.923] |
| **Global `softpool_MEAN`** | **77** | 34,217 → 34,273 (**+56 / -56**) | 2,008 → 1,921 (**-87**) | 88.88% → **89.02%** [0.499] | 94.78% → **95.01%** [0.364] | 91.83% → **92.02%** [0.145] | 0.9727 → **0.9745** [**0.0007** ✅] |

---

## Parte VII — Hallazgos Detallados: `softpool_MIN` (`ResNet-18`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_MIN/`

### 1. Auditoría de completitud y nota técnica clave
* **4 carpetas totales**, todas en **`ResNet-18`** sobre **`archive2`** (`9,605` train / `1,000` test, `500` melanomas/semilla) y **100% completas** (10 HTML individuales + HTML agregado + `.json` con coincidencia exacta de semillas $\rightarrow$ **40 corridas pareadas**).
* **Observación técnica de código (`morph_pool_layer.py` + `train_eval.py`):**
  * Como advierte `train_eval.py`, en `ResNet-18` las imágenes están normalizadas con ImageNet (centradas en $0$, rango aprox. $[-2.1, +2.6]$).
  * El mínimo `torch.min(x_stat)` sobre dominios de $49$ (`B7W0`), $\sim 1,000$ (`B2W49`) o $50,176$ píxeles (`B2W1`) resulta casi siempre negativo en los 3 canales, haciendo $\sum \phi_c \le 10^{-8}$.
  * En ese caso, `morph_pool_layer.py` activa el respaldo uniforme $\psi = [1/3, 1/3, 1/3]$. En la práctica, **`MIN` sobre `ResNet-18` opera casi en toda la imagen como un ordenamiento vectorial por suma/luminancia RGB** (seleccionando el píxel real más brillante de la ventana $2\times 2$ sin interpolación ni colores falsos).

### 2. Tabla comparativa por experimento (`softpool_MIN`, `ResNet-18` sobre `archive2`)

| Experimento (Dominio / Dataset) | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2W1` / `archive2`** | 10 | 4465 → 4488 (**+23 / -23**) | 216 → 232 (+16) | **5-1-4** | 89.30% → **89.76%** [0.373] | 95.68% → 95.36% | 92.49% → **92.56%** | 0.9747 → **0.9758** [0.320] |
| **`B2W9` / `archive2`** | 10 | 4441 → 4476 (**+35 / -35**) | 206 → 243 (+37) | **6-1-3** | 88.82% → **89.52%** [0.174] | 95.88% → 95.14% | 92.35% → 92.33% | 0.9749 → **0.9755** [0.584] |
| **`B2W49` / `archive2`** | 10 | 4469 → 4503 (**+34 / -34**) | 251 → 251 (**0**) | **8-0-2** | 89.38% → **90.06%** [0.165] | 94.98% → 94.98% | 92.18% → **92.52%** [**p=0.008** ✅] | 0.9726 → **0.9763** [**p=0.005** ✅] |
| **`B7W0` / `archive2`** | 10 | 4443 → 4454 (**+11 / -11**) | 228 → 221 (**-7**) | **7-0-3** | 88.86% → **89.08%** [0.747] | 95.44% → **95.58%** | 92.15% → **92.33%** | 0.9742 → **0.9746** [0.706] |

### 3. Análisis detallado y agregado global (`softpool_MIN`)

1. **Reducción uniforme de Falsos Negativos y mejora de AUC en 4 de 4 dominios:**
   * En los 4 dominios probados sobre `archive2`, MorphPool `MIN` detecta más melanomas (TP) y obtiene mayor `AUC-ROC` promedio que SoftPool.
   * **`B2W49 / archive2`** es el experimento más equilibrado y robusto del bloque: **`+34 TP / -34 FN`** (8G-0E-2P) con **cero aumento en falsos positivos** (`251 → 251` FP), alcanzando **significancia estadística** en **Accuracy (`92.18% → 92.52%`, $p=0.0075$, 8/10 semillas)** y **AUC-ROC (`0.9726 → 0.9763`, $p=0.0047$, 8/10 semillas)**.
   * **`B7W0 / archive2`** mejora simultáneamente **las 4 métricas** (`+11 TP / -11 FN`, `-7 FP`, 7G-0E-3P en TP/FN y 7/10 en Acc y AUC).
2. **Significado científico de este resultado:**
   * Incluso cuando el operador degenera mayoritariamente en un ordenamiento vectorial uniforme ($\psi=[1/3,1/3,1/3]$) por los signos negativos de ImageNet, **seleccionar el píxel real sin interpolación sigue superando significativamente en Sensibilidad y AUC a `SoftPool2d`** sobre `ResNet-18` (`archive2`). No obstante, si se desea aislar el efecto propio del descriptor `MIN` dependiente del dominio $\mathcal{D}_m$, habría que restituir la escala $[0,1]$ antes de calcular $\phi_{\text{MIN}}$ (como ya hace `_quantize_255` para `ENT`).
3. **Agregado Global `softpool_MIN` (`N = 40`):**

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global `softpool_MIN`** | **40** | 17,818 → 17,921 (**+103 / -103**) | 901 → 947 (+46) | **26G-2E-12P** | 89.09% → **89.61%** [**0.0498** ✅] | 95.50% → 95.27% [0.388] | 92.29% → **92.44%** [0.097] | 0.9741 → **0.9755** [**0.0102** ✅] |

---

## Parte VIII — Hallazgos Detallados: `softpool_ENT` (`ResNet-18`, `CNN Simple` y `VGG-16`)

Fuente analizada: `experimentos_SOTA/Finale/softpool_ENT/`

### 1. Auditoría de completitud y diseño del descriptor `ENT`
* **5 carpetas totales**, todas sobre **`archive2`** (`9,605` train / `1,000` test, `500` melanomas/semilla) usando particiones por sub-regiones (`B2W9`, `B2W25`, `B2W49`) $\rightarrow$ **45 corridas pareadas**:
  * **`resnet/` (1 carpeta completa):** `resnet18_soft_vs_ENT_B2W9_archive2` (10 HTML individuales + HTML agregado + `.json`).
  * **`simple/` (3 carpetas completas):** `B2W9`, `B2W25` y `B2W49` en `archive2` (cada una con 10 HTML individuales + HTML agregado + `.json` = 30 corridas).
  * **`vgg/` (1 carpeta parcial sin agregado):** `vgg16_soft_vs_ENT_B2W9_archive2` contiene **5 HTML individuales** (`seeds 359, 386, 868, 891, 932`) y **no tiene `.json` ni HTML agregado**.
* **Comportamiento técnico (`_quantize_255` + `_compute_entropy`):** A diferencia de `MEAN` o `MIN`, `ENT` restituye explícitamente la escala $[0, 1]$ antes de cuantizar a $\{0,\dots,255\}$, evitando problemas de signo en `ResNet-18` y `VGG-16`, y al emplear `W9`/`W25`/`W49` garantiza cientos o miles de píxeles por dominio $\mathcal{D}_m$ para estimar la entropía de Shannon sin saturación.

### 2. Tabla comparativa por experimento (`softpool_ENT` sobre `archive2`)

| Arquitectura / Experimento | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Victorias TP/FN (G-E-P) | Sensibilidad (Base → Prop) | Especificidad (Base → Prop) | Accuracy (Base → Prop) | AUC-ROC (Base → Prop) [p-val] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 `B2W9`** | 10 | 4459 → 4494 (**+35 / -35**) | 252 → 273 (+21) | **8-1-1** | 89.18% → **89.88%** [0.117] | 94.96% → 94.54% | 92.07% → **92.21%** | 0.9720 → **0.9745** [0.065] |
| **VGG-16 `B2W9`** *(5 HTML)* | 5 | 2223 → 2256 (**+33 / -33**) | 110 → 119 (+9) | **4-1-0** | 88.92% → **90.24%** [**p=0.021** ✅] | 95.60% → 95.24% | 92.26% → **92.74%** [0.090] | 0.9755 → **0.9775** [0.306] |
| **CNN Simple `B2W9`** | 10 | 4378 → 4414 (**+36 / -36**) | 453 → 603 (+150) | **8-0-2** | 87.56% → **88.28%** [0.554] | 90.94% → 87.94% | 89.25% → 88.11% | 0.9637 → 0.9608 [0.154] |
| **CNN Simple `B2W25`** | 10 | 4422 → 4383 (-39 / +39) | 596 → 777 (+181) | **6-0-4** | 88.44% → 87.66% [0.516] | 88.08% → 84.46% | 88.26% → 86.06% | 0.9613 → **0.9622** [0.356] |
| **CNN Simple `B2W49`** | 10 | 4502 → 4457 (-45 / +45) | 539 → 334 (**-205**) | 3-1-6 | 90.04% → 89.14% [0.344] | 89.22% → **93.32%** | 89.63% → **91.23%** [0.082] | 0.9637 → **0.9669** [0.250] |

### 3. Análisis detallado semilla por semilla y agregados (`softpool_ENT`)

1. **Alto rendimiento de `ENT B2W9` en backbones preentrenados (`ResNet-18` y `VGG-16`):**
   * En **`ResNet-18 B2W9`** (`N=10`): gana o empata en **9/10 semillas en TP/FN** (`8G-1E-1P`, destaca `434`: +19 TP), reduce **-35 FN** (`+35 TP`) y gana en **8/10 semillas en AUC-ROC** ($0.9720 \to 0.9745$, $p=0.0646$). En la única semilla donde baja en TP (`730`: -6 TP), MorphPool mejora fuertemente Spec (`90.80% → 95.40%`), Acc (`91.10% → 92.80%`) y AUC (`0.9703 → 0.9778`).
   * En **`VGG-16 B2W9`** (`N=5`): **cero derrotas en TP/FN** (`4G-1E-0P`, **+33 TP / -33 FN**) y **5/5 victorias en Accuracy** (`92.26% → 92.74%`), alcanzando **significancia estadística en Sensibilidad (`88.92% → 90.24%`, $\Delta = +1.32\%$, $p = 0.0206$)** pese a contar solo con 5 semillas. Supera proporcionalmente la ganancia por semilla de `VGG-16 SMO B2W9` (`+6.6` vs. `+1.9` TP/seed).
   * Combinando las `15` corridas preentrenadas con `ENT B2W9`: **`+68 TP / -68 FN`** (`12G-2E-1P`).
2. **Comportamiento de `ENT` en `CNN Simple` (`N=30`):**
   * **`B2W9`**: MorphPool `ENT` gana en **8/10 semillas en TP/FN** (`+36 TP / -36 FN`; destaca `280` y `416` con `+20` TP cada una), aunque `280` (`+105 FP`) y `416` (`+56 FP`) elevan las falsas alarmas totales (`+150 FP`), mientras en `684` atenúa el colapso de SoftPool (`234 → 188 FP`, `Acc 74.30% → 79.20%`).
   * **`B2W25`**: gana en **6/10 semillas en TP/FN** y **7/10 en AUC** (`0.9613 → 0.9622`), pero dos caídas en TP (`589`: -36, `85`: -29) y un colapso de especificidad en semilla `25` (`Spec 64.20% → 29.60%`, +173 FP) voltean la suma acumulada (`-39 TP`, `+181 FP`).
   * **`B2W49`**: invierte el perfil hacia máxima estabilidad y precisión: recorta **`-205 FP`** (`Spec 89.22% → 93.32%`), evita los colapsos de SoftPool en `524` (`Spec 75.80% → 95.40%`) y `782` (`Spec 77.20% → 90.40%`), mejora **Accuracy (`89.63% → 91.23%`, $\pm 2.84\% \to \pm 0.55\%$ std)** y **AUC (`0.9637 → 0.9669`)**, con `-45 TP`.
3. **Agregados de `softpool_ENT` (por arquitectura y global):**

| Ámbito | N | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Sensibilidad (Base → Prop) [p] | Especificidad (Base → Prop) [p] | Accuracy (Base → Prop) [p] | AUC-ROC (Base → Prop) [p] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-18` (`ENT B2W9`)** | 10 | 4,459 → 4,494 (**+35 / -35**) | 252 → 273 (+21) | 89.18% → **89.88%** [0.117] | 94.96% → 94.54% [0.647] | 92.07% → **92.21%** [0.605] | 0.9720 → **0.9745** [0.065] |
| **`VGG-16` (`ENT B2W9`, HTML)** | 5 | 2,223 → 2,256 (**+33 / -33**) | 110 → 119 (+9) | 88.92% → **90.24%** [**0.021** ✅] | 95.60% → 95.24% [0.405] | 92.26% → **92.74%** [0.090] | 0.9755 → **0.9775** [0.306] |
| **`CNN Simple` (`ENT` 3 dom.)** | 30 | 13,302 → 13,254 (-48 / +48) | 1,588 → 1,714 (+126) | 88.68% → 88.36% [0.609] | 89.41% → 88.57% [0.637] | 89.05% → 88.47% [0.445] | 0.9629 → **0.9633** [0.746] |
| **Global `softpool_ENT`** | **45** | 19,984 → 20,004 (**+20 / -20**) | 1,950 → 2,106 (+156) | 88.82% → **88.91%** [0.837] | 91.33% → 90.64% [0.561] | 90.08% → 89.77% [0.552] | 0.9663 → **0.9674** [0.228] |

---

## Parte IX — Conclusiones Globales Integradas (567 Corridas Pareadas)

### 1. Tabla Maestra Global por Arquitectura (`SoftPool2d` vs. `MorphPool`, todos los descriptores)

| Arquitectura | Descriptores incluidos | N corridas | TP Base → Prop ($\Delta$TP / $\Delta$FN) | FP Base → Prop ($\Delta$FP) | Lectura clínica principal |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`CNN Simple`** | `SMO`, `VAR`, `MEAN`, `ENT` | **209** | 76,014 → 75,193 (-821 / +821) | 13,621 → 11,949 (**-1,672**) | Alta varianza de umbral `0.5`; MorphPool recorta masivamente FP y evita colapsos, pero no gana en TP |
| **`ResNet-18`** | `SMO`, `VAR`, `MEAN`, `MIN`, `ENT` | **250** | 101,853 → 102,296 (**+443 / -443**) | 5,342 → 5,398 (+56) | **Consistencia total:** los 5 descriptores reducen FN y mejoran el AUC-ROC (`SMO` además recorta `-90 FP`) |
| **`VGG-16`** | `SMO`, `MEAN`, `ENT` | **108** | 43,869 → 43,774 (-95 / +95) | 3,651 → 3,667 (+16) | SoftPool domina en `archive` (`SMO`), pero MorphPool gana en **`archive2`** en los 3 descriptores (`+64 TP`) |
| **Preentrenadas (`ResNet` + `VGG`)** | Todos | **358** | 145,722 → 146,070 (**+348 / -348**) | 8,993 → 9,065 (+72) | En backbones profundos, MorphPool detecta más melanomas |
| **Total Global Completo** | Todos | **567** | 221,736 → 221,263 (-473 / +473) | 22,614 → 21,014 (**-1,600**) | El agregado bruto mezcla el efecto de `CNN Simple` (`-821 TP`) con `ResNet-18` (`+443 TP`) |

### 2. Conclusiones finales del bloque `SoftPool vs. MorphPool`

1. **Hallazgo central — Dependencia crítica del extractor de características:**
   * En **`CNNClassifier` (`simple`, 209 corridas)**, la red es demasiado superficial ($112\times 112$, sin calibración de umbral) y sufre oscilaciones fuertes entre semillas: SoftPool tiende a sesgarse hacia el extremo positivo (provocando colapsos puntuales de especificidad del 5%–51% y **+1,672 FP adicionales**), mientras MorphPool actúa como regularizador conservador (**-1,672 FP**) pero pierde TP bajo el umbral `0.5` (`-821 TP`), con empate en `AUC-ROC`.
   * En **`ResNet-18` (250 corridas)**, al disponer de un backbone residual profundo ($224\times 224$), MorphPool convierte su preservación cromática en **reducción consistente de Falsos Negativos en los 5 descriptores** (**`+443 TP / -443 FN`**, con significancia estadística global en `AUC-ROC` en `SMO`, `VAR`, `MEAN` y `MIN`, y en `Sensibilidad` en `MIN` además de `SMO`/`VAR`/`ENT` por dominio).
2. **Patrón transversal en `archive2` (9,605 imágenes de entrenamiento):**
   * Al evaluar backbones preentrenados (`ResNet-18` y `VGG-16`) sobre **`archive2`**, MorphPool supera a SoftPool en detección de melanoma (TP y reducción de FN) en **23 de los 24 experimentos realizados** (`4/4` `ResNet SMO`, `5/5` `ResNet VAR`, `4/5` `ResNet MEAN`, `4/4` `ResNet MIN`, `1/1` `ResNet ENT`, `2/2` `VGG SMO`, `2/2` `VGG MEAN`, `1/1` `VGG ENT`; única excepción: `ResNet MEAN B2W1` con `-2` TP), acumulando **+550 melanomas detectados adicionales (`-550 FN`)**.
3. **Comparativa entre descriptores $\phi$:**
   * **`SMO`** ofrece el **mejor equilibrio clínico en `ResNet-18`** (reduce simultáneamente **-127 FN** y **-90 FP**, con significancia estadística en Especificidad, Accuracy y AUC-ROC).
   * **`VAR`** consigue la **mayor ganancia bruta en `ResNet-18` sobre `archive2`** (`+145 TP / -145 FN` en los 5 dominios, destacando `B3W0` con 20 semillas: $p=0.022$ en Sensibilidad y $p=0.0002$ en Accuracy).
   * **`ENT` (`B2W9`)** muestra un desempeño sobresaliente en backbones preentrenados (**+35 TP** en `ResNet-18` con 8G-1E-1P, y **+33 TP** en `VGG-16` con 4G-1E-0P y Sensibilidad $p=0.021$), además de lograr **8/10 victorias en TP** en `CNN Simple B2W9`.
   * **`MEAN` y `MIN`** en `ResNet-18` mejoran significativamente el `AUC-ROC` (`+64 TP` y `+103 TP` respectivamente), aunque en `MIN` el resultado refleja el ordenamiento vectorial uniforme ($\psi=[1/3,1/3,1/3]$) por los valores negativos de ImageNet.
4. **Pendientes de cierre y simetría (opcionales para la tesis):**
   * Completar/consolidar carpetas con menos de 10 semillas o sin `.json` agregado (`vgg/ENT B2W9`: 5/10; `vgg/SMO B2W1_archive2`: 6/10; `vgg/MEAN B2W1_archive2`: 7/10 y `B2W49`: sin JSON; `simple/VAR B2W1_archive2`: 4/10; `simple/SMO B2W9_archive2`: 5/10; `simple/SMO B2W4_archive`: 0/10; `resnet/VAR B3W0`: JSON con 10 de las 20 semillas HTML).
   * Expandir `ENT` en `ResNet-18` y `VGG-16` a los dominios `B2W1`, `B2W49` y `B7W0` si se desea paridad completa frente a `SMO` y `VAR`, y contrastar finalmente frente al resto de métodos SOTA (`MaxBlurPool`, `MixedPool`, `GatedPool`, `TreePool`).
