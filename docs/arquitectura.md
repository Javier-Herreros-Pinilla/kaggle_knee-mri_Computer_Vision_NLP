# Arquitectura Técnica — RSNA Knee Abnormality Detection

Este documento detalla las decisiones de ingeniería, preprocesamiento físico de imágenes DICOM, arquitecturas neuronales y *stacking* tabular implementadas en los 5 cuadernos de `notebooks/`.

---

## 1. Esquema oficial de datos y preprocesamiento DICOM común

### 1.0 Estructura oficial de Kaggle (`train` vs. `test`)

- **`train.csv` (`4.407` estudios):** `StudyInstanceUID`, `PatientSex`, `Report` (informe radiológico en texto libre multilingüe) y las 12 etiquetas binarias (solo ~58 estudios *Gold* cuentan con anotación explícita de radiólogos).
- **`train_series.csv` / `test_series.csv`:** `StudyInstanceUID`, `SeriesInstanceUID`, `Anatomical_Plane` (`Axial`, `Coronal`, `Sagittal`), `Fluid_Sensitive`, `Fat_Suppression`.
- **`test.csv` (*hidden test set*):** contiene únicamente `StudyInstanceUID` (**sin `Report`**), por lo que el modelo de inferencia opera exclusivamente a partir de los volúmenes DICOM de `test_series/`.

### 1.1 Recuperación de contraste y *slots* anatómicos

Las columnas `Fluid_Sensitive` y `Fat_Suppression` proporcionadas en `train_series.csv` coinciden en todas las filas del corpus de entrenamiento, aportando un único eje en lugar de dos propiedades físicas independientes. Por ello, ambas se reconstruyen desde las cabeceras DICOM:

- **Ponderación (`weight`):**
  1. Primero se evalúan patrones explícitos (`SeriesDescription` + `SequenceName`) para `T1`, `T2`, `PD` y `GRE` (`ScanningSequence`).
  2. Como respaldo se emplean los tiempos de repetición ($T_R$) y eco ($T_E$):
     $$\text{weight} = \begin{cases} T_1 & T_R < 800\text{ ms} \\ T_2 & T_R \ge 800\text{ ms},\; T_E > 60\text{ ms} \\ PD & T_R \ge 800\text{ ms},\; T_E \le 60\text{ ms} \end{cases}$$
- **Sensible a líquido (`fluid`):** verdadero para secuencias `PD` o `T2`.
- **Supresión grasa (`fatsat`):** detectada mediante expresiones regulares (`fs`, `fatsat`, `stir`, `spair`, `spir`, `we`, `water excit`, `tirm`, `sting`, `fatsup`) o coincidencia exacta de tokens en `ScanOptions` (`FS`, `FATSAT`, `FAT_SAT`, `FSAT`).

Los 6 *slots* anatómicos seleccionados (priorizando la serie con mayor número de cortes ante empates) son:

| Índice | Nombre del *slot* | Plano | Fluido | FatSat | Uso diagnóstico principal |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 0 | `SAG_FLUID_FS` | Sagital | Sí | Sí | Meniscos, LCA, edema óseo, derrame, quiste de Baker |
| 1 | `COR_FLUID_FS` | Coronal | Sí | Sí | LCM, cuerpo meniscal, edema óseo |
| 2 | `AX_FLUID_FS` | Axial | Sí | Sí | Articulación patelofemoral, sinovitis, derrame |
| 3 | `SAG_FLUID_NOFS` | Sagital | Sí | No | Morfología meniscal de alto SNR |
| 4 | `COR_T1` | Coronal | No | No | Médula ósea, cartílago y contorno cortical |
| 5 | `SAG_T1` | Sagital | No | No | Anatomía ósea y cambios crónicos |

La ausencia de cualquier *slot* se codifica en una máscara binaria `mask ∈ {0, 1}^{B × 6}` que enmascara su atención dentro de `SlotHead`.

---

### 1.2 Ordenamiento geométrico de cortes

El nombre de archivo `.dcm` corresponde al `SOPInstanceUID` (sin orden espacial). Cada corte se ordena proyectando `ImagePositionPatient` ($p$) sobre la normal del plano calculada a partir de `ImageOrientationPatient` ($\hat{r}_x, \hat{r}_y$):

$$\hat{n} = \hat{r}_x \times \hat{r}_y, \qquad k = p \cdot \hat{n}$$

En ausencia de geometría válida, el respaldo utiliza `InstanceNumber`. En el cuaderno final de inferencia (`05_inference_submission.ipynb`), este paso se ejecuta **una sola vez** (`pre_order_all_test_slots`) y se reutiliza tanto para la caché 2.5D como para la caché 3D.

---

### 1.3 Muestreo espacial y normalización de intensidad

- **Banda de muestreo:** `SLICE_BAND = (0.20, 0.80)` sobre la pila ordenada, evitando los extremos dominados por tejido blando externo.
- **Recorte físico central:** `CROP_MM = 130.0` mm calculado con `PixelSpacing` (`want = round(130.0 / px)`). Abarca la articulación completa siendo inferior al campo de visión de ~99.6% de las series.
- **Paso de píxel resultante:**
  - `r224`: $130 / 224 = 0.580$ mm/px (en ViT-14 equivale a $8.12$ mm por *token*).
  - `r336`: $130 / 336 = 0.387$ mm/px (en ViT-14 equivale a $5.42$ mm por *token*), satisfaciendo el límite de Nyquist ($\le 0.5$ mm) para desgarros meniscales de ~1 mm.
- **Intensidad:** normalización por serie entre percentiles 1 y 99 (`[p1, p99]`) y cuantización a `uint8` en `[0, 255]`.

---

### 1.4 Normalización de lateralidad (convención rodilla izquierda)

Para hacer consistentes las 5 patologías definidas por lado (`MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`), todas las rodillas derechas (`R`) se mapean a convención izquierda:

- **Coronal / Axial:** espejo horizontal (`dims=[-1]`).
- **Sagital:** inversión del orden de cortes (`dims=[0]`).

Cuando `Laterality` falta en la cabecera DICOM, se infiere desde la coordenada $x$ del centro de la imagen en coordenadas LPS:

$$c = \mathbf{p} + \mathbf{r}\,\Delta_c \frac{N_c}{2} + \mathbf{d}\,\Delta_r \frac{N_r}{2}$$

Se utiliza la mediana entre series del estudio y se exige `|median(c_x)| >= 20.0 mm` (`LAT_MIN_OFFSET_MM`). Si `c_x < 0` se clasifica como derecha (`R`); si `c_x > 0`, como izquierda (`L`).

---

## 2. Cabezal de agregación `SlotHead` y `GeMPooling`

### 2.1 `GeMPooling`
Agrega la dimensión espacial/tokens $N$ de cada *slot* con un exponente entrenable $p$ (inicializado a `3.0`):

$$\text{GeM}(X) = \left( \frac{1}{N} \sum_{i=1}^{N} \max(x_i, \epsilon)^p \right)^{1/p}$$

### 2.2 `SlotHead` (atención enmascarada por patología)
Dado un tensor de características por *slot* $x_s \in \mathbb{R}^{d}$ y la máscara binaria $m_s \in \{0,1\}$:

$$h_s = \phi(x_s) + e_s, \qquad \alpha_{o,s} = \frac{\exp\!\left(\langle h_s, q_o \rangle / \sqrt{H}\right) m_s}{\sum_{s'} \exp\!\left(\langle h_{s'}, q_o \rangle / \sqrt{H}\right) m_{s'}}$$

$$c_o = \text{Dropout}\!\left(\sum_s \alpha_{o,s} h_s\right), \qquad \ell_o = \langle c_o, w_o \rangle + b_o$$

donde $H = 384$, $e_s$ es el *embedding* aprendido del *slot*, $q_o$ la consulta aprendida para cada patología $o \in \{1,\dots,12\}$, y las posiciones ausentes se enmascaran con `-1e4` antes de `softmax`. (La tabla opcional `SLOT_PRIOR_TABLE` con sesgo anatómico permanece desactivada por defecto: `prior=False`.)

---

## 3. Modelos de Nivel 1

### 3.1 `DINOv2-Small` 2.5D (`01_train_dinov2_25d.ipynb`)
- *Backbone:* `facebook/dinov2-small` (`12` bloques ViT, `hidden_size = 384`).
- *Fine-tuning* parcial: últimos `9` bloques y `layernorm` entrenables.
- Vector por *slot*: `[CLS, GeM(patch_tokens)]` → `768` dimensiones.
- Hiperparámetros: `BATCH_STUDIES = 8`, `EPOCHS = 15`, `LR_BACKBONE = 1e-5`, `LR_HEAD = 1e-3`, `WEIGHT_DECAY = 0.02`, `OneCycleLR(pct_start=0.10)`, EMA `0.999`.

### 3.2 `ResNet-200D` 2.5D (`02_train_resnet200d_25d.ipynb`)
- *Backbone:* `timm.create_model('resnet200d', pretrained=True, num_classes=0, global_pool='')` (`2048` canales espaciales).
- *Fine-tuning* completo del *backbone* con normalización ImageNet.
- Vector por *slot*: `GeM(flatten(H, W))` → `2048` dimensiones.
- Hiperparámetros: `BATCH_STUDIES = 4`, `ACCUMULATION_STEPS = 2` (efectivo `8`), `EPOCHS = 15`, `LR_BACKBONE = 1e-5`, `LR_HEAD = 1e-3`, `WEIGHT_DECAY = 0.02`, EMA `0.999`.

### 3.3 `DenseNet-121 3D` (`03_train_densenet121_3d.ipynb`)
- *Backbone:* `monai.networks.nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=1024)`.
- Entrada: `GROUP = 9` cortes en escala de grises (`[B·S, 1, 9, H, W]`), interpolados trilinealmente en `forward` a profundidad **`safe_depth = 32`** (requisito de los 5 *downsamplings* $2^5 = 32$).
- Vector por *slot*: salida directa de `1024` dimensiones hacia `SlotHead`.
- Hiperparámetros: `BATCH_STUDIES = 2`, `ACCUMULATION_STEPS = 4` (efectivo `8`), `EPOCHS = 10`, `LR_BACKBONE = 2e-5`, `LR_HEAD = 1e-3`, `WEIGHT_DECAY = 0.005`, EMA `0.999`, ejecución modular por `TARGET_FOLD`.
- Compatibilidad: `self.gem = GeMPooling(p=3.0)` se mantiene instanciado en `__init__` para que `load_state_dict(..., strict=True)` coincida exactamente con los `.pth` entrenados.

---

## 4. Función de pérdida y aumento de datos

- **`AsymmetricLoss(gamma_neg=3, gamma_pos=1, clip=0.0)`:** reduce el peso de los negativos fáciles para compensar el desbalanceo de clases en las 12 etiquetas y acepta la matriz de pesos por estudio/patología (`3.0` para *Gold*, `0.25 + 0.75 * conf` para LLM).
- **Aumento de datos (`augment`):** exclusivamente transformaciones rígidas que no invalidan la anatomía ni la lateralidad normalizada: rotación `±8°`, *zoom-in* hasta `+8%` (sin *zoom-out* para no introducir relleno artificial en la fosa poplítea), traslación `±5%` y escala de intensidad `±10%`. **No se aplican *flips* horizontales ni verticales.**

---

## 5. Nivel 2: Meta-Learner XGBoost (`04_train_meta_xgboost.ipynb`)

### 5.1 Ingeniería de *meta-features* (`216` variables)
Para las 6 ramas activas (`dino224`, `dino336`, `res224`, `res336`, `dense224`, `dense336`) y las 12 patologías:
- **Individuales (`144`):** `{pref}_prob_{t}` y `{pref}_rank_{t}` (`rank(pct=True)`).
- **Consenso inter-modelo (`72`):** `ens_prob_mean_{t}`, `ens_prob_std_{t}`, `ens_prob_max_{t}`, `ens_prob_min_{t}`, `ens_rank_mean_{t}`, `ens_rank_std_{t}`.

### 5.2 Hiperparámetros y validación
- Se respeta exactamente la misma partición de 5 *folds* por `MD5(Report)` de Nivel 1.
- Configuración regularizada para evitar sobreajuste tabular: `n_estimators=600`, `max_depth=3`, `learning_rate=0.02`, `subsample=0.80`, `colsample_bytree=0.70`, `reg_alpha=1.5`, `reg_lambda=5.0`, `min_child_weight=10`, `eval_metric='auc'`, `tree_method='hist'`, `early_stopping_rounds=40`.
- Salida empaquetada en `xgb_meta_bundle.pkl` con los 60 clasificadores (`12 × 5`), el orden exacto de columnas `feature_cols` y `active_prefixes`.

---

## 6. Historial de discrepancias y estado actual

| Aspecto | Problema histórico | Estado actual (corregido) |
| :--- | :--- | :--- |
| Normalización en `DenseNet3DModel` | Inferencia v9 añadía `(x - 0.45) / 0.225` sobre `[0, 1]` | Corregido a `[0, 1]` en `00` y `05` |
| Guardado OOF en DenseNet 3D | `03` guardaba `pv` (última época) | Corregido a `oof_preds[va]` (mejor época) |
| Prefijo de guardado en DenseNet 3D | `03` usaba literal `dinov2_{res}_fold{f}.pth` | Corregido a `densenet_{res}_fold{f}.pth` y `oof_densenet_*` |
| Nombres OOF en `01` y `02` | Faltaba el prefijo de arquitectura (`oof_r224*.csv`, `_FULL`) | Unificados como `oof_dinov2_*` y `oof_resnet200d_*` |
| Datasets de Kaggle (`resnet` ↔ `densenet`) | Tenían los `.pth` intercambiados | Deshecho el intercambio y subidos OOF limpios TTA |
| OOF de ResNet `r224` folds 1–2 | Filas vacías/corruptas en CSV | Regenerados desde `.pth` (`4.407` est., `fingerprint = 0.00000`) |

> **Impacto observado en Kaggle:** corregir estos factores junto al TTA físico y el meta-modelo `zlogit_simplex_blend` llevó la entrega **`notebook2414b9d250 | Version 11`** (2026-12-20) a **Public `0.824` / Private `0.806`** (frente a `0.813` / `0.794` en Stacking v9 y `0.822` / `0.808` en la entrega inicial). Como referencia, el cierre oficial del reto (22 de octubre de 2026) situó el Top 10 en `0.957–0.960`, liderado por soluciones con *Vision-LLM soft labels*, arquitecturas MIL/ConvNeXt/MambaOut y pseudo-etiquetado.
