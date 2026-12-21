# RSNA Knee Abnormality Detection — Visión por Computador Médica + NLP

Solución de **clasificación multi-etiqueta multimodal** para la competición de Kaggle **[RSNA Knee Abnormality Detection (2026)](https://kaggle.com/competitions/rsna-knee-abnormality-detection)**, cuyo objetivo es detectar **12 patologías clínicamente relevantes de rodilla** a partir de estudios completos de resonancia magnética (DICOM multi-serie/multi-plano) e informes radiológicos multilingües.

- **Métrica de evaluación:** Macro-averaged ROC AUC (por lo que la entrega final normaliza cada columna mediante rango percentil `rank(pct=True)`).
- **Patologías objetivo (12):** `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`.
- **Enfoque:** *Stacking* en 2 niveles que combina **3 familias distintas de Deep Learning** (Vision Transformer 2.5D, CNN profunda 2.5D y CNN volumétrica 3D) mediante un **meta-modelo XGBoost**, con **30 modelos neuronales base** (`3 arquitecturas × 2 resoluciones × 5 folds`) y **60 clasificadores binarios de Nivel 2** (`12 patologías × 5 folds`).

---

## 🏗️ Arquitectura del Pipeline (Stacking en 2 Niveles)

```mermaid
flowchart LR
    A["Estudios DICOM\n(Multi-serie / Multi-plano)"] --> B["Preprocesamiento Común\n• 6 slots anatómicos\n• Orden geométrico (p · n)\n• Lateralidad LPS (R → L)\n• Recorte físico 130 mm\n• Normalización p1–p99 (uint8)"]
    T["Informes Radiológicos\n(Multilingües)"] --> L["Etiquetas + Pesos\n• Gold train.csv (w=3.0)\n• LLM report_labels_v2.csv\n• Respaldo NLP léxico"]

    B --> C1["DINOv2-Small 2.5D\n3 cortes | r224 & r336\n(10 modelos .pth)"]
    B --> C2["ResNet-200D 2.5D\n3 cortes | r224 & r336\n(10 modelos .pth)"]
    B --> C3["DenseNet-121 3D (MONAI)\n9 cortes → D=32 | r224 & r336\n(10 modelos .pth)"]

    L -. "5-Fold MD5(Report)" .-> C1 & C2 & C3

    C1 & C2 & C3 --> M["Ingeniería de Meta-Features\n(216 variables: probs, ranks,\nmean, std, max, min)"]
    M --> X["Nivel 2: XGBoost\n12 patologías × 5 folds\n(60 clasificadores binarios)"]
    X --> S["submission.csv\nrank(pct=True) por columna"]
```

### Comparativa de modelos

| Nivel | Modelo | Enfoque / Librería | Entrada por *slot* | Resoluciones | Dimensión *slot* | *Batch* (efectivo) | Épocas máx. | Modelos |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Nivel 1** | **DINOv2-Small** (`facebook/dinov2-small`) | ViT 2.5D (`transformers`) | 3 cortes (RGB) | `r224`, `r336` | `768` (`CLS` + `GeM`) | `8` (`8`) | `15` | 10 `.pth` |
| **Nivel 1** | **ResNet-200D** (`resnet200d`) | CNN 2.5D (`timm`) | 3 cortes (RGB) | `r224`, `r336` | `2048` (`GeM`) | `4` (`8`, accum ×2) | `15` | 10 `.pth` |
| **Nivel 1** | **DenseNet-121 3D** (`DenseNet121`) | CNN 3D (`MONAI`) | 9 cortes → `D=32` (1 canal) | `r224`, `r336` | `1024` | `2` (`8`, accum ×4) | `10` | 10 `.pth` |
| **Nivel 2** | **XGBoost Meta-Learner** (`hist`) | *Stacking* tabular (`xgboost`) | 216 *meta-features* OOF | — | — | — | Early stopping (40) | 60 árboles (`12×5`) |

---

## 🏷️ Estrategia de Etiquetas y Validación sin *Data Leakage*

1. **Supervisión multimodal:**
   - **Estudios *Gold Standard* (`train.csv`):** anotados directamente por radiólogos con peso `3.0`.
   - **Etiquetas LLM (`report_labels_v2.csv`):** cubren `4.406 / 4.407` estudios con peso dinámico basado en confianza: $W = 0.25 + 0.75 \cdot \text{conf}$.
   - **Extractor NLP multilingüe de respaldo:** léxico y reglas por cláusula en 9 idiomas (inglés, español, francés, neerlandés, alemán, turco, croata/serbio, griego y búlgaro/ruso) con detección de negación, normalidad, incertidumbre, severidad y contexto traumático vs. degenerativo.
2. **Partición 5-Fold agrupada por texto (`MD5`):**
   - Algunos estudios comparten exactamente la misma plantilla de informe radiológico. Para evitar fuga de información entre entrenamiento y validación, los 5 *folds* se asignan con `int(hashlib.md5(report.encode()).hexdigest()[:8], 16) % 5`.
3. **Selección de época y función de pérdida:**
   - Pérdida **`AsymmetricLoss`** (`gamma_neg=3`, `gamma_pos=1`) para manejar el desbalanceo multi-etiqueta.
   - Media móvil exponencial (**EMA**, decaimiento `0.999`) sobre los pesos.
   - Métrica combinada de selección: `0.7 * annot_auc + 0.3 * holdout_auc` con *early stopping* (`patience = 4`).

---

## 📁 Estructura del Repositorio

```text
.
├── notebooks/
│   ├── 00_regenerate_clean_oofs.ipynb   # Regeneración OOF (0 épocas) con TTA físico y DenseNet3D corregida
│   ├── 01_train_dinov2_25d.ipynb        # Nivel 1: DINOv2-Small 2.5D (5 folds × r224/r336)
│   ├── 02_train_resnet200d_25d.ipynb    # Nivel 1: ResNet-200D 2.5D (5 folds × r224/r336)
│   ├── 03_train_densenet121_3d.ipynb    # Nivel 1: DenseNet-121 3D MONAI (modular por TARGET_FOLD)
│   ├── 04_train_meta_xgboost.ipynb      # Nivel 2: Benchmark calibrado (Z-Logit LR / Simplex / XGB Monótono)
│   └── 05_inference_submission.ipynb    # Inferencia offline en Kaggle (TTA + Stacking v2, GPU ≤ 9h)
├── docs/
│   ├── arquitectura.md                  # Documentación técnica detallada del preprocesamiento y modelos
│   └── guia_completa_3_niveles.md       # Guía completa e interconectada (Principiante → Intermedio → Avanzado)
├── .gitignore                           # Exclusión de DICOM, datos, pesos .pth/.pkl y CSV pesados
└── README.md
```

> Los archivos pesados (`train_series/`, `datos/`, pesos `.pth`, `xgb_meta_bundle.pkl`, wheels offline y salidas CSV) permanecen exclusivamente en local y en datasets privados de Kaggle, excluidos mediante `.gitignore`.

---

## 🚀 Inferencia Offline en Kaggle

El cuaderno [`notebooks/05_inference_submission.ipynb`](notebooks/05_inference_submission.ipynb) cumple con las restricciones estrictas del entorno de evaluación de Kaggle (**GPU, Internet OFF, límite de 9 horas**):

- **Instalación offline de `monai`:** mediante `pip install --no-index --find-links=...` desde archivos `.whl` adjuntos.
- **Carga local sin descarga de pesos base:** `AutoModel.from_config` (desde `config.json` local) para DINOv2 y `pretrained=False` para ResNet-200D.
- **Gestión secuencial de memoria RAM:**
  1. Pase único de cabeceras y ordenamiento geométrico sobre `test_series`.
  2. **Fase A (2.5D):** construye la caché de `3` cortes (`336×336`), ejecuta DINOv2 y ResNet-200D (`20` `.pth`) y libera RAM.
  3. **Fase B (3D):** construye la caché de `9` cortes (`336×336`), ejecuta DenseNet-121 3D (`10` `.pth`) y libera RAM.
  4. **Fase C (Stacking):** carga `xgb_meta_bundle.pkl`, calcula las `216` *meta-features*, promedia los `5` *folds* por clase y exporta `submission.csv` con `rank(pct=True)`.
- **Robustez:** filtrado estricto de checkpoints por prefijo (`dinov2*`, `resnet*`, `densenet*`), `weights_only=False` (PyTorch 2.6+ por el *fingerprint* NumPy), `self.gem = GeMPooling(p=3.0)` en `DenseNet3DModel` para carga con `strict=True`, y escritura inmediata de un `submission.csv` neutro (`0.5`) como respaldo.

---

## 📊 Datos Oficiales de la Competición

La competición proporciona estudios multimodales de resonancia magnética de rodilla en formato DICOM junto con metadatos tabulares e informes radiológicos multilingües:

| Archivo | Granularidad | Columnas principales | Disponibilidad en test |
| :--- | :--- | :--- | :--- |
| `train.csv` | 1 fila por estudio (`4.407` estudios) | `StudyInstanceUID`, `PatientSex`, `Report` (texto libre multilingüe) y las 12 etiquetas binarias (anotadas explícitamente solo en ~58 estudios *Gold*) | `test.csv` contiene **solo** `StudyInstanceUID` (**sin `Report`**) |
| `train_series.csv` | 1 fila por serie (`24.371` series) | `StudyInstanceUID`, `SeriesInstanceUID`, `Anatomical_Plane` (`Axial`, `Coronal`, `Sagittal`), `Fluid_Sensitive`, `Fat_Suppression` | `test_series.csv` (mismo esquema sobre el *hidden test set*) |
| `train_series/` | Volúmenes DICOM | `<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm` | `test_series/` (conjunto oculto evaluado offline en GPU ≤ 9h) |

> **Implicación clave:** dado que `Report` no existe en `test.csv`, el texto radiológico se utiliza exclusivamente durante el entrenamiento para generar supervisión débil (`report_labels_v2.csv`), mientras que la inferencia depende al **100 % de las imágenes DICOM**.

---

## 🏆 Resultados en Kaggle (Public / Private Leaderboard)

La competición finalizó el **22 de octubre de 2026**. A continuación se resumen las entregas válidas registradas en el historial oficial junto con la referencia del *Top 10*:

| Entrega / Referencia | Fecha (UTC) | Public LB (Macro AUC) | Private LB (Macro AUC) | Notas |
| :--- | :---: | :---: | :---: | :--- |
| **Stacking v11 (`05 - RSNA Knee Inference Submission \| Version 11`)** | 2026-12-20 | **0.824** | `0.806` | **Récord Public LB** (`TTA + Stacking v2 Z-Logit Simplex + DenseNet3D corregida`, `+0.011` Pub / `+0.012` Priv vs v9) |
| **Entrega inicial (`JavierHerreros`)** | 2026-08-17 | `0.822` | **0.808** | Mejor Private LB registrado |
| **Stacking v9 (`05 - RSNA Knee Inference Submission \| Version 9`)** | 2026-11-18 | `0.813` | `0.794` | Pipeline previo con bugs de `DenseNet3D` y XGBoost v1 |
| *Entregas de depuración (`v1`, `v3`–`v8`)* | Oct–Nov 2026 | `0.500` | `0.500` | Activación del *fallback* neutro (`0.5`) durante integración offline |
| **Referencia Top 10 oficial** | 2026-10-22 | — | `0.957–0.960` | 1.º `Team Kangaroo🦘` (`0.960`), 2.º `MURAD` (`0.960`), 3.º `DataTech Club` (`0.959`) |

### Resultados OOF regenerados (0 épocas, `fingerprint = 0.00000` en los 30 `.pth`) y Nivel 2 v2

La regeneración limpia en Kaggle (`rsna-knee-oof-regeneration` v4, con `DenseNet3DModel` corregido a `[0, 1]` y remapeo de DINOv2 v4→v5) confirmó que el **TTA físico mejoró las 6/6 ramas**:

| Rama / Meta-modelo (`4.407` est., 5 folds MD5) | `1win` All / Gold | `TTA` All / Gold | Ganancia TTA (All) |
| :--- | :---: | :---: | :---: |
| `dino224` | `0.77932` / `0.77521` | `0.78662` / `0.78327` | `+0.0073` |
| `dino336` *(mejor individual)* | `0.78842` / `0.78810` | **`0.79430`** / `0.78766` | `+0.0059` |
| `res224` | `0.74359` / `0.72801` | `0.76067` / `0.74836` | **`+0.0171`** |
| `res336` | `0.72855` / `0.70119` | `0.74267` / `0.70956` | **`+0.0141`** |
| `dense224` | `0.70241` / `0.68764` | `0.70510` / `0.69213` | `+0.0027` |
| `dense336` | `0.68747` / `0.66354` | `0.68945` / `0.66826` | `+0.0020` |
| **Nivel 2 v1 (`XGBoost` 216 *feats*, 3 folds)** | `0.76547` / `0.77870` *(n=40)* | — | — |
| Nivel 2 v2: `xgb_monotone` | — | `0.78132` / `0.75626` | — |
| Nivel 2 v2: `zlogit_logreg_l2` | — | `0.79406` / `0.78401` | — |
| Nivel 2 v2: `hybrid_blend` | — | `0.79477` / `0.78446` | — |
| **Nivel 2 v2: `zlogit_simplex_blend` (ganador)** | — | **`0.79594`** / **`0.78692`** | **`+0.0305` vs v1** |

El ganador `zlogit_simplex_blend` supera a la mejor rama individual (`dino336` + TTA) en **8 de las 12 patologías** (`ACL`, `Medial Meniscus`, `Lateral Meniscus`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Fracture`). El *bundle* v2 se publicó en `javierherreros/extras-entrega-rsna` y la ejecución **`05 - RSNA Knee Inference Submission | Version 11`** (tras el cierre de la competición) alcanzó **Public `0.824` / Private `0.806`**.

### Coherencia de nombres (actualizado)
- **Cuadernos `01`–`04`:** nombres de salida unificados por arquitectura (`dinov2_`, `resnet200d_`, `densenet_` tanto en `.pth` como en `oof_*.csv`), corrigiendo además en `03_train_densenet121_3d.ipynb` el prefijo literal `dinov2_` y la exportación de `oof_preds[va]` (mejor época).
- **Datasets de Kaggle:** corregido el intercambio histórico entre `javierherreros/resnet` (ahora `10` `resnet200d_*.pth`) y `javierherreros/densenet` (ahora `10` `densenet_*.pth`), y actualizados los 3 datasets de OOF (`rsna-knee-oof-dinov2`, `rsna-knee-off-resnet`, `rsna-knee-oof-densenet`) con los OOF limpios regenerados con TTA y nombres canónicos.

### ¿Por qué el Stacking v9 (`0.794` Private) quedó por debajo de la entrega inicial (`0.808` Private)?
La auditoría técnica de los cuadernos explica la diferencia mediante cuatro factores concretos:
1. **Desajuste de normalización en `DenseNet3DModel`:** en entrenamiento (`03_train_densenet121_3d.ipynb`) la entrada se escala solo a `[0, 1]`, mientras que en inferencia (`05_inference_submission.ipynb`) se aplica además `(x - 0.45) / 0.225`, desplazando la distribución de entrada de los 10 modelos 3D.
2. **Entrenamiento parcial de XGBoost:** debido a filas vacías/corruptas en los CSV OOF de ResNet-200D `r224` (*folds* 1 y 2), el *inner join* de Nivel 2 se redujo de `4.407` a `2.636` pacientes.
3. **OOF de última época en DenseNet 3D:** `03_train_densenet121_3d.ipynb` exportó `pv` (última época) en lugar de `oof_preds[va]` (mejor época seleccionada por validación).
4. **Cobertura de cortes en inferencia 2.5D:** la fase A construye un único grupo de `3` cortes por *slot* sin ventanas solapadas (TTA), reduciendo el muestreo volumétrico disponible respecto a la inferencia con múltiples grupos.

---

## 🔍 Hallazgos Técnicos y Líneas Futuras de Mejora

Combinando los hallazgos propios de la auditoría del *pipeline* con las técnicas observadas en las **soluciones ganadoras publicadas tras el cierre de la competición**:

1. **Correcciones ya aplicadas al *stacking* actual:**
   - Alineada la normalización de `DenseNet3DModel` entre entrenamiento e inferencia (`[0, 1]`).
   - Regenerados los OOF de los `4.407` estudios con TTA físico (`fingerprint = 0.00000` en `30/30` `.pth`) y entrenado el Nivel 2 v2 (`zlogit_simplex_blend`, `0.79594`).
   - Corregidos en `03_train_densenet121_3d.ipynb` el guardado de `oof_preds[va]` (mejor época) y el prefijo `densenet_`, junto con el deshecho del intercambio `resnet` ↔ `densenet` en Kaggle.
2. **Superar el cuello de botella de los ~58 estudios *Gold* (*Vision-LLM soft labels*):**
   - Las soluciones del Top 10 (p. ej. 1.º, 2.º, 4.º y 7.º puesto) combinaron **modelos Vision-LLM que leen directamente las imágenes junto al informe** para refinar *soft labels* calibradas y realizar pseudo-etiquetado, cerrando la brecha entre las etiquetas extraídas solo de texto y la evaluación visual directa del test.
3. **Arquitecturas y agregación MIL:**
   - Explorar *backbones* modernos empleados por los ganadores (**ConvNeXt**, **MambaOut**) y cabezales de *Multiple Instance Learning* (**MIL** con *label-query*) sobre mayor densidad de cortes por *slot* (incluyendo TTA con ventanas solapadas).
4. **Optimización de *ensemble* y calibración:**
   - Evaluar *blending* calibrado con optimización de pesos (*Nelder-Mead*, *Optuna*) y meta-modelos alternativos (LightGBM / regresión logística regularizada) comparando siempre por Macro AUC en los mismos 5 *folds* MD5.

---

## 📚 Documentación Adicional

- **[Guía completa en 3 niveles](docs/guia_completa_3_niveles.md):** explicación progresiva e interconectada de todo el proyecto (Nivel 1 **Principiante** desde cero, Nivel 2 **Intermedio** con arquitectura e hiperparámetros reales, y Nivel 3 **Avanzado** con formulación matemática completa, análisis de errores y pesos aprendidos por patología).
- **[Arquitectura técnica](docs/arquitectura.md):** ficha técnica condensada con ecuaciones de preprocesamiento DICOM ($T_R / T_E$, *FatSat*), normalización de lateralidad LPS, atención enmascarada `SlotHead` e ingeniería de *meta-features*.

---

## 📝 Cita Oficial de la Competición

> Po-Hao "Howard" Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and María Cruz. *RSNA Knee Abnormality Detection*. https://kaggle.com/competitions/rsna-knee-abnormality-detection, 2026. Kaggle.
