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
│   ├── 01_train_dinov2_25d.ipynb        # Nivel 1: DINOv2-Small 2.5D (5 folds × r224/r336)
│   ├── 02_train_resnet200d_25d.ipynb    # Nivel 1: ResNet-200D 2.5D (5 folds × r224/r336)
│   ├── 03_train_densenet121_3d.ipynb    # Nivel 1: DenseNet-121 3D MONAI (modular por TARGET_FOLD)
│   ├── 04_train_meta_xgboost.ipynb      # Nivel 2: Meta-Learner XGBoost (60 modelos)
│   └── 05_inference_submission.ipynb    # Inferencia offline en Kaggle (GPU, sin Internet, ≤ 9h)
├── docs/
│   └── arquitectura.md                  # Documentación técnica detallada del preprocesamiento y modelos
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

## 🔍 Hallazgos Técnicos y Líneas Futuras de Mejora

Durante la auditoría del *pipeline* se identificaron los siguientes puntos accionables para futuras iteraciones:

1. **Recuperar los 4.407 pacientes en XGBoost:** en ResNet-200D (`r224`), los CSV OOF de los *folds* 1 y 2 tuvieron filas vacías/corruptas (aunque sus pesos `.pth` son válidos), reduciendo el *inner join* de Nivel 2 a `2.636` estudios. Regenerar esos dos OOF directamente desde los `.pth` permitiría entrenar XGBoost sobre el conjunto completo.
2. **Alinear normalización de `DenseNet3DModel`:** el cuaderno de entrenamiento escala a `[0, 1]`, mientras que el cuaderno de inferencia aplica además `(x - 0.45) / 0.225`. Unificar ambos criterios evitará un desplazamiento de distribución en los *logits* 3D.
3. **Guardado de OOF en `03_train_densenet121_3d.ipynb`:** el código actual exporta `pv` (última época) en lugar de `oof_preds[va]` (mejor época según la métrica combinada).
4. **Nombre de *checkpoint* heredado en DenseNet 3D:** `03_train_densenet121_3d.ipynb` guarda con el prefijo literal `dinov2_{res}_fold{f}.pth` (los archivos fueron renombrados manualmente a `densenet_*` antes de empaquetarlos para inferencia).
5. **Optimizaciones de *ensemble*:** probar calibración/optimización de pesos (*Nelder-Mead*, *Optuna*), *meta-learners* adicionales (LightGBM / regresión logística regularizada) y TTA con ventanas solapadas.

---

## 📚 Documentación Adicional

Para el detalle completo de ecuaciones, clasificación de secuencias DICOM ($T_R / T_E$, *FatSat*), normalización de lateralidad LPS, atención enmascarada `SlotHead` e ingeniería de *meta-features*, consulta [`docs/arquitectura.md`](docs/arquitectura.md).

---

## 📝 Cita Oficial de la Competición

> Po-Hao "Howard" Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and María Cruz. *RSNA Knee Abnormality Detection*. https://kaggle.com/competitions/rsna-knee-abnormality-detection, 2026. Kaggle.
