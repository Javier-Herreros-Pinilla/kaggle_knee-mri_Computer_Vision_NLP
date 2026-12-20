# Guía Completa del Proyecto en 3 Niveles — RSNA Knee Abnormality Detection

Esta guía explica **de principio a fin** todos los conceptos, datos, modelos, técnicas de entrenamiento, validación, *ensembling* e ingeniería de inferencia utilizados en este repositorio para la competición de Kaggle **[RSNA Knee Abnormality Detection (2026)](https://kaggle.com/competitions/rsna-knee-abnormality-detection)**.

Está diseñada en **tres niveles progresivos e interconectados**:

- **[Nivel 1 — Principiante](#nivel-1--principiante-desde-cero-absoluto):** no requiere ningún conocimiento previo de inteligencia artificial, programación ni medicina. Usa analogías cotidianas para entender *qué* hace el sistema y *por qué*.
- **[Nivel 2 — Intermedio](#nivel-2--intermedio-arquitectura-decisiones-e-intuición-técnica):** asume que has leído el Nivel 1. Explica *cómo* está construido el *pipeline* real del proyecto, los nombres de los componentes, los hiperparámetros, las decisiones de diseño y los resultados obtenidos.
- **[Nivel 3 — Avanzado](#nivel-3--avanzado-formulación-matemática-completa-y-algoritmos):** asume que has leído los Niveles 1 y 2. Presenta todas las ecuaciones matemáticas exactas, la geometría física DICOM, las arquitecturas neuronales, la función de pérdida, la optimización, el *stacking* en espacio Z-Logit y el diagnóstico cuantitativo de los errores encontrados.

> **Cómo leer las fórmulas:** justo debajo de cada ecuación encontrarás un recuadro compacto **`Leyenda`** que define brevemente cada letra y símbolo (*qué es, por qué y para qué*), para que puedas leer fórmula y significado casi a la vez sin desplazarte.

---

## 🧭 Índice navegable y mapa de interconexión

| Eje temático | Nivel 1 (Principiante) | Nivel 2 (Intermedio) | Nivel 3 (Avanzado) |
| :--- | :--- | :--- | :--- |
| **Problema y datos** | [1.1 La rodilla y la RM como libro](#11-qué-problema-resolvemos-y-qué-es-una-resonancia-magnética) | [2.1 Esquema oficial y preprocesamiento DICOM](#21-datos-oficiales-y-pipeline-dicom-común) | [3.1 Geometría LPS, Nyquist y cuantización](#31-geometría-dicom-lps-criterio-de-nyquist-y-cuantización) |
| **Preparación de imágenes** | [1.2 Ordenar, recortar y alinear fotos](#12-qué-es-dicom-y-por-qué-preparamos-las-imágenes) | [2.1 *Slots*, $T_R/T_E$, *FatSat* y lateralidad](#21-datos-oficiales-y-pipeline-dicom-común) | [3.1 Proyección normal y centro LPS](#31-geometría-dicom-lps-criterio-de-nyquist-y-cuantización) |
| **Etiquetas y NLP** | [1.3 Aprender con pocos exámenes perfectos](#13-supervisión-débil-58-exámenes-oro-y-4406-informes) | [2.2 Supervisión multimodal y *split* MD5](#22-pipeline-nlp-etiquetas-suaves-y-validación-sin-fugas) | [3.4 Ponderación $W_{i,j}$ en la pérdida](#34-función-de-pérdida-optimización-y-estabilidad-de-entrenamiento) |
| **Modelos de Nivel 1** | [1.4 Los 3 especialistas y el jefe de equipo](#14-los-3-especialistas-nivel-1-y-el-jefe-de-equipo-nivel-2) | [2.3 DINOv2, ResNet-200D, DenseNet-121 3D y `SlotHead`](#23-las-3-familias-de-nivel-1-gempooling-y-slothead) | [3.2 ViT, ResNet-D y DenseNet 3D](#32-ecuaciones-de-los-3-backbones-de-nivel-1) + [3.3 `GeM` y `SlotHead`](#33-gempooling-y-atención-enmascarada-en-slothead) |
| **Entrenamiento** | [1.5 Entrenar sin trampas y medir el orden](#15-entrenar-sin-trampas-y-cómo-se-mide-si-acertamos) | [2.4 Receta de entrenamiento completa](#24-receta-de-entrenamiento-de-nivel-1) | [3.4 `AsymmetricLoss`, `AdamW`, `OneCycleLR`, AMP y EMA](#34-función-de-pérdida-optimización-y-estabilidad-de-entrenamiento) |
| **TTA y Nivel 2 (*Stacking*)** | [1.6 Varias lecturas (TTA) y modo offline](#16-qué-es-tta-y-qué-significa-ejecutar-offline-en-kaggle) | [2.5 Del Stacking v1 al Nivel 2 v2 + resultados](#25-del-stacking-v1-al-nivel-2-v2-y-tta-físico) | [3.5 AUC, Z-Logit, SLSQP en símplex y XGBoost monótono](#35-roc-auc-espacio-z-logit-tta-y-stacking-v2) |
| **Auditoría e inferencia offline** | [1.6 Ejecutar sin Internet en Kaggle](#16-qué-es-tta-y-qué-significa-ejecutar-offline-en-kaggle) | [2.6 Ingeniería de inferencia offline (≤ 9h)](#26-ingeniería-de-inferencia-offline-en-kaggle) | [3.6 Por qué v1 perdió AUC y verificación por *fingerprint*](#36-diagnóstico-matemático-del-stacking-v1-y-huella-sintética) |

> **Anexos al final del documento:** [Anexo A — Mapa de cuadernos (`00`–`05`)](#anexo-a--mapa-de-los-cuadernos-del-repositorio) · [Anexo B — Rendimiento por patología y pesos aprendidos](#anexo-b--comparativa-patología-a-patología-nivel-2-v2) · [Anexo C — Glosario rápido](#anexo-c--glosario-esencial)

---

# Nivel 1 — Principiante *(Desde cero absoluto)*

*Objetivo: entender qué problema resuelve este proyecto, cómo se organiza un sistema de inteligencia artificial médica y por qué cada pieza existe, sin usar fórmulas ni jerga técnica.*

## 1.1 Qué problema resolvemos y qué es una resonancia magnética

Cuando una persona se lesiona la rodilla, el médico pide una **resonancia magnética (RM)**. A diferencia de una fotografía normal de móvil, que es plana y única, una RM es como un **libro de fotos tomadas por capas muy finas** a través de la rodilla: puedes pasar página tras página para ver el interior de los huesos, los ligamentos, los meniscos y el líquido articular sin abrir la rodilla.

En esta competición, nuestro programa recibe ese «libro de fotos» de una rodilla y debe responder **12 preguntas de sí o no** al mismo tiempo (eso se llama **clasificación multi-etiqueta**, porque una misma rodilla puede tener *varios* problemas a la vez, igual que alguien puede tener fiebre y tos a la vez):

| Grupo anatómico | Patologías (12 en total) | En palabras simples |
| :--- | :--- | :--- |
| **Ligamentos** | `ACL`, `MCL` | Roturas de las «cuerdas» que dan estabilidad a la rodilla (cruzado anterior y colateral medial). |
| **Meniscos** | `Medial Meniscus`, `Lateral Meniscus` | Daño en las «almohadillas» en forma de media luna que amortiguan entre los huesos. |
| **Artrosis (desgaste)** | `Medial OA`, `Lateral OA`, `PF OA` | Desgaste del cartílago en la parte interna, externa o bajo la rótula. |
| **Líquido e inflamación** | `Effusion`, `Synovitis`, `Baker's` | Exceso de líquido articular (derrame), inflamación del revestimiento o un quiste detrás de la rodilla. |
| **Hueso** | `Contusion`, `Fracture` | «Moratón» interno del hueso (edema óseo) o rotura ósea. |

El sistema no da solo un «sí» o un «no», sino un **grado de sospecha** entre 0 % y 100 % para cada una de las 12 lesiones.

> *→ Continúa en Nivel 2: [2.1 Datos oficiales y pipeline DICOM común](#21-datos-oficiales-y-pipeline-dicom-común).*

---

## 1.2 Qué es DICOM y por qué preparamos las imágenes

Los hospitales no guardan las resonancias como archivos `.jpg`, sino en un formato especial llamado **DICOM** (`.dcm`). Cada archivo `.dcm` guarda **dos cosas**: la imagen en blanco y negro de una capa y una «ficha técnica» invisible con datos del escáner (en qué ángulo se tomó, cuántos milímetros mide cada píxel, qué ajuste magnético se usó y si es la rodilla izquierda o la derecha).

Antes de enseñarle las fotos a la inteligencia artificial, hacemos **cinco pasos de limpieza**, igual que ordenar un álbum antes de estudiarlo:

1. **Separar por 6 «ángulos y tipos de luz» (*slots*):** en una RM, la rodilla se fotografía desde tres direcciones (de frente, de lado y desde arriba) y con distintos «filtros» que hacen brillar unas cosas u otras (por ejemplo, un filtro hace que el agua y la inflamación se vean muy blancas). Elegimos siempre los **6 huecos fijos** más útiles para el diagnóstico.
2. **Ordenar las páginas del libro:** los nombres de archivo en los hospitales son códigos aleatorios. Usamos las coordenadas reales del escáner para poner las capas en orden de un lado a otro de la rodilla.
3. **Hacer el mismo zoom físico (130 mm):** algunos escáneres enfocan muy cerca y otros más lejos. Recortamos siempre el centro con un cuadrado de **13 centímetros**, el tamaño aproximado de una rodilla humana, para que la IA compare peras con peras.
4. **Dar la vuelta a las rodillas derechas:** varias lesiones dependen del lado (interno frente a externo). Volteamos las rodillas derechas en espejo para que **todas** parezcan rodillas izquierdas y la IA no tenga que aprender dos versiones opuestas de la anatomía.
5. **Ajustar el brillo:** cada máquina de RM usa una escala de gris distinta. Reajustamos el contraste de cada serie para que las zonas oscuras y claras sean comparables entre hospitales.

> *→ Continúa en Nivel 2: [2.1 Datos oficiales y pipeline DICOM común](#21-datos-oficiales-y-pipeline-dicom-común) · Nivel 3: [3.1 Geometría DICOM LPS, criterio de Nyquist y cuantización](#31-geometría-dicom-lps-criterio-de-nyquist-y-cuantización).*

---

## 1.3 Supervisión débil: 58 exámenes «oro» y 4.406 informes

Una inteligencia artificial aprende viendo muchos ejemplos resueltos, igual que un estudiante aprende practicando con ejercicios corregidos. Aquí había un problema enorme:

- De los **4.407** estudios de entrenamiento, los médicos expertos solo marcaron las 12 casillas a mano en **58 estudios** (a los que llamamos *Gold Standard* o «exámenes de oro»).
- En el resto (**4.406** estudios), sí tenemos el **informe escrito por el radiólogo** en texto libre... ¡y escritos en **9 idiomas distintos** (inglés, español, francés, alemán, neerlandés, turco, croata/serbio, griego y búlgaro/ruso)!
- **¿Y el día del examen final (el conjunto de *test*)?** El día del examen **no hay texto**, solo llegan las imágenes.

Por eso usamos un truco muy listo llamado **supervisión débil**:
1. Primero, leemos los informes escritos (usando un modelo de lenguaje **LLM** y un programa de reglas multilingüe como respaldo) para rellenar *aproximadamente* las 12 casillas de esos 4.406 estudios.
2. Cuando entrenamos a la IA de imágenes, le decimos: *«fíate mucho de los 58 exámenes de oro (valen el triple), fíate bastante de los informes muy claros, y fíate menos de los informes dudosos»*.
3. Así, la IA aprende a reconocer las lesiones **mirando únicamente las fotos**, para que el día del examen no necesite leer ningún texto.

> *→ Continúa en Nivel 2: [2.2 Pipeline NLP, etiquetas suaves y validación sin fugas](#22-pipeline-nlp-etiquetas-suaves-y-validación-sin-fugas).*

---

## 1.4 Los 3 «especialistas» (Nivel 1) y el «jefe de equipo» (Nivel 2)

En lugar de apostar todo a un único cerebro artificial, creamos una **junta médica digital** de dos niveles (esto se llama ***stacking*** o *ensembling*):

```text
   Imágenes DICOM preparadas (6 ángulos)
                  │
    ┌─────────────┼─────────────┐
    ▼             ▼             ▼
[DINOv2]    [ResNet-200D]  [DenseNet-121 3D]   ← Nivel 1: 3 familias distintas
(por trozos) (por capas)    (en bloque 3D)        (30 modelos en total)
    │             │             │
    └─────────────┼─────────────┘
                  ▼
     [Jefe de equipo / Meta-modelo]            ← Nivel 2: aprende en quién confiar
                  │                               más para cada una de las 12 lesiones
                  ▼
    Sospecha final por cada patología
```

1. **DINOv2-Small (enfoque 2.5D — *Vision Transformer*):** parte cada foto en pequeños cuadrados (como un puzle) y compara *todos* los trozos entre sí al mismo tiempo para entender el contexto global. Es nuestro especialista más fuerte.
2. **ResNet-200D (enfoque 2.5D — red convolucional profunda):** escanea la imagen con «lupas» pequeñas apiladas en 200 capas, desde bordes simples hasta formas complejas de ligamentos y meniscos.
3. **DenseNet-121 3D (enfoque 3D — red volumétrica):** en vez de ver 3 fotos planas juntas, mira **9 capas seguidas como un pequeño cubo 3D**, siguiendo una estructura a través de la profundidad de la rodilla.

Cada uno de los 3 especialistas se entrena con **dos niveles de nitidez** (foto normal y foto más detallada) y en **5 versiones** (5 *folds*), sumando **30 modelos neuronales**. Además, para no distraerse mirando ángulos que no sirven (por ejemplo, buscar la rótula en una foto donde casi no sale), todos terminan con una «lupa selectiva» llamada **`SlotHead`**: para cada una de las 12 lesiones, el modelo aprende automáticamente a qué ángulos prestar más atención.

Después, el **jefe de equipo (Nivel 2)** mira las notas que dieron los 3 especialistas y decide cuánto peso dar a cada uno en cada lesión (por ejemplo, confiar muchísimo en DINOv2 para un quiste de Baker, pero escuchar también a ResNet-200D para un ligamento cruzado).

> *→ Continúa en Nivel 2: [2.3 Las 3 familias de Nivel 1, `GeMPooling` y `SlotHead`](#23-las-3-familias-de-nivel-1-gempooling-y-slothead) y [2.5 Del Stacking v1 al Nivel 2 v2](#25-del-stacking-v1-al-nivel-2-v2-y-tta-físico).*

---

## 1.5 Entrenar sin trampas y cómo se mide si acertamos

### Evitar trampas (*5-Fold Cross-Validation* agrupado)
Imagina un estudiante que estudia con un examen y luego le ponen **exactamente las mismas preguntas** para ponerle nota: sacaría un 10, pero no demostraría que sabe la materia.

En la base de datos hay hospitales que usan **plantillas de informe repetidas**. Para que la IA no «haga trampa» memorizando pacientes parecidos, dividimos los 4.407 estudios en **5 grupos (*folds*)** asegurándonos de que todos los informes idénticos caigan en el mismo grupo. Entrenamos 5 veces: cada vez dejamos **1 grupo oculto** para examinar a la IA y entrenamos con los otros 4. Al final, cada estudio tiene una predicción hecha por un modelo que **jamás lo vio** durante su entrenamiento (a esto se le llama predicción **OOF**, *Out-Of-Fold*).

### ¿Cómo se pone la nota? (Métrica Macro ROC AUC)
La competición no evalúa si aciertas el porcentaje exacto, sino si **ordenas bien a los pacientes**. Si tomas al azar un paciente *con* rotura de ligamento y uno *sin* ella, el **AUC** es la probabilidad de que tu sistema le dé una puntuación más alta al que *sí* tiene la rotura:
- **0.50** = lanzar una moneda al aire (sin utilidad).
- **0.80** = 8 de cada 10 veces ordena bien al enfermo por delante del sano.
- **1.00** = orden perfecto.

Calculamos ese AUC para cada una de las 12 patologías y hacemos la media simple: eso es el **Macro AUC**.

> *→ Continúa en Nivel 2: [2.2 Pipeline NLP, etiquetas suaves y validación sin fugas](#22-pipeline-nlp-etiquetas-suaves-y-validación-sin-fugas) · Nivel 3: [3.5 ROC AUC, espacio Z-Logit, TTA y Stacking v2](#35-roc-auc-espacio-z-logit-tta-y-stacking-v2).*

---

## 1.6 Qué es TTA y qué significa ejecutar «offline» en Kaggle

- **TTA (*Test-Time Augmentation* — varias miradas al examinar):** si un radiólogo duda sobre un menisco, no mira solo 3 páginas aisladas del libro; mueve el dedo una página adelante y otra atrás para confirmar lo que ve. Nuestro sistema hace lo mismo en el examen: mira **varias ventanas desplazadas** del mismo libro de capas y promedia las respuestas. Es una forma gratuita (sin reentrenar nada) de reducir el ruido y mejorar el acierto.
- **Ejecución *offline* en Kaggle:** el día de la evaluación oficial, Kaggle mete nuestro código en un ordenador con tarjeta gráfica (GPU), **desconecta Internet por completo** y nos da un **máximo de 9 horas** para leer todas las resonancias ocultas y entregar una tabla (`submission.csv`). Por eso debemos llevar todas las herramientas y «planos» empaquetados en el equipaje y gestionar con mucho cuidado la memoria RAM.

> *→ Continúa en Nivel 2: [2.5 Del Stacking v1 al Nivel 2 v2 y TTA físico](#25-del-stacking-v1-al-nivel-2-v2-y-tta-físico) y [2.6 Ingeniería de inferencia offline en Kaggle](#26-ingeniería-de-inferencia-offline-en-kaggle).*

---

# Nivel 2 — Intermedio *(Arquitectura, decisiones e intuición técnica)*

*← Viene de Nivel 1. Ahora traducimos cada analogía a los nombres reales del código, los hiperparámetros clave, la arquitectura completa del pipeline y las cifras empíricas verificadas en este proyecto.*

## 2.1 Datos oficiales y pipeline DICOM común

### Esquema oficial de Kaggle (`train` vs. `test`)

| Archivo | Filas / Estructura | Columnas clave | Disponibilidad en *test* |
| :--- | :--- | :--- | :--- |
| `train.csv` | `4.407` estudios | `StudyInstanceUID`, `PatientSex`, `Report` (multilingüe), 12 etiquetas binarias (rellenas solo en `58` estudios *Gold*) | `test.csv` **solo** trae `StudyInstanceUID` (**sin `Report`**) |
| `train_series.csv` | `24.371` series | `StudyInstanceUID`, `SeriesInstanceUID`, `Anatomical_Plane`, `Fluid_Sensitive`, `Fat_Suppression` | `test_series.csv` (mismo esquema) |
| `train_series/` | Volúmenes DICOM | `<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm` | `test_series/` (*hidden test set*, GPU ≤ 9h) |

### Recuperación independiente del contraste y selección de los 6 *slots*
Un detalle crítico descubierto en el análisis exploratorio es que en `train_series.csv` las columnas `Fluid_Sensitive` y `Fat_Suppression` coinciden en **todas** las filas, colapsando dos propiedades físicas distintas en un solo eje. Por ello, ambas se reconstruyen desde las cabeceras DICOM:

1. **Ponderación (`weight`):** primero se buscan patrones explícitos en `SeriesDescription` + `SequenceName` (evaluando `GRE` mediante `ScanningSequence` primero). Como respaldo se usan los tiempos de eco y repetición: `T1` ($T_R < 800\text{ ms}$), `T2` ($T_R \ge 800\text{ ms},\, T_E > 60\text{ ms}$) y `PD` ($T_R \ge 800\text{ ms},\, T_E \le 60\text{ ms}$). `fluid` es verdadero para `PD` o `T2`.

   > **Leyenda:** $T_R$ (*Repetition Time*, tiempo entre pulsos magnéticos en ms) y $T_E$ (*Echo Time*, tiempo hasta medir la señal en ms); determinan qué tejido brilla más y sirven para distinguir secuencias `T1` (anatomía/grasa), `T2` (líquido/inflamación) y `PD` (densidad protónica/meniscos) cuando el nombre de la serie no lo aclara.
2. **Supresión grasa (`fatsat`):** expresiones regulares sobre la descripción (`fs`, `fatsat`, `stir`, `spair`, `spir`, `we`, `water excit`, `tirm`, `sting`, `fatsup`) o tokens exactos en `ScanOptions` (`FS`, `FATSAT`, `FAT_SAT`, `FSAT`).

Con esas propiedades se seleccionan los **6 *slots* anatómicos** (eligiendo la serie con más cortes en caso de empate), sumando **`20.130` series-slot** en entrenamiento:

| Índice | *Slot* | Plano | Fluido | *FatSat* | Estructuras principales |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 0 | `SAG_FLUID_FS` | Sagital | Sí | Sí | Meniscos, LCA, edema óseo, derrame, quiste de Baker |
| 1 | `COR_FLUID_FS` | Coronal | Sí | Sí | LCM, cuerpo meniscal, edema óseo |
| 2 | `AX_FLUID_FS` | Axial | Sí | Sí | Articulación patelofemoral, sinovitis, derrame |
| 3 | `SAG_FLUID_NOFS` | Sagital | Sí | No | Morfología meniscal de alto SNR |
| 4 | `COR_T1` | Coronal | No | No | Médula ósea, cartílago y contorno cortical |
| 5 | `SAG_T1` | Sagital | No | No | Anatomía ósea y cambios crónicos |

### Geometría, escala física, lateralidad y caché
- **Ordenamiento de cortes:** los nombres `.dcm` son `SOPInstanceUID` sin orden espacial; cada corte se ordena proyectando `ImagePositionPatient` sobre la normal de `ImageOrientationPatient` (respaldo: `InstanceNumber`).
- **Banda de muestreo:** `SLICE_BAND = (0.20, 0.80)` para descartar los extremos con aire o tejido blando superficial.
- **Recorte físico central:** `CROP_MM = 130.0` mm usando `PixelSpacing` (`want = round(130.0 / px)`), menor que el FOV del `99.6 %` de las series.
  - En `r224`: `0.580 mm/px` (en ViT con parches de `14×14`, cada *token* abarca `8.12 mm`).
  - En `r336`: `0.387 mm/px` (`5.42 mm` por *token*), suficiente para desgarros meniscales de ~1 mm.
- **Lateralidad LPS (`R → L`):** primero se consulta la etiqueta DICOM `Laterality` (presente en cerca de la mitad de los estudios). Si falta, se infiere desde la mediana de la coordenada horizontal del centro de imagen en espacio LPS exigiendo al menos `LAT_MIN_OFFSET_MM = 20.0 mm` de desplazamiento respecto al centro del imán (`c_x < 0` → derecha `R`, `c_x > 0` → izquierda `L`). Las rodillas derechas se convierten a convención izquierda con espejo horizontal (`dims=[-1]`) en Coronal/Axial y **inversión del orden de cortes** (`dims=[0]`) en Sagital.
- **Intensidad y caché RAM:** recorte por serie a percentiles `[p1, p99]`, reescalado bilineal y guardado en `uint8` (`CACHE_IMG = 336`, `CACHE_FRACTION = 0.45`, tope `CACHE_BUDGET_MAX_GB = 24.0`).

> *→ Continúa en Nivel 3: [3.1 Geometría DICOM LPS, criterio de Nyquist y cuantización](#31-geometría-dicom-lps-criterio-de-nyquist-y-cuantización).*

---

## 2.2 Pipeline NLP, etiquetas suaves y validación sin fugas

### Estrategia de supervisión y pesos
1. **Estudios *Gold* (`train.csv`, `58` estudios):** etiquetas binarias de radiólogos con peso fijo **`3.0`**.
2. **Etiquetas LLM (`report_labels_v2.csv`, `4.406 / 4.407` estudios):** probabilidades y confianza por estudio/patología convertidas a un peso dinámico en `[0.25, 1.0]`:

   $$W = 0.25 + 0.75 \cdot \text{conf}$$

   > **Leyenda:** $W$ peso final del ejemplo en la pérdida (rango `[0.25, 1.0]`); $\text{conf} \in [0, 1]$ confianza del LLM sobre esa etiqueta; `0.25` suelo mínimo para no descartar ningún informe; `0.75` escala que lleva una confianza perfecta hasta peso `1.0` (frente a `3.0` en *Gold*).

3. **Extractor NLP léxico de respaldo** (incluido en los cuadernos `01`–`03` por si falta el CSV LLM):
   - Normalización Unicode `NFKD` y división inteligente por cláusulas uniendo encabezados anatómicos.
   - Léxico multilingüe en **9 idiomas** (`en`, `es`, `fr`, `nl`, `de`, `tr`, `hr/sr/bs`, `el`, `bg/ru`).
   - Detección por contexto de **negación**, **normalidad**, **incertidumbre**, **severidad** y **trauma frente a patología degenerativa**, además de reglas cruzadas entre patologías (p. ej., artrosis global y sinovitis silente que hereda evidencia de derrame).

### Partición 5-Fold por `MD5(Report)`
En vez de un *split* aleatorio (que filtraría plantillas de informes repetidas entre *train* y *val*), el *fold* de cada estudio se determina de forma determinista con el *hash* MD5 del texto del informe:

```python
fold = int(hashlib.md5(report.encode()).hexdigest()[:8], 16) % 5
```

Esto genera los mismos **5 *folds* exactos** para los 30 modelos de Nivel 1 y para el Nivel 2:
- **Estudios totales por *fold*:** `{0: 881, 1: 834, 2: 937, 3: 885, 4: 870}` (suma = `4.407`).
- **Estudios *Gold* por *fold*:** `{0: 11, 1: 12, 2: 6, 3: 9, 4: 20}` (suma = `58`).

---

## 2.3 Las 3 familias de Nivel 1, `GeMPooling` y `SlotHead`

```mermaid
flowchart LR
    S["6 Slots anatómicos\n+ máscara binaria m ∈ {0,1}^6"] --> BB["Backbone compartido\n(DINOv2 / ResNet-200D / DenseNet-121 3D)"]
    BB --> V["Vectores por slot\n(768 / 2048 / 1024 dim)"]
    V --> SH["SlotHead\nAtención enmascarada por patología\n(H = 384, 12 consultas q_o)"]
    SH --> O["12 Logits\n(una puntuación por lesión)"]
```

| Arquitectura | Cuaderno | Enfoque | Entrada por *slot* | Dim. *slot* | *Fine-tuning* | *Batch* (efec.) | Épocas | LR *backbone* / *head* |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **DINOv2-Small** (`facebook/dinov2-small`) | `01_train_dinov2_25d.ipynb` | ViT 2.5D (`transformers`) | 3 cortes (RGB) | `768` (`CLS` + `GeM`) | Últimos `9` bloques + `layernorm` | `8` (`8`) | `15` | `1e-5` / `1e-3` |
| **ResNet-200D** (`resnet200d`) | `02_train_resnet200d_25d.ipynb` | CNN 2.5D (`timm`) | 3 cortes (RGB) | `2048` (`GeM`) | Completo | `4` (`8`, accum ×2) | `15` | `1e-5` / `1e-3` |
| **DenseNet-121 3D** (`DenseNet121`) | `03_train_densenet121_3d.ipynb` | CNN 3D (`MONAI`) | 9 cortes → `D=32` (1 canal) | `1024` (salida directa) | Completo (`TARGET_FOLD` modular) | `2` (`8`, accum ×4) | `10` | `2e-5` / `1e-3` |

**¿Por qué `2.5D` y `3D`?**
- En **2.5D**, metemos 3 cortes separados (el primero, el central y el último de la banda, índices `[0, 4, 8]` dentro de la caché de 9 cortes) en los canales R, G y B. Así reutilizamos *backbones* preentrenados en millones de fotografías (DINOv2 y ResNet-200D) capturando contexto espacial sin disparar la memoria GPU.
- En **3D**, DenseNet-121 aplica convoluciones volumétricas reales sobre 9 cortes consecutivos en escala de grises, interpolados en profundidad a **`D = 32`** para poder atravesar sus 5 reducciones espaciales ($2^5 = 32$) sin colapsar a tamaño cero.

**¿Por qué `GeMPooling` y `SlotHead`?**
- **`GeMPooling(p=3.0)`** es un punto intermedio aprendible entre *average pooling* (`p=1`, diluye lesiones pequeñas) y *max pooling* (`p→∞`, muy ruidoso). Permite destacar zonas lesionadas pequeñas (como un desgarro meniscal) sin perder estabilidad.
- **`SlotHead(hidden=384, p=0.3, prior=False)`** proyecta los 6 *slots* a `384` dimensiones, suma un *embedding* posicional que identifica qué ángulo es cada uno y aplica **atención cruzada enmascarada**: cada una de las 12 patologías tiene su propio vector de consulta (`q_o`) y pone un `-1e4` (probabilidad 0 tras `softmax`) a los *slots* que falten en ese paciente. (Existe una tabla opcional `SLOT_PRIOR_TABLE` con sesgo anatómico manual, pero se deja desactivada: `prior=False`.)

**Detalle de compatibilidad `transformers` v4 → v5:** al actualizarse la imagen Python de Kaggle a `transformers` v5, las capas internas de atención de DINOv2 cambiaron de nombre (`attention.attention.{query,key,value}` + `attention.output.dense` → `attention.{q_proj,k_proj,v_proj,o_proj}`). Los cuadernos `00` y `05` incluyen **`remap_dinov2_state_dict()`** (remapeo bidireccional automático) para cargar los mismos `.pth` en ambas versiones con error `0.00000`.

> *→ Continúa en Nivel 3: [3.2 Ecuaciones de los 3 backbones](#32-ecuaciones-de-los-3-backbones-de-nivel-1) y [3.3 `GeMPooling` y `SlotHead`](#33-gempooling-y-atención-enmascarada-en-slothead).*

---

## 2.4 Receta de entrenamiento de Nivel 1

Todas las ramas comparten una receta diseñada para datos médicos ruidosos y desbalanceados:

- **Pérdida:** `AsymmetricLoss(gamma_neg=3, gamma_pos=1, clip=0.0)` ponderada por la matriz `W` (`3.0` en *Gold*, `0.25 + 0.75 * conf` en LLM). Reduce el gradiente de los negativos «fáciles» (roces/sanos obvios) para que la red se concentre en casos difíciles y lesiones poco frecuentes.
- **Aumentos de datos estrictamente rígidos:** rotación `±8°`, *zoom-in* `+0–8 %` (con relleno de borde, **sin *zoom-out*** para no inventar tejido artificial en la fosa poplítea), traslación `±5 %` y ajuste de intensidad `±10 %`. **Sin *flips*** horizontales ni verticales, porque destruirían la normalización derecha→izquierda.
- **Optimizador y planificador:** `AdamW` con tasas de aprendizaje diferenciadas (baja para el *backbone* preentrenado, `100×` más alta para `SlotHead`), `weight_decay = 0.02` (`0.005` en DenseNet 3D) y `OneCycleLR(pct_start=0.10)`.
- **Estabilidad y memoria:** precisión mixta (`AMP` + `GradScaler`), acumulación de gradientes (manteniendo *batch* efectivo = `8` en las 3 familias), recorte de norma del gradiente (`max_norm = 5.0`) y **EMA (`0.999`)** sobre los pesos.
- **Selección de época y *early stopping*:** en cada época se evalúa `0.7 * annot_auc + 0.3 * holdout_auc` con `patience = 4`.
- **Huella sintética (*fingerprint*):** al guardar cada `.pth` se almacena la predicción sobre un tensor sintético fijo. En inferencia se recalcula y se comprueba que `max_diff ≈ 0.0` (esto garantiza que la arquitectura, la normalización y los pesos coinciden bit a bit con el entrenamiento).

> *→ Continúa en Nivel 3: [3.4 Función de pérdida, optimización y estabilidad](#34-función-de-pérdida-optimización-y-estabilidad-de-entrenamiento).*

---

## 2.5 Del Stacking v1 al Nivel 2 v2 y TTA físico

### ¿Qué cambió entre la versión antigua (v1) y la corregida (v2)?
1. **Regeneración limpia de OOF a 0 épocas (`00_regenerate_clean_oofs.ipynb`, Kaggle v4):**
   - Los CSV OOF antiguos tenían filas corruptas en ResNet-200D `r224` (*folds* 1–2), reduciendo el entrenamiento de XGBoost de `4.407` a `2.636` pacientes.
   - `03_train_densenet121_3d.ipynb` exportaba `pv` (última época) en lugar de la mejor época y guardaba con prefijo literal `dinov2_`. Además, `05` v9 aplicaba por error `(x - 0.45) / 0.225` sobre DenseNet 3D, que había entrenado en `[0, 1]`.
   - Se regeneraron las predicciones sobre los `4.407` estudios en `@torch.no_grad()`, logrando **`fingerprint max_diff = 0.00000` en los 30/30 checkpoints**.
2. **TTA físico sobre la caché única de 9 cortes:**
   - **Ramas 2.5D:** `0.40` sobre la ventana canónica `[0, 4, 8]` + `0.20` cada una en `[0, 3, 7]`, `[1, 5, 8]` y `[1, 4, 7]` (preservando el paso físico entre cortes).
   - **Ramas 3D:** `0.50` sobre `[0:9]` + `0.25` sobre `[0:8]` + `0.25` sobre `[1:9]`.
3. **Meta-modelos en espacio Z-Logit (`04_train_meta_xgboost.ipynb` v2):**
   - En vez de pasar `216` variables con mezclas entre las 12 clases a un `XGBoost` profundo (`max_depth=3`, `600` árboles) sobre `2.636` filas, el benchmark v2 compara modelos **calibrados y monotónicos** que operan solo sobre las 6 predicciones de la **propia patología** en espacio Z-Logit (media `0` y desviación `1` ajustadas **dentro de cada *fold*** para cero fuga de datos).

### Resultados verificados (4.407 estudios, 5 folds MD5)

| Rama / Meta-modelo | `1win` All / Gold | `TTA` All / Gold | Ganancia |
| :--- | :---: | :---: | :---: |
| `dino224` | `0.77932` / `0.77521` | `0.78662` / `0.78327` | `+0.0073` TTA |
| `dino336` *(mejor individual)* | `0.78842` / `0.78810` | **`0.79430`** / `0.78766` | `+0.0059` TTA |
| `res224` | `0.74359` / `0.72801` | `0.76067` / `0.74836` | **`+0.0171`** TTA |
| `res336` | `0.72855` / `0.70119` | `0.74267` / `0.70956` | **`+0.0141`** TTA |
| `dense224` | `0.70241` / `0.68764` | `0.70510` / `0.69213` | `+0.0027` TTA |
| `dense336` | `0.68747` / `0.66354` | `0.68945` / `0.66826` | `+0.0020` TTA |
| **Nivel 2 v1** (`XGBoost`, 216 *feats*, 2.636 est., 3 folds) | `0.76547` / `0.77870` *(n=40)* | — | — |
| Nivel 2 v2: `xgb_monotone` (`max_depth=2`, `mono=+1`) | — | `0.78132` / `0.75626` | `+0.0159` vs v1 |
| Nivel 2 v2: `zlogit_logreg_l2` (`C=0.05`) | — | `0.79406` / `0.78401` | `+0.0286` vs v1 |
| Nivel 2 v2: `hybrid_blend` (`0.50 LR + 0.35 Sx + 0.15 XGB`) | — | `0.79477` / `0.78446` | `+0.0293` vs v1 |
| **Nivel 2 v2: `zlogit_simplex_blend` (ganador)** | — | **`0.79594`** / **`0.78692`** | **`+0.0305` vs v1** |

**Contexto en Kaggle Leaderboard (cierre oficial: 22 de octubre de 2026):**
- **Stacking v11 (`notebook2414b9d250 | Version 11`, 2026-12-20, *after deadline*):** **Public `0.824` / Private `0.806`** — **récord personal en Public LB** (`+0.011` Public / `+0.012` Private respecto a v9, tras corregir `DenseNet3D`, regenerar OOF con TTA y usar `zlogit_simplex_blend`).
- Entrega inicial (`JavierHerreros`, 2026-08-17): Public `0.822` / **Private `0.808`**.
- Stacking v9 (`notebook2414b9d250 | Version 9`, 2026-11-18): Public `0.813` / Private `0.794` (antes de las correcciones).
- Referencia Top 10 oficial: `0.957–0.960` (las soluciones ganadoras usaron *Vision-LLM soft labels* leyendo imágenes e informes a la vez, ConvNeXt/MambaOut, cabezales MIL con *label-query* y pseudo-etiquetado).

> *→ Continúa en Nivel 3: [3.5 ROC AUC, espacio Z-Logit, TTA y Stacking v2](#35-roc-auc-espacio-z-logit-tta-y-stacking-v2) y [3.6 Diagnóstico matemático del Stacking v1](#36-diagnóstico-matemático-del-stacking-v1-y-huella-sintética).*

---

## 2.6 Ingeniería de inferencia offline en Kaggle

El cuaderno [`05_inference_submission.ipynb`](../notebooks/05_inference_submission.ipynb) debe terminar en **≤ 9 horas** con **GPU y sin Internet**:

1. **Dependencias 100 % locales:** instala `monai` desde `.whl` adjuntos (`pip install --no-index --find-links=...`), construye DINOv2 desde `config.json` con `AutoModel.from_config(...)` y ResNet-200D con `pretrained=False`.
2. **Filtrado estricto por prefijo:** históricamente los datasets de Kaggle `densenet` y `resnet` tuvieron sus `.pth` intercambiados; aunque el intercambio **ya se corrigió** en Kaggle y en los cuadernos `01`–`03`, el filtrado estricto por prefijo (`dinov2*`, `resnet*`, `densenet*`) se mantiene como salvaguarda defensiva.
3. **Procesamiento por bloques y caché única:** ordena las cabeceras DICOM de *test* **una sola vez**, procesa en bloques de `CHUNK_STUDIES = 1200` con presupuesto de seguridad `TIME_BUDGET = 8.5 * 3600`, construye **una única caché de 9 cortes** (`336×336` `uint8`) compartida entre ramas 2.5D y 3D (con `torch.load(..., weights_only=False)` por el *fingerprint* NumPy en PyTorch 2.6+) y libera RAM entre fases.
4. **Respaldos en capas:** escribe un `submission.csv` neutro (`0.5`) al principio para evitar fallos sin archivo; soporta tanto *bundles* v2 como v1 y dispone de `weighted_zlogit_fallback` si faltase el *bundle*; finalmente exporta `rank(pct=True)` por columna.

---

# Nivel 3 — Avanzado *(Formulación matemática completa y algoritmos)*

*← Viene de Niveles 1 y 2. Esta sección formaliza todas las transformaciones geométricas, arquitecturas neuronales, objetivos de optimización, pruebas estadísticas y diagnósticos del repositorio.*

## 3.1 Geometría DICOM LPS, criterio de Nyquist y cuantización

### Ordenamiento espacial a lo largo de la normal del plano
En el sistema de referencia **LPS** (*Left–Posterior–Superior*, en milímetros), cada corte DICOM aporta su esquina superior izquierda $\mathbf{p} \in \mathbb{R}^3$ (`ImagePositionPatient`) y los cosenos directores unitarios de fila y columna $\hat{\mathbf{r}}_x, \hat{\mathbf{r}}_y \in \mathbb{R}^3$ (`ImageOrientationPatient`). La normal del plano y el escalar de ordenamiento son:

$$\hat{\mathbf{n}} = \hat{\mathbf{r}}_x \times \hat{\mathbf{r}}_y, \qquad k = \mathbf{p} \cdot \hat{\mathbf{n}}$$

> **Leyenda:** $\mathbf{p}$ esquina superior izquierda del corte en mm (`ImagePositionPatient`); $\hat{\mathbf{r}}_x, \hat{\mathbf{r}}_y$ vectores unitarios de fila y columna (`ImageOrientationPatient`); $\times$ producto vectorial que da la normal unitaria $\hat{\mathbf{n}}$ perpendicular al corte; $\cdot$ producto escalar que proyecta $\mathbf{p}$ sobre $\hat{\mathbf{n}}$; $k$ posición real (en mm) a lo largo de la pila para ordenar las capas.

Ordenar de forma creciente por $k$ produce una secuencia espacialmente monótona independientemente del nombre de archivo (`SOPInstanceUID`).

### Inferencia geométrica de lateralidad
Con espaciados de píxel $(\Delta_r, \Delta_c)$ (`PixelSpacing`, mm/píxel) y dimensiones de matriz $(N_r, N_c)$, el centro anatómico del corte en LPS es:

$$\mathbf{c} = \mathbf{p} + \hat{\mathbf{r}}_x \,\Delta_c \frac{N_c}{2} + \hat{\mathbf{r}}_y \,\Delta_r \frac{N_r}{2}$$

Sea $\tilde{c}_x = \operatorname{mediana}(c_x)$ a través de las series del estudio. Si falta la etiqueta `Laterality` y $|\tilde{c}_x| \ge 20.0\text{ mm}$:

$$\text{side} = \begin{cases} \text{R (derecha)} & \text{si } \tilde{c}_x < 0 \\ \text{L (izquierda)} & \text{si } \tilde{c}_x > 0 \end{cases}$$

> **Leyenda:** $\mathbf{c}$ coordenada 3D del centro del corte en LPS; $\Delta_c, \Delta_r$ tamaño físico de píxel en columna y fila (`PixelSpacing`, mm/px); $N_c, N_r$ ancho y alto en píxeles (dividir por 2 lleva de la esquina $\mathbf{p}$ al centro); $\tilde{c}_x$ mediana entre series de la coordenada izquierda–derecha (evita series atípicas); $|\cdot|$ valor absoluto que exige estar a $\ge 20\text{ mm}$ del centro del imán para asignar `R` o `L` sin dudas.

Para mapear rodillas derechas al marco canónico izquierdo (preservando orientación medial/lateral), se aplica una reflexión en el eje anatómico *Left–Right*: espejo en columna (`dims=[-1]`) para planos coronal y axial, e inversión del eje de profundidad (`dims=[0]`) para el plano sagital.

### Criterio de Nyquist y cuantización `[p1, p99]`
Dado un recorte físico central $L = 130.0\text{ mm}$ reescalado a $P \times P$ píxeles, el paso efectivo es $s_{\text{eff}} = L / P$. Según el teorema de muestreo de Nyquist–Shannon, para resolver un detalle estructural de tamaño mínimo $d$ (p. ej., un desgarro meniscal de $d \approx 1\text{ mm}$) se requiere:

$$s_{\text{eff}} \le \frac{d}{2} = 0.5\text{ mm/px}$$

- Para $P = 224$: $s_{\text{eff}} = 130 / 224 = 0.580\text{ mm/px}$ (no satisface $0.5\text{ mm}$); parche ViT-14 $= 14 \times 0.580 = 8.12\text{ mm}$.
- Para $P = 336$: $s_{\text{eff}} = 130 / 336 = 0.387\text{ mm/px} \le 0.5\text{ mm}$ (cumple Nyquist); parche ViT-14 $= 14 \times 0.387 = 5.42\text{ mm}$.

La cuantización por serie transforma cada intensidad bruta $I$ en un entero `uint8` mediante recorte robusto entre los percentiles $p_1$ y $p_{99}$:

$$I_q = \operatorname{round}\!\left(255 \cdot \operatorname{clip}\!\left(\frac{I - p_1}{\max(p_{99} - p_1,\, \varepsilon)},\, 0,\, 1\right)\right) \in \{0,\dots,255\}$$

> **Leyenda:** $L = 130.0\text{ mm}$ lado del recorte físico; $P$ tamaño en píxeles (`224` o `336`); $s_{\text{eff}} = L/P$ milímetros que representa cada píxel; $d$ tamaño mínimo del detalle a detectar (~`1 mm` en menisco); $I$ intensidad DICOM original; $I_q$ valor cuantizado en `uint8`; $p_1, p_{99}$ percentiles 1 y 99 (eliminan *outliers* extremos); $\varepsilon$ constante mínima (evita división por 0); $\operatorname{clip}$ acota al rango `[0, 1]`; $\operatorname{round}$ redondea al entero más cercano.

---

## 3.2 Ecuaciones de los 3 *backbones* de Nivel 1

### 3.2.1 DINOv2-Small (Vision Transformer 2.5D)
Una entrada de *slot* normalizada $\mathbf{X} \in \mathbb{R}^{3 \times P \times P}$ (3 cortes como canales RGB con media/desviación ImageNet) se divide en $N = (P/14)^2$ parches no solapados ($256$ para `r224`, $576$ para `r336`), se proyecta linealmente a $D = 384$, se antepone un *token* $\mathbf{z}_{\text{CLS}}$ y se suman *embeddings* posicionales $\mathbf{E}_{\text{pos}}$.

En cada uno de los `12` bloques Transformer (con los últimos `9` + `layernorm` descongelados), la autoatención multi-cabeza (*MHSA*) calcula por cabeza:

$$\operatorname{Attn}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V, \qquad Q = ZW_Q,\; K = ZW_K,\; V = ZW_V$$

Tras el último bloque ($\mathbf{Z}^{(12)} = [\mathbf{z}_{\text{CLS}}, \mathbf{Z}_{\text{patch}}]$), el descriptor de *slot* concatena el *token* global y el *GeM pooling* espacial de los parches:

$$\mathbf{x}_s = \left[\mathbf{z}_{\text{CLS}} \;\|\; \operatorname{GeM}(\mathbf{Z}_{\text{patch}})\right] \in \mathbb{R}^{768}$$

> **Leyenda:** $\mathbf{X}$ imagen 2.5D de un *slot* ($3 \times P \times P$); $N=(P/14)^2$ n.º de parches; $D=384$ dimensión interna; $Z$ matriz de *tokens* de entrada al bloque; $W_Q, W_K, W_V$ matrices aprendibles que proyectan $Z$ en consultas $Q$ (qué busco), claves $K$ (qué ofrezco) y valores $V$ (qué información aporto); $\top$ traspuesta (para medir similitud entre $Q$ y $K$); $d_k$ dimensión por cabeza ($\sqrt{d_k}$ evita que $\operatorname{softmax}$ se sature); $\mathbf{z}_{\text{CLS}} \in \mathbb{R}^{384}$ *token* resumen global; $\mathbf{Z}_{\text{patch}}$ *tokens* espaciales de los parches; $\|$ concatenación; $\mathbf{x}_s \in \mathbb{R}^{768}$ vector final del *slot*.

### 3.2.2 ResNet-200D (CNN profunda 2.5D)
Reemplaza el *stem* $7\times 7$ clásico por un *deep stem* de tres convoluciones $3\times 3$ y añade un *AvgPool* $2\times 2$ antes de la proyección $1\times 1$ en los atajos con *downsample* (variante *D* de He et al.) para evitar perder información espacial. Cada bloque *bottleneck* residual sigue:

$$\mathbf{y} = \sigma\!\left(\mathcal{F}(\mathbf{x}; \{W_i\}) + W_s\,\mathbf{x}\right)$$

donde $\mathcal{F}$ encadena convoluciones $1\times 1 \to 3\times 3 \to 1\times 1$ con `BatchNorm` y `ReLU`. El mapa final $\mathbf{F} \in \mathbb{R}^{2048 \times H' \times W'}$ se aplana espacialmente y se agrega por *GeM pooling*:

$$\mathbf{x}_s = \operatorname{GeM}\!\left(\operatorname{reshape}(\mathbf{F},\, [2048, H'W'])\right) \in \mathbb{R}^{2048}$$

> **Leyenda:** $\mathbf{x}$ entrada al bloque residual; $\mathcal{F}(\mathbf{x};\{W_i\})$ rama convolucional con pesos $W_i$ (aprende el cambio o *residuo*); $W_s\,\mathbf{x}$ atajo (*skip connection*) que adapta tamaño/canales para sumar sin perder señal en 200 capas; $\sigma$ activación `ReLU` final; $\mathbf{y}$ salida del bloque; $\mathbf{F}$ mapa final de `2048` canales con alto $H'$ y ancho $W'$; $\mathbf{x}_s$ descriptor del *slot* tras resumir el plano espacial $H'W'$.

### 3.2.3 DenseNet-121 3D (MONAI, CNN volumétrica)
Recibe un volumen $\mathbf{V} \in [0, 1]^{1 \times D_0 \times P \times P}$ con $D_0 = 9$ cortes en escala de grises (sin normalización ImageNet). Debido a los 5 *downsamplings* factor $2$ de la red ($2^5 = 32$), se interpola trilinealmente en profundidad a $D = 32$:

$$\tilde{\mathbf{V}} = \operatorname{Interp}_{\text{trilinear}}(\mathbf{V},\, (32, P, P))$$

Dentro de cada bloque denso, cada capa $\ell$ recibe la concatenación por canales de **todos** los mapas previos:

$$\mathbf{x}_\ell = H_\ell\!\left([\mathbf{x}_0,\, \mathbf{x}_1,\, \dots,\, \mathbf{x}_{\ell-1}]\right)$$

> **Leyenda:** $\mathbf{V}$ volumen original de $D_0 = 9$ cortes en escala de grises (`[0, 1]`); $\tilde{\mathbf{V}}$ volumen re-muestreado a profundidad $D = 32$ ($2^5$, necesario para atravesar 5 *downsamplings* sin colapsar); $\ell$ índice de capa dentro del bloque denso; $\mathbf{x}_0,\dots,\mathbf{x}_{\ell-1}$ salidas de todas las capas anteriores; $[\cdot,\dots,\cdot]$ concatenación por canales (reutiliza rasgos 3D y facilita el gradiente); $H_\ell$ bloque compuesto `BN–ReLU–Conv3D` que genera $\mathbf{x}_\ell$.

donde $H_\ell = \operatorname{Conv3D}_{1\times 1\times 1} \to \operatorname{Conv3D}_{3\times 3\times 3}$ (precedidas por `BatchNorm3D` + `ReLU`). Esto maximiza la reutilización de gradientes y características volumétricas. La salida final es $\mathbf{x}_s \in \mathbb{R}^{1024}$ (nota de implementación: el atributo `self.gem = GeMPooling(p=3.0)` se conserva en `__init__` para compatibilidad estricta de `load_state_dict(..., strict=True)` con los checkpoints entrenados).

---

## 3.3 `GeMPooling` y atención enmascarada en `SlotHead`

### `GeMPooling`
Para un conjunto de $N$ activaciones $\{x_i\}_{i=1}^N$ por canal y parámetro aprendible $p$ (inicializado en $3.0$, acotado con $\epsilon = 10^{-6}$):

$$\operatorname{GeM}(\{x_i\}) = \left(\frac{1}{N}\sum_{i=1}^{N} \max(x_i, \epsilon)^p\right)^{1/p}$$

> **Leyenda:** $N$ n.º de posiciones espaciales o parches por canal; $x_i$ activación en la posición $i$; $\epsilon = 10^{-6}$ piso positivo (evita raíces o potencias indefinidas con ceros/negativos); $p$ exponente entrenable (iniciado en `3.0`) que regula cuánto pesan los picos de lesión frente al promedio global.

Interpola de forma diferenciable entre media aritmética ($p = 1$) y máximo ($p \to \infty$).

### `SlotHead` (`H = 384`, `12` patologías, `S = 6` *slots*)
Dada la representación $\mathbf{x}_{b,s} \in \mathbb{R}^{d}$ del estudio $b$ y *slot* $s$, con máscara binaria de presencia $m_{b,s} \in \{0, 1\}$:

1. **Proyección y codificación de *slot*:** $\mathbf{h}_{b,s} = \phi(\mathbf{x}_{b,s}) + \mathbf{e}_s \in \mathbb{R}^{H}$, donde $\phi$ es `LayerNorm → Linear(d, H) → GELU → Dropout` y $\mathbf{e}_s$ es el *embedding* aprendido del *slot*.
2. **Puntuación de atención (`einsum("bsh,oh->bos", H, Q)`):** con consultas aprendidas $\mathbf{q}_o \in \mathbb{R}^{H}$ para cada patología $o \in \{1,\dots,12\}$:

   $$u_{b,o,s} = \frac{\mathbf{h}_{b,s} \cdot \mathbf{q}_o}{\sqrt{H}} + \begin{cases} 0 & m_{b,s} = 1 \\ -10^4 & m_{b,s} = 0 \end{cases}$$

   $$\alpha_{b,o,s} = \frac{\exp(u_{b,o,s})}{\sum_{s'=1}^{6} \exp(u_{b,o,s'})}$$

   *(Opcionalmente, si `prior=True`, se suma un sesgo escalar desde `SLOT_PRIOR_TABLE`; en los modelos entrenados está desactivado.)*
3. **Agregación (`einsum("bos,bsh->boh", A, H)`) y proyección final:**

   $$\mathbf{c}_{b,o} = \operatorname{Dropout}_{0.3}\!\left(\sum_{s=1}^{6} \alpha_{b,o,s}\,\mathbf{h}_{b,s}\right), \qquad \ell_{b,o} = \mathbf{c}_{b,o} \cdot \mathbf{w}_o + b_o$$

> **Leyenda:** $b$ índice del estudio en el *batch*; $s\in\{1,\dots,6\}$ índice del *slot*; $o\in\{1,\dots,12\}$ índice de la patología; $d$ dimensión del *backbone* (`768`/`2048`/`1024`); $H=384$ dimensión común oculta; $\mathbf{x}_{b,s}$ vector del *slot*; $\phi$ proyección `LayerNorm→Linear→GELU→Dropout`; $\mathbf{e}_s$ *embedding* que identifica qué plano/contraste es el *slot*; $\mathbf{h}_{b,s}$ *slot* proyectado; $m_{b,s}$ máscara (`1` si existe, `0` si falta); $\mathbf{q}_o$ consulta aprendida por patología; $u_{b,o,s}$ afinidad patología–*slot* (`-10^4` anula *slots* ausentes); $\alpha_{b,o,s}$ peso de atención ($\sum_s \alpha = 1$); $\mathbf{c}_{b,o}$ resumen visual específico de la lesión; $\mathbf{w}_o, b_o$ pesos y sesgo lineales que producen el *logit* final $\ell_{b,o}$.

---

## 3.4 Función de pérdida, optimización y estabilidad de entrenamiento

### `AsymmetricLoss` ponderada por calidad de etiqueta
Sea $p = \sigma(\ell)$ la probabilidad predicha, $y \in [0, 1]$ la etiqueta objetivo y $W_{i,j}$ el peso del ejemplo (`3.0` en *Gold*, $0.25 + 0.75\cdot\text{conf}_{i,j}$ en LLM). Con `gamma_neg` $\gamma_- = 3$, `gamma_pos` $\gamma_+ = 1$ y `clip` $c = 0$:

$$\mathcal{L}_{i,j} = -\,W_{i,j} \left[ y\,(1 - p)^{\gamma_+}\log(p) + (1 - y)\,p_m^{\gamma_-}\log(1 - p_m) \right], \qquad p_m = \max(p - c,\, 0)$$

> **Leyenda:** $i, j$ índices de estudio y patología; $\mathcal{L}_{i,j}$ pérdida resultante; $W_{i,j}$ peso por calidad de etiqueta (`3.0` *Gold*, dinámico LLM); $y\in[0,1]$ etiqueta objetivo; $\ell$ *logit* de salida y $p=\sigma(\ell)$ su probabilidad; $\gamma_+=1$ y $\gamma_-=3$ exponentes focales asimétricos (atenúan negativos fáciles cuando $p$ es bajo); $c=0$ umbral de recorte opcional que define la probabilidad desplazada $p_m$.

El factor $p^3$ suprime fuertemente los negativos fáciles ($p \ll 1$), concentrando la actualización de gradientes en falsos positivos y lesiones poco prevalentes.

### `AdamW`, acumulación de gradientes, *clipping* y EMA
- **`AdamW` (decaimiento de pesos desacoplado):** a diferencia de L2 clásico dentro del gradiente adaptativo, aplica la contracción directamente sobre los parámetros:

  $$\theta_{t+1} = \theta_t - \eta_t\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} + \lambda\,\theta_t\right)$$

- **Acumulación de gradientes:** dividir $\mathcal{L}/K$ durante $K$ micro-*batches* produce exactamente el mismo gradiente esperado que un *batch* efectivo $B_{\text{eff}} = K \cdot B$ (`8` en las 3 arquitecturas), cabiendo en 16 GB de VRAM.
- **Precisión mixta (`AMP` + `GradScaler`):** multiplica la pérdida por un factor dinámico $S$ en FP16 para evitar *underflow* en los gradientes, revirtiendo el escalado antes del recorte de norma $\ell_2$: $\mathbf{g} \leftarrow \mathbf{g}\cdot\min\!\left(1,\, \frac{5.0}{\|\mathbf{g}\|_2 + \varepsilon}\right)$.
- **`OneCycleLR(pct_start=0.10)`:** calentamiento rápido durante el 10 % inicial del entrenamiento seguido de decaimiento coseno hasta un valor mínimo.
- **EMA (*Exponential Moving Average*):** mantiene una sombra suave de los pesos que reduce la varianza en validación:

  $$\theta_{\text{EMA}}^{(t)} = 0.999\,\theta_{\text{EMA}}^{(t-1)} + 0.001\,\theta^{(t)}$$

  > **Leyenda:** $\theta_t$ pesos del modelo en el paso $t$; $\eta_t$ tasa de aprendizaje actual (*OneCycleLR*); $\hat{m}_t, \hat{v}_t$ media móvil y varianza corregidas del gradiente (`Adam`); $\varepsilon$ evita división por 0; $\lambda$ *weight decay* desacoplado; $K$ pasos de acumulación con micro-*batch* $B$ para lograr $B_{\text{eff}} = K \cdot B$; $S$ factor dinámico de `GradScaler` (evita *underflow* en FP16); $\mathbf{g}$ vector de gradientes y $\|\mathbf{g}\|_2$ su norma euclídea (limitada a `5.0`); $\theta_{\text{EMA}}^{(t)}$ pesos suavizados por media móvil exponencial.

---

## 3.5 ROC AUC, espacio Z-Logit, TTA y Stacking v2

### ROC AUC como estadístico de Mann–Whitney–Wilcoxon
Para una clase con conjunto de positivos $\mathcal{P}$ y negativos $\mathcal{N}$ y puntuaciones $s(\cdot)$:

$$\operatorname{AUC} = \frac{1}{|\mathcal{P}|\,|\mathcal{N}|} \sum_{i \in \mathcal{P}} \sum_{j \in \mathcal{N}} \left(\mathbf{1}[s_i > s_j] + \tfrac{1}{2}\mathbf{1}[s_i = s_j]\right)$$

> **Leyenda:** $\mathcal{P}, \mathcal{N}$ conjuntos de estudios positivos y negativos de una clase; $|\cdot|$ cardinalidad (n.º de elementos); $s_i, s_j$ puntuaciones predichas al positivo $i$ y al negativo $j$; $\mathbf{1}[\cdot]$ función indicadora (`1` si la comparación se cumple, `0` si no; los empates valen `1/2`).

Esta identidad demuestra dos propiedades clave: (1) el AUC es **invariante a cualquier transformación estrictamente creciente** (por eso `rank(pct=True)` en una sola columna conserva exactamente el AUC), y (2) al **promediar** varios modelos o columnas, una transformación previa monótona no lineal (como *rank* o *logit*) **sí** cambia el orden relativo.

### TTA con invarianza de paso físico
Con la caché de `9` cortes índices $\{0,\dots,8\}$:
- **Ramas 2.5D:** el *stride* canónico de `[0, 4, 8]` es $4$ (equivalente a la mitad de la banda). El TTA combina:

  $$p_{\text{TTA}}^{2.5\text{D}} = 0.40\,p_{[0,4,8]} + 0.20\,p_{[0,3,7]} + 0.20\,p_{[1,5,8]} + 0.20\,p_{[1,4,7]}$$

- **Ramas 3D:**

  $$p_{\text{TTA}}^{3\text{D}} = 0.50\,p_{[0:9]} + 0.25\,p_{[0:8]} + 0.25\,p_{[1:9]}$$

> **Leyenda:** $p_{[a,b,c]}$ predicción 2.5D usando los 3 cortes de índices $a, b, c$ (mismo paso físico); $p_{[a:b]}$ predicción 3D usando el bloque contiguo de cortes de $a$ a $b-1$; los coeficientes (`0.40/0.20` en 2.5D y `0.50/0.25` en 3D) son los pesos de promedio, priorizando la vista central/completa y sumando `1.0`.

### Transformación al espacio Z-Logit (sin fuga de datos)
Para cada modelo $m \in \{1,\dots,M\}$ ($M = 6$) y patología $o$, primero aplicamos el *logit* acotado y luego estandarizamos usando **únicamente** $(\mu_{m,o}^{(f)}, \sigma_{m,o}^{(f)})$ del conjunto de entrenamiento del *fold* $f$:

$$\operatorname{logit}(p) = \ln\!\left(\frac{\tilde{p}}{1 - \tilde{p}}\right), \qquad \tilde{p} = \operatorname{clip}(p, \varepsilon, 1 - \varepsilon), \qquad z_{m,o} = \frac{\operatorname{logit}(p_{m,o}) - \mu_{m,o}^{(f)}}{\sigma_{m,o}^{(f)}}$$

> **Leyenda:** $m\in\{1,\dots,M\}$ rama base ($M=6$); $o$ patología; $f$ *fold*; $\tilde{p}$ probabilidad acotada por $\varepsilon$ (evita $\ln 0$ o $\ln\infty$); $\ln$ logaritmo neperiano (convierte probabilidades en *log-odds* aditivos); $\mu_{m,o}^{(f)}, \sigma_{m,o}^{(f)}$ media y desviación típicas ajustadas **solo** en *train* del *fold* $f$ (sin fuga de datos); $z_{m,o}$ puntuación estandarizada comparable entre arquitecturas.

Este espacio elimina diferencias de calibración/temperatura entre DINOv2, ResNet-200D y DenseNet 3D y coloca todas las salidas en una escala aditiva gaussiana ideal para combinaciones lineales.

### Los 4 candidatos de Nivel 2 v2 (`04_train_meta_xgboost.ipynb`)

1. **Ganador — `zlogit_simplex_blend` (optimización convexa en el símplex $\Delta^{M-1}$):**
   Para cada patología $o$ y *fold* $f$, resuelve con **SLSQP** (`maxiter = 200`):

   $$\min_{\mathbf{w} \in \Delta^{M-1}} \frac{\sum_{i} W_i\,\operatorname{BCE}\!\left(y_i,\, \sigma(\mathbf{z}_i^\top \mathbf{w})\right)}{\sum_{i} W_i} + \lambda\,\|\mathbf{w} - \mathbf{w}_0\|_2^2$$

   > **Leyenda:** $\mathbf{w}$ vector de pesos por modelo dentro del símplex $\Delta^{M-1}$ ($w_m \ge 0$, $\sum_m w_m = 1$, impide signos negativos); $W_i$ peso del estudio (*Gold*/LLM); $y_i$ etiqueta; $\mathbf{z}_i$ vector de $M$ Z-Logits del estudio $i$; $\sigma(\cdot)$ sigmoide (vuelve a probabilidad); $\operatorname{BCE}$ entropía cruzada binaria; $\lambda=0.02$ fuerza de regularización L2 hacia el promedio uniforme $\mathbf{w}_0 = \frac{1}{M}\mathbf{1}$ (evita sobreajuste).

   sujeto a $w_m \ge 0$ y $\sum_{m=1}^{M} w_m = 1$, con $\lambda = 0.02$ y $\mathbf{w}_0 = \frac{1}{M}\mathbf{1}$. Al ser no negativo, normalizado y regularizado hacia el promedio equilibrado, **no puede invertir signos** ni sobreajustar a las pocas etiquetas *Gold*.
2. **`zlogit_logreg_l2`:** regresión logística binaria con penalización L2 (`C = 0.05`) sobre los 6 Z-Logits de la propia clase.
3. **`xgb_monotone`:** `XGBoost` fuertemente regularizado (`n_estimators=400`, `max_depth=2`, `lr=0.02`, `reg_alpha=2.0`, `reg_lambda=10.0`) usando `12` variables de la propia clase con **restricciones monótonas** (`monotone_constraints=+1`): si todas las puntuaciones base suben ($x_A \le x_B$), el árbol garantiza $\hat{y}(x_A) \le \hat{y}(x_B)$. En cada división, XGBoost maximiza la ganancia de 2.º orden:

   $$\mathcal{G} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda_{\text{reg}}} + \frac{G_R^2}{H_R + \lambda_{\text{reg}}} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda_{\text{reg}}}\right] - \gamma$$

   donde $G = \sum g_i$ y $H = \sum h_i$ son las sumas de gradientes y hessianos de la pérdida logística.
4. **`hybrid_blend`:** combinación fija en espacio *logit*: $z_h = 0.50\,\operatorname{logit}(p_{\text{LR}}) + 0.35\,\operatorname{logit}(p_{\text{Sx}}) + 0.15\,\operatorname{logit}(p_{\text{XGB}})$.

> **Leyenda:** $x_A, x_B$ vectores de entrada y $\hat{y}$ predicción (la restricción monótona obliga a que más señal nunca baje la predicción); $\mathcal{G}$ ganancia de dividir un nodo en hijo izquierdo ($L$) y derecho ($R$); $g_i, h_i$ primera y segunda derivadas de la pérdida por muestra; $\lambda_{\text{reg}}$ penalización L2 sobre hojas (`reg_lambda=10.0`); $\gamma$ coste mínimo para crear una división; $z_h$ *logit* final híbrido que mezcla Regresión Logística (`LR`), Simplex (`Sx`) y XGBoost monótono (`XGB`).

---

## 3.6 Diagnóstico matemático del Stacking v1 y huella sintética

¿Por qué el Stacking v1 (`0.76547` OOF; `0.794` Private en v9) quedó **por debajo** de la mejor rama individual (`dino336` + TTA = `0.79430` OOF)? Cuatro fenómenos matemáticos lo explican con exactitud:

1. **Desplazamiento de distribución en `DenseNet3DModel`:** entrenar en $x \in [0, 1]$ e inferir con $\hat{x} = (x - 0.45)/0.225$ transforma la entrada a $[-2.0, +2.44]$, desplazando la media en $-2\sigma$ y amplificando la varianza por $4.44\times$ antes de la primera `Conv3D`/`BatchNorm3D`.
2. **Discretización escalonada y sobreajuste inter-clase:** un árbol de profundidad `3` con `216` variables (incluidas probabilidades de las *otras* 11 patologías) y solo `2.636` filas aproxima una superficie suave de *log-odds* mediante funciones escalón. En una métrica de ranking como el AUC, los **empates locales** y las **correlaciones espurias del texto** (`report_labels_v2.csv`) destruyen pares $(i \in \mathcal{P}, j \in \mathcal{N})$. Además, podía violar la monotonicidad: dar menor probabilidad al paciente con mayor señal en DINOv2.
3. ***Rank shift* y pérdida de *folds*:** el `inner join` redujo los *folds* de ResNet-200D `r224` a solo 3 *folds* válidos (`2.636` pacientes). Al re-calcular `rank(pct=True)` sobre un subconjunto distinto al *test*, las colas de la distribución se desplazan.
4. **OOF de última época y falta de TTA:** los OOF de DenseNet 3D guardaban `pv` (última época sobreajustada) en lugar de la mejor época, y la inferencia v9 solo evaluaba una ventana de 3 cortes.

**Verificación por huella sintética (*fingerprint*):** al guardar cada `.pth` se evalúa un tensor determinista $\mathbf{X}_{\text{fp}}$ y se almacena $\mathbf{y}_{\text{fp}} = f_\theta(\mathbf{X}_{\text{fp}})$. En la regeneración `rsna-knee-oof-regeneration` v4 (con `DenseNet3DModel` corregido y `remap_dinov2_state_dict`), los **30/30 checkpoints** verificaron:

$$\max_j \left|\, f_{\hat{\theta}}(\mathbf{X}_{\text{fp}})_j - y_{\text{fp},j} \,\right| = 0.00000$$

> **Leyenda:** $x$ entrada normalizada en `[0, 1]` y $\hat{x}$ entrada desplazada por error en v9; $\mathbf{X}_{\text{fp}}$ tensor sintético determinista de prueba; $f_\theta$ red original al entrenar y $f_{\hat{\theta}}$ red recargada en inferencia; $y_{\text{fp},j}$ salida de referencia para la patología $j$; $\max_j |\cdot|$ mayor discrepancia absoluta entre las 12 clases (`0.00000` certifica equivalencia exacta).

Esto certifica numéricamente que el grafo de cómputo, los nombres de capa y la normalización en inferencia son **idénticos** a los de entrenamiento.

---

## Anexo A — Mapa de los cuadernos del repositorio

| Cuaderno | Nivel del *pipeline* | Rol exacto | Conceptos clave de esta guía |
| :--- | :--- | :--- | :--- |
| [`00_regenerate_clean_oofs.ipynb`](../notebooks/00_regenerate_clean_oofs.ipynb) | Puente (0 épocas) | Regenera OOF limpios (`4.407` est.) con TTA y `fingerprint = 0.0` | `remap_dinov2_state_dict`, TTA, caché única 9 cortes |
| [`01_train_dinov2_25d.ipynb`](../notebooks/01_train_dinov2_25d.ipynb) | Nivel 1 | Entrena DINOv2-Small 2.5D (`r224`/`r336`, 5 folds) | ViT, MHSA, `GeM`, `SlotHead`, `AsymmetricLoss`, NLP |
| [`02_train_resnet200d_25d.ipynb`](../notebooks/02_train_resnet200d_25d.ipynb) | Nivel 1 | Entrena ResNet-200D 2.5D (`r224`/`r336`, 5 folds) | *Deep stem*, bottleneck, acumulación ×2, EMA |
| [`03_train_densenet121_3d.ipynb`](../notebooks/03_train_densenet121_3d.ipynb) | Nivel 1 | Entrena DenseNet-121 3D MONAI (`TARGET_FOLD` modular) | Conv3D, conectividad densa, `D=32`, `self.gem` |
| [`04_train_meta_xgboost.ipynb`](../notebooks/04_train_meta_xgboost.ipynb) | Nivel 2 | Benchmark v2 en espacio Z-Logit (`xgb_meta_bundle.pkl`) | Z-Logit, SLSQP $\Delta^5$, LogReg L2, XGBoost monótono |
| [`05_inference_submission.ipynb`](../notebooks/05_inference_submission.ipynb) | Inferencia final | Entrega offline Kaggle (GPU, Internet OFF, ≤ 9h) | `.whl` offline, `CHUNK_STUDIES=1200`, respaldos |

---

## Anexo B — Comparativa patología a patología (Nivel 2 v2)

El ganador **`zlogit_simplex_blend`** (`0.79594` Macro AUC All) supera a la mejor rama individual (`dino336` + TTA = `0.79430`) en **8 de las 12 patologías**. A continuación se muestran los pesos medios aprendidos por SLSQP sobre los 5 *folds* (tomados directamente de `xgb_meta_bundle.pkl`):

| Patología | `dino336` TTA | `zlogit_simplex` | Δ AUC | Pesos medios `[dino224, dino336, res224, res336, dense224, dense336]` |
| :--- | :---: | :---: | :---: | :--- |
| `ACL` | `0.7752` | **`0.7821`** | `+0.0069` | `[0.263, 0.356, 0.301, 0.070, 0.009, 0.000]` |
| `MCL` | `0.7473` | `0.7431` | `-0.0042` | `[0.243, 0.377, 0.198, 0.100, 0.046, 0.036]` |
| `Medial Meniscus` | `0.7936` | **`0.7941`** | `+0.0005` | `[0.209, 0.470, 0.180, 0.141, 0.000, 0.000]` |
| `Lateral Meniscus` | `0.7567` | **`0.7582`** | `+0.0015` | `[0.243, 0.305, 0.190, 0.172, 0.072, 0.019]` |
| `Medial OA` | `0.8312` | `0.8278` | `-0.0034` | `[0.293, 0.574, 0.094, 0.039, 0.000, 0.000]` |
| `Lateral OA` | `0.7690` | **`0.7725`** | `+0.0035` | `[0.274, 0.365, 0.188, 0.173, 0.000, 0.000]` |
| `PF OA` | `0.7702` | **`0.7708`** | `+0.0006` | `[0.264, 0.439, 0.143, 0.153, 0.000, 0.000]` |
| `Effusion` | `0.8191` | **`0.8253`** | `+0.0062` | `[0.273, 0.335, 0.191, 0.108, 0.092, 0.001]` |
| `Synovitis` | `0.8306` | **`0.8417`** | `+0.0111` | `[0.293, 0.253, 0.253, 0.195, 0.006, 0.000]` |
| `Baker's` | `0.8061` | `0.8020` | `-0.0041` | `[0.400, 0.583, 0.017, 0.000, 0.000, 0.000]` |
| `Contusion` | `0.7903` | `0.7882` | `-0.0021` | `[0.406, 0.466, 0.090, 0.038, 0.000, 0.000]` |
| `Fracture` | `0.8422` | **`0.8456`** | `+0.0034` | `[0.428, 0.431, 0.141, 0.000, 0.000, 0.000]` |

> **Lectura intuitiva:** el optimizador aprende de forma automática qué familia aporta señal real en cada lesión. En **`Baker's`**, **`Medial OA`**, **`Contusion`** y **`Fracture`**, DINOv2 concentra entre el `86 %` y el `98 %` del peso; en cambio, **ResNet-200D** aporta entre el `30 %` y el `45 %` en **`Synovitis`**, **`ACL`**, **`Lateral Meniscus`** y **`Lateral OA`**, y **DenseNet-121 3D** contribuye señal complementaria en **`Effusion`** (`0.092`), **`Lateral Meniscus`** (`0.091` sumando `r224+r336`) y **`MCL`** (`0.082`).

---

## Anexo C — Glosario esencial

- **2.5D:** alimentar una red 2D con 3 cortes paralelos como si fueran los canales rojo, verde y azul.
- **AUC (ROC AUC):** probabilidad de puntuar más alto a un paciente positivo que a uno negativo tomados al azar.
- **DICOM:** estándar médico que une imagen y metadatos físicos/geométricos en un archivo `.dcm`.
- **EMA:** promedio móvil exponencial de los pesos para mejorar la generalización.
- **FatSat:** supresión de grasa en RM para hacer brillar el agua, el edema óseo y la inflamación.
- ***Fold* / OOF:** subconjunto de validación; *Out-Of-Fold* es la predicción sobre un estudio hecha por un modelo que no lo usó para entrenar.
- **LPS:** sistema anatómico 3D de coordenadas de la RM (*Left–Posterior–Superior*).
- **Símplex ($\Delta^{M-1}$):** conjunto de vectores de pesos no negativos que suman exactamente `1`.
- ***Slot*:** hueco fijo definido por plano anatómico + sensibilidad a líquido + supresión grasa.
- ***Stacking*:** entrenar un meta-modelo (Nivel 2) usando las predicciones OOF de varios modelos base (Nivel 1).
- **TTA:** promediar predicciones sobre múltiples vistas o ventanas desplazadas de la misma imagen al inferir.
- **Z-Logit:** transformar una probabilidad a *log-odds* y estandarizarla ($\mu=0,\sigma=1$) por *fold* antes de combinar modelos.

---

*Para la ficha técnica condensada de arquitectura y parámetros, consulta [`docs/arquitectura.md`](arquitectura.md). Para la vista general del repositorio, resultados en Kaggle y cita oficial, consulta [`README.md`](../README.md).*
