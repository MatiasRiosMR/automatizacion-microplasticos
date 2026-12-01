# FORMATO_DATOS.md — formatos de entrada y salida

## Entrada: calibración

### Opción A — CSV de coordenadas de phasor (recomendado para empezar)

Una fila por medición de polímero conocido. Columnas mínimas:

| Columna | Descripción |
|---|---|
| `polimero` | Código SPI: `PET`, `HDPE`, `PVC`, `LDPE`, `PP`, `PS` |
| `g_flim`, `s_flim` | Coordenadas de phasor FLIM (si hay modalidad temporal) |
| `g_esp`, `s_esp` | Coordenadas de phasor espectral (si hay modalidad λ-stack) |

Se aceptan solo FLIM, solo espectral, o las 4 columnas (fusión). Mínimo **2 filas por
polímero** (para estimar la covarianza del cluster). Los nombres de columna se pueden
cambiar al cargar (`Calibracion.cargar_phasores_csv(..., columnas=..., columna_etiqueta=...)`),
por lo que un CSV exportado de `napari-phasors` sirve directamente.

```python
from napari_mp_classifier import Calibracion
cal = Calibracion.cargar_phasores_csv(
    "datos/calibracion/phasores.csv",
    columnas=["g_flim", "s_flim", "g_esp", "s_esp"],
    columna_etiqueta="polimero",
)
```

### Preprocesamiento (compatibilidad con la muestra)

Dos columnas **opcionales y recomendadas** registran cómo se midió el phasor por partícula:

| Columna | Valores |
|---|---|
| `metodo_centro` | `media` o `mediana` |
| `erosion_borde_px` | entero ≥ 0 |

Cada una debe tener un único valor en todo el archivo. Si no coincide con las opciones
usadas en la muestra, el análisis **se detiene**; si falta, se muestra un aviso en la
consola, el plugin y el informe. Se conservan al guardar la calibración en `.json`. No
las escribas si no sabés cómo se hicieron las mediciones. Todavía no se verifican el
equipo, la excitación ni los detectores.

### Opción B — `.json`

El que escribe `Calibracion.guardar_json` (centroides, covarianzas, n y metadatos).

## Archivos crudos de microscopio

`io_crudo` convierte `.sdt` (Becker & Hickl; calibración con IRF o con referencia, ver
`CALIBRACION_FLIM.md`) y λ-stacks `.czi` (Zeiss, ≥ 3 canales equiespaciados) en phasores
por píxel. Hoy se usa **desde Python**: ni la CLI ni el plugin abren estos archivos.

## Entrada: muestra a clasificar

- **CLI:** `.npz` con `intensidad` y al menos un par `g_flim`/`s_flim` o `g_esp`/`s_esp`.
- **Plugin de napari:** capas de imagen con esos mismos canales.

## Salida

| Archivo | Contenido |
|---|---|
| `asignaciones.csv` | una fila por partícula: `id`, coordenadas de phasor, `polimero_predicho`, `score_rechazo` |
| `metricas_resumen.txt` | exactitud, precisión, recall, F1 (macro) + tablas |
| `metricas_por_clase.csv` | precisión / recall / F1 / soporte por polímero |
| `matriz_confusion.csv` | fila = verdad de terreno, columna = predicción |
| `phasores.png` | diagrama de phasores: clusters de referencia + partículas (Fase 3) |
| `overlay.png` | imagen de la muestra con ROIs delineadas y etiquetadas (Fase 3) |

`score_rechazo`: en `centroide`/`gmm`, d² de Mahalanobis al polímero asignado dividido por
su umbral; en `knn`, distancia media a los vecinos dividida por el umbral. Un valor mayor
que 1 es `no_clasificable`; `inf` indica un phasor inválido.
