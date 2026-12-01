# Phasor por partícula: promedio ponderado y exclusión del borde

## Cambio

El clasificador usa un phasor por ROI. Antes era la **mediana** de `g` y `s` sobre todos
los píxeles. Ahora, por defecto, es el **promedio ponderado por intensidad** sobre la ROI
**sin 3 px de borde** (en partículas chicas la erosión se reduce para conservar al menos
8 px; si no se puede, se usa la ROI completa). La forma, la intensidad y la dispersión
intra-ROI se siguen midiendo sobre la ROI completa.

Opciones: `metodo_centro="media"|"mediana"` y `erosion_borde_px` en `extraer_features` y
`analizar_muestra`; `--metodo-centro` y `--erosion-borde-px` en la CLI. El método anterior
es `metodo_centro="mediana", erosion_borde_px=0`.

**Calibración y muestra deben medirse con las mismas opciones.** Una calibración armada
con la mediana tiene que recalcularse.

## Por qué

El promedio ponderado por intensidad equivale al phasor de la señal sumada de la ROI. La
mediana de phasores por píxel no es lineal en la señal y, con pocos fotones, queda
desplazada. El sesgo depende del número de fotones, así que una calibración brillante y
una muestra tenue quedarían corridas entre sí.

## Validación

`python ejemplos/validacion_centro_phasor.py`

### Pocos fotones (simulación de Poisson, 3 ns, ROI de 400 px, 100 repeticiones)

Sesgo del phasor por ROI, sin fondo:

| Fotones por píxel | Mediana | Media, ROI completa | Media sin borde |
|---|---|---|---|
| 2 | 0,102 | 0,004 | 0,005 |
| 5 | 0,035 | 0,001 | 0,001 |
| 20 | 0,009 | 0,001 | 0,001 |
| 100 | 0,002 | < 0,001 | 0,001 |

Referencia: la dispersión de los clusters sintéticos es 0,02, y la mediana del `.sdt` de
LAMAE es de 2 fotones por píxel.

**Costo de excluir el borde:** al usar menos píxeles, el desvío vuelve a un nivel similar
al de la mediana (0,040 con 2 fotones/px, contra 0,027 con la ROI completa). La ganancia
frente al método anterior es de sesgo, no de dispersión.

### Partículas en contacto (pipeline sintético, semillas 500–539)

Acierto sobre ROIs de polímero; diferencia pareada contra la mediana:

| Desajuste de envejecimiento | Mediana | Media, ROI completa | Media sin borde |
|---|---|---|---|
| 0 | 0,985 | 0,978 (−0,008 ± 0,003) | 0,984 (−0,001 ± 0,002) |
| 0,15 | 0,970 | 0,950 (−0,020 ± 0,005) | 0,970 (0,000 ± 0,003) |
| 0,20 | 0,918 | 0,906 (−0,012 ± 0,003) | 0,929 (+0,012 ± 0,005) |

El promedio sin excluir el borde **empeora** por la mezcla entre partículas en contacto.
Al excluir el borde se empata con la mediana, o se la supera con 0,20 de desajuste. En una
corrida aparte con las mismas semillas, la materia orgánica aceptada subió entre 0,5 y
1,4 puntos con el método nuevo.

### Fotones reales (`.sdt` de muestra de phasorpy, no son microplásticos)

`python ejemplos/validacion_fotones_reales.py`

Se descartan fotones al azar de adquisiciones reales (adelgazamiento binomial, 20
repeticiones) y se mide cuánto se aleja cada método de **su propio** valor con todos los
fotones. Medianas entre ROIs, como sesgo / desvío:

| Archivo | Fotones/px | Mediana | Media, ROI completa | Media sin borde |
|---|---|---|---|---|
| `tcspc.sdt` (3 ROIs, ~1400 px) | 2 | 0,143 / 0,022 | 0,005 / 0,014 | 0,002 / 0,016 |
| | 20 | 0,037 / 0,004 | 0,001 / 0,004 | 0,001 / 0,005 |
| `seminal_receptacle…sdt` (68 ROIs, ~300 px) | 2 | 0,109 / 0,029 | 0,004 / 0,024 | 0,008 / 0,046 |
| | 20 | 0,007 / 0,009 | 0,001 / 0,007 | 0,002 / 0,014 |

- El sesgo de la mediana con pocos fotones aparece también con datos reales.
- **En las ROIs chicas, excluir el borde casi duplica el desvío.** En el segundo archivo
  con 20 fotones/px, el error total (sesgo y desvío combinados en cuadratura) de «media
  sin borde» (0,014) es algo **peor** que el de la mediana (0,012). Con ROI completa es el
  menor (0,007).
- Con 20 repeticiones, el sesgo medido incluye ruido residual (del orden de desvío/√20).

Por lo tanto, la erosión conviene cuando hay partículas en contacto y suficientes fotones;
con partículas aisladas y pocos fotones es mejor `erosion_borde_px=0`. El valor por
defecto (3) se apoya solo en las imágenes sintéticas y queda **por confirmar**.

## Límites

- La erosión de 3 px se eligió probando 0–3 px sobre las semillas 100–129, con partículas
  sintéticas de 6–10 px de radio. Hay que revisarla con datos reales, donde el tamaño de
  partícula y el píxel son otros.
- Las imágenes sintéticas usan ruido de phasor independiente de la intensidad: no
  reproducen la estadística de fotones. Por eso cada efecto se midió por separado.
- La simulación de Poisson no incluye IRF ni ruido de oscuridad estructurado.
- Las cifras de `RESULTADOS_FASE2.md` a `RESULTADOS_FASE5.md` y de la tabla de
  `AUDITORIA.md` sobre imágenes se obtuvieron con la mediana. Las cifras de LAMAE que
  salen de `extraer_features` no se volvieron a calcular (los archivos no están en el
  repo).
