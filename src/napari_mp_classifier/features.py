"""Extracción de features por ROI.

A partir de una imagen de ``labels`` (:mod:`napari_mp_classifier.segmentacion`) y de los
canales de la muestra (intensidad + coordenadas de phasor por píxel), calcula un
``DataFrame`` con una fila por ROI:

- **Phasor por ROI**: promedio ponderado por intensidad (por defecto) o mediana de
  ``g``/``s`` FLIM y/o espectral sobre el núcleo de la ROI (sin los píxeles del borde),
  vía :func:`phasorpy.phasor.phasor_center`. Es la feature que consume el clasificador.
- **Dispersión intra-ROI**: desvío de ``g``/``s`` dentro de la ROI — indicador de mezcla
  de materiales o de borde de contacto mal separado.
- **Intensidad**: total y media de Nile Red.
- **Forma** (``skimage.measure.regionprops``): área (px y µm²), excentricidad, solidez,
  extensión, relación de aspecto, perímetro, centroide.

:func:`matriz_features` arma el array ``X`` en el orden de columnas que espera
:class:`~napari_mp_classifier.clasificador.ClasificadorPhasor` para una modalidad dada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Features de forma / intensidad que devuelve :func:`extraer_features` (además del phasor).
COLUMNAS_FORMA: tuple[str, ...] = (
    "area_px",
    "area_um2",
    "intensidad_total",
    "intensidad_media",
    "excentricidad",
    "solidez",
    "extension",
    "relacion_aspecto",
    "perimetro",
    "centro_fila",
    "centro_col",
)

#: Columnas de phasor de cada modalidad, en el orden que usan calibración y clasificador.
COLUMNAS_POR_MODALIDAD: dict[str, tuple[str, ...]] = {
    "flim": ("g_flim", "s_flim"),
    "espectral": ("g_esp", "s_esp"),
    "fusion": ("g_flim", "s_flim", "g_esp", "s_esp"),
}


def modalidad_de_canales(canales) -> str:
    """Modalidad (``"flim"``, ``"espectral"`` o ``"fusion"``) según los pares disponibles.

    Parameters
    ----------
    canales : collection of str
        Nombres de los canales presentes.

    Raises
    ------
    ValueError
        Si no hay ningún par ``g``/``s`` completo.
    """
    tiene_flim = set(COLUMNAS_POR_MODALIDAD["flim"]) <= set(canales)
    tiene_esp = set(COLUMNAS_POR_MODALIDAD["espectral"]) <= set(canales)
    if tiene_flim and tiene_esp:
        return "fusion"
    if tiene_flim:
        return "flim"
    if tiene_esp:
        return "espectral"
    raise ValueError("Falta al menos un par completo de phasor: g_flim/s_flim o g_esp/s_esp.")


#: Métodos de :func:`extraer_features` para el centro de phasor de cada ROI.
METODOS_CENTRO: dict[str, str] = {"media": "mean", "mediana": "median"}

#: Píxeles mínimos que debe conservar el núcleo de una ROI para descartar su borde.
_MIN_PX_NUCLEO = 8


def _nucleo(mascara: np.ndarray, erosion_px: int) -> np.ndarray:
    """Quita ``erosion_px`` píxeles de borde a la máscara (recortada a su caja) de una ROI.

    En partículas chicas reduce la erosión hasta que queden al menos
    :data:`_MIN_PX_NUCLEO` píxeles; si ni con 1 px alcanza, devuelve la máscara entera.
    """
    from scipy.ndimage import binary_erosion

    for k in range(erosion_px, 0, -1):
        nucleo = binary_erosion(np.pad(mascara, 1), iterations=k)[1:-1, 1:-1]
        if nucleo.sum() >= _MIN_PX_NUCLEO:
            return nucleo
    return mascara


def _centro_phasor(
    intensidad: np.ndarray, g: np.ndarray, s: np.ndarray, metodo: str
) -> tuple[float, float]:
    """Centro ``(g, s)`` de un conjunto de píxeles (:func:`phasorpy.phasor.phasor_center`)."""
    from phasorpy.phasor import phasor_center

    finito = np.isfinite(g) & np.isfinite(s) & np.isfinite(intensidad)
    if not finito.any() or (metodo == "media" and intensidad[finito].sum() <= 0):
        return float("nan"), float("nan")

    _, g_c, s_c = phasor_center(
        intensidad[finito], g[finito], s[finito], method=METODOS_CENTRO[metodo]
    )
    return float(g_c), float(s_c)


def _dispersion(g: np.ndarray, s: np.ndarray) -> float:
    """Media de los desvíos de ``g`` y ``s`` sobre los píxeles con phasor finito."""
    finito = np.isfinite(g) & np.isfinite(s)
    if not finito.any():
        return float("nan")
    return float(np.mean([g[finito].std(), s[finito].std()]))


def extraer_features(
    labels: np.ndarray,
    intensidad: np.ndarray,
    *,
    g_flim: np.ndarray | None = None,
    s_flim: np.ndarray | None = None,
    g_esp: np.ndarray | None = None,
    s_esp: np.ndarray | None = None,
    escala_um_px: float | None = None,
    metodo_centro: str = "media",
    erosion_borde_px: int = 3,
) -> pd.DataFrame:
    """Calcula las features de cada ROI.

    Parameters
    ----------
    labels : numpy.ndarray of int, shape (alto, ancho)
        Segmentación (``0`` = fondo). Cada valor ``> 0`` es una ROI.
    intensidad : numpy.ndarray, shape (alto, ancho)
        Imagen de intensidad de Nile Red.
    g_flim, s_flim, g_esp, s_esp : numpy.ndarray, shape (alto, ancho), optional
        Coordenadas de phasor por píxel. Se procesa cada par disponible
        (``g_flim``/``s_flim`` y ``g_esp``/``s_esp``).
    escala_um_px : float or None, optional
        Tamaño de píxel en µm para calcular ``area_um2``. ``None`` deja esa columna en
        ``NaN``.
    metodo_centro : {"media", "mediana"}, optional
        Centro de phasor por ROI: promedio ponderado por intensidad (por defecto) o
        mediana de los píxeles.
    erosion_borde_px : int, optional
        Píxeles de borde que se excluyen del centro de phasor (no afecta forma,
        intensidad ni dispersión). Por defecto ``3``; en partículas chicas se reduce solo.
        ``0`` usa todos los píxeles.

    Returns
    -------
    pandas.DataFrame
        Una fila por ROI, indexada por el valor de label. Columnas:
        :data:`COLUMNAS_FORMA` + ``g_flim``/``s_flim``/``dispersion_flim`` y/o
        ``g_esp``/``s_esp``/``dispersion_esp`` según los canales pasados.

    Notes
    -----
    El promedio ponderado por intensidad equivale al phasor de la señal sumada de la ROI,
    así que no depende de cuántos fotones tenga cada píxel. La mediana de phasores por
    píxel, en cambio, está sesgada con pocos fotones (con 2 fotones/píxel, desplazamiento
    de ~0,1 en el plano). El promedio es más sensible a la mezcla en partículas en
    contacto, y por eso se excluye el borde. Calibración y muestra deben medirse con las
    mismas opciones. Ver ``docs/CENTRO_PHASOR.md``.

    La dispersión intra-ROI se calcula sobre la ROI completa: un valor alto suele indicar
    que abarca más de un material o que ``watershed`` no separó bien dos partículas.

    Raises
    ------
    ValueError
        Si ``metodo_centro`` o ``erosion_borde_px`` no son válidos.
    """
    from skimage.measure import regionprops

    if metodo_centro not in METODOS_CENTRO:
        raise ValueError(
            f"metodo_centro debe ser uno de {tuple(METODOS_CENTRO)}, no {metodo_centro!r}"
        )
    if erosion_borde_px < 0:
        raise ValueError(f"erosion_borde_px debe ser >= 0, no {erosion_borde_px}")

    labels = np.asarray(labels, dtype=int)
    intensidad = np.asarray(intensidad, dtype=float)
    pares = _pares_phasor(g_flim, s_flim, g_esp, s_esp)

    filas: list[dict] = []
    for region in regionprops(labels, intensity_image=intensidad):
        coords = region.coords
        fila_px, col_px = coords[:, 0], coords[:, 1]
        intensidad_roi = intensidad[fila_px, col_px]
        menor, mayor = region.axis_minor_length, region.axis_major_length

        fila: dict = {
            "label": region.label,
            "area_px": float(region.area),
            "area_um2": float(region.area) * escala_um_px**2 if escala_um_px else float("nan"),
            "intensidad_total": float(intensidad_roi.sum()),
            "intensidad_media": float(intensidad_roi.mean()),
            "excentricidad": float(region.eccentricity),
            "solidez": float(region.solidity),
            "extension": float(region.extent),
            "relacion_aspecto": float(mayor / menor) if menor > 0 else float("nan"),
            "perimetro": float(region.perimeter),
            "centro_fila": float(region.centroid[0]),
            "centro_col": float(region.centroid[1]),
        }

        # ``coords`` y ``image[image]`` recorren los píxeles en el mismo orden.
        en_nucleo = _nucleo(region.image, erosion_borde_px)[region.image]
        fila_n, col_n = fila_px[en_nucleo], col_px[en_nucleo]

        for sufijo, (canal_g, canal_s) in pares.items():
            g_c, s_c = _centro_phasor(
                intensidad[fila_n, col_n], canal_g[fila_n, col_n], canal_s[fila_n, col_n],
                metodo_centro,
            )
            if not np.isfinite(g_c):  # núcleo sin phasor: se usa la ROI completa
                g_c, s_c = _centro_phasor(
                    intensidad_roi, canal_g[fila_px, col_px], canal_s[fila_px, col_px],
                    metodo_centro,
                )
            dispersion = _dispersion(canal_g[fila_px, col_px], canal_s[fila_px, col_px])
            fila[f"g_{sufijo}"] = g_c
            fila[f"s_{sufijo}"] = s_c
            fila[f"dispersion_{sufijo}"] = dispersion

        filas.append(fila)

    columnas = ["label", *COLUMNAS_FORMA]
    for sufijo in pares:
        columnas += [f"g_{sufijo}", f"s_{sufijo}", f"dispersion_{sufijo}"]
    tabla = pd.DataFrame(filas, columns=columnas)
    return tabla.set_index("label")


def _pares_phasor(g_flim, s_flim, g_esp, s_esp) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Valida y arma los pares ``(g, s)`` disponibles, indexados por sufijo."""
    pares: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sufijo, canal_g, canal_s in (("flim", g_flim, s_flim), ("esp", g_esp, s_esp)):
        if canal_g is None and canal_s is None:
            continue
        if canal_g is None or canal_s is None:
            raise ValueError(f"Hace falta g y s de la modalidad '{sufijo}', no solo una.")
        pares[sufijo] = (np.asarray(canal_g, dtype=float), np.asarray(canal_s, dtype=float))
    return pares


def matriz_features(
    features: pd.DataFrame, modalidad: str = "fusion"
) -> tuple[np.ndarray, list[str]]:
    """Extrae el array ``X`` de phasor por ROI en el orden que espera el clasificador.

    Parameters
    ----------
    features : pandas.DataFrame
        Salida de :func:`extraer_features`.
    modalidad : {"flim", "espectral", "fusion"}, optional
        Define qué columnas se toman y en qué orden. Por defecto ``"fusion"``.

    Returns
    -------
    X : numpy.ndarray, shape (n_rois, n_features)
    columnas : list of str
        Nombres de las columnas de ``X`` (para :class:`Calibracion` y los reportes).

    Raises
    ------
    ValueError
        Si ``modalidad`` no es válida o si faltan columnas en ``features``.
    """
    if modalidad not in COLUMNAS_POR_MODALIDAD:
        raise ValueError(
            f"modalidad debe ser 'flim', 'espectral' o 'fusion', no {modalidad!r}"
        )
    columnas = list(COLUMNAS_POR_MODALIDAD[modalidad])
    faltantes = [c for c in columnas if c not in features.columns]
    if faltantes:
        raise ValueError(
            f"El DataFrame de features no tiene las columnas {faltantes} "
            f"para la modalidad '{modalidad}'."
        )
    return features[columnas].to_numpy(dtype=float), list(columnas)
