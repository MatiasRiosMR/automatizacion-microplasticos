"""Phasor por ROI con fotones reales: efecto de quedarse con pocos fotones por píxel.

Toma archivos ``.sdt`` reales de muestra de ``phasorpy`` (no son microplásticos), define
las ROIs con todos los fotones y luego descarta fotones al azar (adelgazamiento binomial)
hasta una mediana objetivo por píxel. Para cada método mide cuánto se aleja el phasor de
cada ROI del valor que **ese mismo método** da con todos los fotones.

Uso: ``python ejemplos/validacion_fotones_reales.py`` (descarga ~18 MB la primera vez).
Resultados en ``docs/CENTRO_PHASOR.md``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from phasorpy.datasets import fetch
from phasorpy.phasor import phasor_from_signal

from napari_mp_classifier.features import extraer_features
from napari_mp_classifier.io_crudo import _leer_bloques_sdt, _reducir_a_2d
from napari_mp_classifier.segmentacion import segmentar

ARCHIVOS = ("tcspc.sdt", "seminal_receptacle_FLIM_single_image.sdt")
FOTONES_OBJETIVO = (2, 5, 20, 100)
OPCIONES = {
    "mediana, ROI completa": ("mediana", 0),
    "media ponderada, ROI completa": ("media", 0),
    "media ponderada, sin borde (3 px)": ("media", 3),
}


def _phasores_por_roi(cubo, labels, metodo, erosion):
    media, g, s = phasor_from_signal(cubo, axis=2)
    tabla = extraer_features(
        labels, media, g_flim=g, s_flim=s, metodo_centro=metodo, erosion_borde_px=erosion
    )
    return tabla[["g_flim", "s_flim"]].to_numpy()


def analizar(nombre: str, repeticiones: int = 20) -> None:
    bloque = _leer_bloques_sdt(Path(fetch(nombre)))[0]
    cubo, _ = _reducir_a_2d(np.asarray(bloque.values), tuple(bloque.dims), "H")
    total = cubo.sum(axis=2)
    labels = segmentar(total.astype(float), tam_min=50)
    mediana_px = np.median(total[labels > 0])
    completos = {
        n: _phasores_por_roi(cubo, labels, *opcion) for n, opcion in OPCIONES.items()
    }
    print(f"\n{nombre}: {labels.max()} ROIs, mediana {mediana_px:.0f} fotones/px")

    rng = np.random.default_rng(0)
    for objetivo in FOTONES_OBJETIVO:
        if objetivo >= mediana_px / 2:
            continue
        desplazamientos = {n: [] for n in OPCIONES}
        for _ in range(repeticiones):
            reducido = rng.binomial(cubo.astype(np.int64), objetivo / mediana_px)
            for n, opcion in OPCIONES.items():
                delta = _phasores_por_roi(reducido, labels, *opcion) - completos[n]
                desplazamientos[n].append(delta)
        print(f"  {objetivo} fotones/px")
        for n, valores in desplazamientos.items():
            valores = np.stack(valores)  # (repeticiones, ROIs, 2)
            # Sistemático: desplazamiento medio de cada ROI. Aleatorio: desvío entre repeticiones.
            sesgo = np.median(np.linalg.norm(np.nanmean(valores, axis=0), axis=1))
            desvio = np.median(np.sqrt(np.nanvar(valores, axis=0).sum(axis=1)))
            print(f"    {n:34s} sesgo {sesgo:.4f}  desvío {desvio:.4f}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for archivo in ARCHIVOS:
        analizar(archivo)
