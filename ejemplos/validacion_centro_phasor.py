"""Validación del phasor por ROI: mediana frente a promedio ponderado por intensidad.

1. **Pocos fotones**: ROI de 20×20 px con decaimiento monoexponencial de 3 ns (60 MHz) y
   ruido de Poisson, con y sin fondo uniforme. Mide sesgo y desvío del phasor por ROI.
2. **Partículas en contacto**: pipeline completo sobre imágenes sintéticas, con semillas
   500–539 (no usadas para elegir la erosión).

Uso: ``python ejemplos/validacion_centro_phasor.py``. Resultados en
``docs/CENTRO_PHASOR.md``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from phasorpy.phasor import phasor_from_signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import datos_sinteticos as ds

from napari_mp_classifier import Calibracion
from napari_mp_classifier.features import extraer_features
from napari_mp_classifier.pipeline import analizar_muestra

OPCIONES = {
    "mediana, ROI completa": ("mediana", 0),
    "media ponderada, ROI completa": ("media", 0),
    "media ponderada, sin borde (3 px)": ("media", 3),
}


def pocos_fotones(repeticiones: int = 100) -> None:
    n_bins, frecuencia = 256, 60.0
    t = (np.arange(n_bins) + 0.5) * (1000 / frecuencia) / n_bins
    p = np.exp(-t / 3.0)
    p /= p.sum()
    _, g_ref, s_ref = phasor_from_signal(p)
    labels = np.ones((20, 20), int)
    rng = np.random.default_rng(0)

    print("1. Pocos fotones (sesgo y desvío del phasor por ROI)")
    for fotones in (2, 5, 20, 100):
        for fondo in (0.0, 0.3):
            centros = {nombre: [] for nombre in OPCIONES}
            for _ in range(repeticiones):
                brillo = rng.gamma(4, fotones / 4, labels.shape)
                cubo = rng.poisson(brillo[..., None] * (p + fondo / n_bins))
                media, g, s = phasor_from_signal(cubo, axis=2)
                for nombre, (metodo, erosion) in OPCIONES.items():
                    fila = extraer_features(
                        labels, media, g_flim=g, s_flim=s,
                        metodo_centro=metodo, erosion_borde_px=erosion,
                    ).iloc[0]
                    centros[nombre].append((fila.g_flim, fila.s_flim))
            # Un fondo uniforme en el tiempo solo reduce la modulación.
            referencia = np.array([g_ref, s_ref]) / (1 + fondo)
            print(f"  {fotones} fotones/px, fondo {fondo:.1f}")
            for nombre, valores in centros.items():
                valores = np.asarray(valores)
                sesgo = np.linalg.norm(valores.mean(axis=0) - referencia)
                desvio = np.sqrt(valores.var(axis=0).sum())
                print(f"    {nombre:34s} sesgo {sesgo:.4f}  desvío {desvio:.4f}")


def particulas_en_contacto(semillas=range(500, 540)) -> None:
    columnas = ["g_flim", "s_flim", "g_esp", "s_esp"]
    print("\n2. Pipeline sintético (acierto sobre ROIs de polímero)")
    for envejecimiento in (0.0, 0.15, 0.2):
        aciertos = {nombre: [] for nombre in OPCIONES}
        for semilla in semillas:
            cal = Calibracion.desde_dataframe(
                ds.generar_calibracion("fusion", 60, 0.02, semilla), columnas=columnas
            )
            canales, verdad = ds.generar_imagen_muestra(
                grado_envejecimiento=envejecimiento, semilla=semilla
            )
            for nombre, (metodo, erosion) in OPCIONES.items():
                tabla = analizar_muestra(
                    canales, cal, verdad=verdad,
                    metodo_centro=metodo, erosion_borde_px=erosion,
                ).features
                polimero = tabla[tabla.polimero_real != "no_clasificable"]
                aciertos[nombre].append(
                    (polimero.polimero_real == polimero.polimero_predicho).mean()
                )
        print(f"  envejecimiento {envejecimiento}")
        base = np.asarray(aciertos["mediana, ROI completa"])
        for nombre, valores in aciertos.items():
            diferencia = np.asarray(valores) - base
            error = diferencia.std(ddof=1) / np.sqrt(len(diferencia))
            print(f"    {nombre:34s} {np.mean(valores):.4f}  "
                  f"(vs. mediana {diferencia.mean():+.4f} ± {error:.4f})")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    pocos_fotones()
    particulas_en_contacto()
