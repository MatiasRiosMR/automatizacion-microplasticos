"""Informe explorador: un HTML interactivo y autónomo por muestra.

Los cálculos están en :mod:`.datos`; la presentación, en ``plantilla.html``,
``estilos.css`` y ``app.js``. El archivo generado no descarga nada de internet.
"""

from __future__ import annotations

import html
import json
from importlib.resources import files
from pathlib import Path

from .datos import construir_datos

__all__ = ["construir_datos", "generar_informe_explorador"]


def generar_informe_explorador(
    resultado,
    canales: dict,
    ruta: str | Path,
    *,
    nombre_muestra: str,
    **opciones,
) -> Path:
    """Escribe el informe explorador de una muestra analizada.

    Parameters
    ----------
    resultado : ResultadoMuestra
        Salida de :func:`~napari_mp_classifier.pipeline.analizar_muestra`.
    canales : dict
        Canales de la muestra; se usa ``"intensidad"``.
    ruta : str or pathlib.Path
        Archivo ``.html`` de destino.
    nombre_muestra : str
    **opciones
        Ver :func:`~napari_mp_classifier.informe_explorador.datos.construir_datos`.

    Returns
    -------
    pathlib.Path
        Ruta del archivo escrito.
    """
    datos = construir_datos(resultado, canales, nombre_muestra=nombre_muestra, **opciones)
    recursos = files(__package__)
    # "<" escapado: ningún texto de los datos puede cerrar la etiqueta <script>.
    carga = json.dumps(datos, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    pagina = recursos.joinpath("plantilla.html").read_text(encoding="utf-8")
    for marca, valor in (
        ("@@TITULO@@", html.escape(f"Napari-MP · {nombre_muestra}")),
        ("@@CSS@@", recursos.joinpath("estilos.css").read_text(encoding="utf-8")),
        ("@@JS@@", recursos.joinpath("app.js").read_text(encoding="utf-8")),
        ("@@DATOS@@", carga),  # al final: los datos no se vuelven a sustituir
    ):
        pagina = pagina.replace(marca, valor)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(pagina, encoding="utf-8")
    return ruta
