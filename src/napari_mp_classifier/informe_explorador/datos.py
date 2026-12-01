"""Datos del informe explorador: todo lo que se calcula, sin nada de presentación."""

from __future__ import annotations

import base64
import hashlib
import io
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .. import NO_CLASIFICABLE, __version__
from ..clasificador import ClasificadorPhasor
from ..glosario import GLOSARIO
from ..informe_html import alertas
from ..metricas import evaluar_clasificacion

#: Lado máximo, en píxeles, de la imagen embebida.
_LADO_MAX_IMAGEN = 1600
#: Metadatos mínimos para dar por documentada la adquisición de una calibración.
_METADATOS_ADQUISICION = ("fecha", "equipo", "protocolo_envejecimiento")
_TERMINOS = ("phasor", "gs", "flim", "espectral", "roi", "calibracion_ref", "watershed",
             "dispersion")


def _num(valor, decimales: int = 3):
    """``float`` redondeado, o ``None`` si no es finito (JSON no admite NaN ni inf)."""
    if valor is None or not np.isfinite(valor):
        return None
    return round(float(valor), decimales)


def _coma(valor: float) -> str:
    """Número con coma decimal."""
    return f"{valor:g}".replace(".", ",")


def _imagen_png(intensidad: np.ndarray) -> str:
    """Intensidad en gris (percentil 99,5 como blanco, gamma 0,8) como URI ``data:``."""
    from PIL import Image

    x = np.nan_to_num(np.asarray(intensidad, dtype=float))
    tope = np.percentile(x, 99.5) or x.max() or 1.0
    gris = (np.clip(x / tope, 0, 1) ** 0.8 * 255).astype(np.uint8)
    imagen = Image.fromarray(gris)
    if max(imagen.size) > _LADO_MAX_IMAGEN:
        imagen.thumbnail((_LADO_MAX_IMAGEN, _LADO_MAX_IMAGEN))
    memoria = io.BytesIO()
    imagen.save(memoria, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(memoria.getvalue()).decode()


def _contorno(mascara: np.ndarray, fila0: int, col0: int) -> str:
    """Contorno de una ROI (recortada a su caja) como lista de puntos de un polígono SVG."""
    from skimage.measure import approximate_polygon, find_contours

    curvas = find_contours(np.pad(mascara, 1).astype(float), 0.5)
    curva = approximate_polygon(max(curvas, key=len), 0.6)
    # find_contours usa centros de píxel; SVG, esquinas: de ahí el medio píxel.
    return " ".join(f"{c + col0 - 0.5:.1f},{f + fila0 - 0.5:.1f}" for f, c in curva)


def _lifetimes(g: float, s: float, frecuencia_mhz: float) -> tuple[float | None, float | None]:
    """Tiempos de vida aparentes (τφ, τm) en ns; ``None`` donde no están definidos."""
    omega = 2 * np.pi * frecuencia_mhz * 1e-3  # rad/ns
    if not (np.isfinite(g) and np.isfinite(s)):
        return None, None
    tau_fase = s / g / omega if g > 0 and s >= 0 else None
    modulo2 = g * g + s * s
    tau_mod = np.sqrt(1 / modulo2 - 1) / omega if 0 < modulo2 <= 1 else None
    return _num(tau_fase, 2), _num(tau_mod, 2)


def _version(paquete: str) -> str:
    try:
        return version(paquete)
    except PackageNotFoundError:
        return "—"


def construir_datos(
    resultado,
    canales: dict,
    *,
    nombre_muestra: str,
    archivo: str | Path | None = None,
    escala_um_px: float | None = None,
    descripcion: str | None = None,
    frecuencia_mhz: float | None = None,
    aviso: str | None = None,
) -> dict:
    """Reúne los datos del informe en un diccionario serializable a JSON.

    Parameters
    ----------
    resultado : ResultadoMuestra
    canales : dict
        Se usa ``"intensidad"``.
    nombre_muestra : str
    archivo : str or pathlib.Path, optional
        Archivo analizado; se registran su nombre y su SHA-256.
    escala_um_px : float, optional
        Tamaño de píxel. Por defecto, el del análisis. Sin escala, las medidas van en px.
    descripcion : str, optional
    frecuencia_mhz : float, optional
        Frecuencia del láser. Solo si se pasa se informan τφ y τm aparentes, lo que
        supone un phasor FLIM **calibrado**.
    aviso : str, optional
        Texto destacado al inicio (p. ej. «datos sintéticos»).

    Notes
    -----
    El resultado es «exploratorio» salvo que la calibración declare
    ``metadatos["validada"] is True``. El programa no valida calibraciones.
    """
    p = resultado.parametros
    cal = resultado.calibracion
    columnas = list(resultado.columnas_phasor)
    feats = resultado.features.copy()
    feats.index = feats.index.astype(int)
    escala = escala_um_px or p.get("escala_um_px")
    factor = escala or 1.0

    area = feats["area_px"] * factor**2
    observaciones, _ = alertas(
        feats.assign(area=area), resultado.labels
    ) if len(feats) else ({}, 0)

    conf = p.get("confianza")
    clasificador = ClasificadorPhasor(cal, estrategia="centroide", confianza=conf)
    compara = p["estrategia"] == "centroide" and len(feats) > 0
    if compara:
        cocientes, orden = clasificador.comparar_polimeros(feats[columnas].to_numpy(float))

    particulas = []
    for i, (label, fila) in enumerate(feats.iterrows()):
        caja_f, caja_c = np.nonzero(resultado.labels == label)
        f0, c0 = caja_f.min(), caja_c.min()
        recorte = resultado.labels[f0:caja_f.max() + 1, c0:caja_c.max() + 1] == label
        notas = observaciones.get(label, [])
        part = {
            "id": int(label),
            "p": str(fila["polimero_predicho"]),
            "real": str(fila["polimero_real"]) if "polimero_real" in feats else None,
            "score": _num(fila["score_rechazo"], 3),
            "area": _num(area[label], 2),
            "diam": _num(2 * np.sqrt(area[label] / np.pi), 2),
            "perimetro": _num(fila["perimetro"] * factor, 2),
            "aspecto": _num(fila["relacion_aspecto"], 2),
            "excentricidad": _num(fila["excentricidad"], 2),
            "solidez": _num(fila["solidez"], 2),
            "intensidad": _num(fila["intensidad_media"], 4),
            "intensidad_total": _num(fila["intensidad_total"], 2),
            "cx": _num(fila["centro_col"], 1),
            "cy": _num(fila["centro_fila"], 1),
            "phasor": {c: _num(fila[c], 4) for c in columnas},
            "dispersion": {
                m: _num(fila[f"dispersion_{m}"], 4)
                for m in ("flim", "esp") if f"dispersion_{m}" in feats
            },
            "tau": (
                _lifetimes(fila["g_flim"], fila["s_flim"], frecuencia_mhz)
                if frecuencia_mhz and "g_flim" in columnas else None
            ),
            "obs": [texto for _, texto in notas],
            "revisar": any(tipo in ("warn", "err") for tipo, _ in notas),
            "candidatos": None,
            "poligono": _contorno(recorte, f0, c0),
        }
        if compara and np.isfinite(feats.loc[label, columnas].to_numpy(float)).all():
            part["candidatos"] = [
                {"p": clasificador.etiquetas_[j], "cociente": _num(cocientes[i, j], 3)}
                for j in orden[i]
            ]
        particulas.append(part)

    calibracion = [
        {
            "p": e,
            "n": int(cal.n_muestras.get(e, 0)),
            "centro": [_num(v, 4) for v in cal.centroides[e]],
            "desvio": [_num(v, 4) for v in np.sqrt(np.diag(np.atleast_2d(cal.covarianzas[e])))],
            "cov": np.asarray(cal.covarianzas[e], dtype=float).tolist(),
            "umbral": _num(clasificador.umbrales_[e], 4),
        }
        for e in cal.etiquetas
    ]

    verificacion = None
    if "polimero_real" in feats and len(feats):
        rep = evaluar_clasificacion(feats["polimero_real"], feats["polimero_predicho"])
        detec = resultado.reporte_segmentacion
        verificacion = {
            "n": rep.n,
            "exactitud": _num(rep.exactitud),
            "balanceada": _num(rep.exactitud_balanceada),
            "etiquetas": rep.etiquetas,
            "matriz": rep.matriz_confusion.to_numpy().tolist(),
            "no_detectadas": int(detec.n_verdaderas - detec.n_emparejadas) if detec else None,
        }

    huella = None
    if archivo and Path(archivo).is_file():
        huella = hashlib.sha256(Path(archivo).read_bytes()).hexdigest()

    metadatos = {k: v for k, v in cal.metadatos.items() if k != "preprocesamiento"}
    registrado = cal.metadatos.get("preprocesamiento", {})
    validada = cal.metadatos.get("validada") is True
    n_min = min((c["n"] for c in calibracion), default=0)
    faltan = [k for k in _METADATOS_ADQUISICION if not metadatos.get(k)]
    controles = [
        {"ok": validada, "texto": "Calibración declarada como validada",
         "detalle": "Declarado en sus metadatos." if validada
         else "No lo declara: los nombres de polímero son exploratorios."},
        {"ok": n_min >= 15, "texto": "Al menos 15 mediciones por polímero",
         "detalle": f"Mínimo disponible: {n_min}."},
        {"ok": {"metodo_centro", "erosion_borde_px"} <= set(registrado),
         "texto": "Preprocesamiento compatible y verificable",
         "detalle": "; ".join(p.get("avisos", [])) or "Coincide con el de la muestra."},
        {"ok": not faltan, "texto": "Calibración con datos de adquisición",
         "detalle": "Fecha, equipo y protocolo registrados." if not faltan
         else f"Sin registrar: {', '.join(faltan).replace('_', ' de ')}."},
        {"ok": bool(escala), "texto": "Escala espacial informada",
         "detalle": f"{_coma(escala)} µm por píxel." if escala else "Las medidas están en píxeles."},
        {"ok": conf is not None, "texto": "Rechazo «no clasificable» activo",
         "detalle": f"Confianza {_coma(conf)}." if conf is not None
         else "Toda partícula recibe un polímero."},
    ]

    ancho_original = resultado.labels.shape[1]
    return {
        "muestra": nombre_muestra,
        "descripcion": descripcion,
        "aviso": aviso,
        "fecha": datetime.now().astimezone().strftime("%d/%m/%Y %H:%M %Z"),
        "validada": validada,
        "nc": NO_CLASIFICABLE,
        "escala": escala,
        "ancho": int(ancho_original),
        "alto": int(resultado.labels.shape[0]),
        "imagen": _imagen_png(canales["intensidad"]),
        "columnas": columnas,
        "particulas": particulas,
        "calibracion": calibracion,
        "calibracion_metadatos": {k: str(v) for k, v in metadatos.items()},
        "parametros": {
            "modalidad": p["modalidad"], "estrategia": p["estrategia"], "confianza": conf,
            "segmentacion": p.get("metodo_segmentacion"),
            "metodo_centro": p.get("metodo_centro"),
            "erosion_borde_px": p.get("erosion_borde_px"),
            "frecuencia_mhz": frecuencia_mhz,
        },
        "controles": controles,
        "avisos": list(p.get("avisos", [])),
        "verificacion": verificacion,
        "trazabilidad": {
            "archivo": Path(archivo).name if archivo else None,
            "sha256": huella,
            "versiones": {"napari-mp-classifier": __version__,
                          **{n: _version(n) for n in ("phasorpy", "numpy", "scikit-image")}},
        },
        "glosario": [list(GLOSARIO[k]) for k in _TERMINOS if k in GLOSARIO],
    }
