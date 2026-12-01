"""Calibración: firma de referencia de los 6 polímeros en el espacio de phasores.

Una *calibración* es el conjunto de clusters de referencia (uno por polímero) en el
plano de phasores. Cada cluster se resume por su centroide y su matriz de covarianza,
estimados a partir de mediciones de polímero conocido (virgen y/o envejecido).

El espacio de features es genérico: puede ser FLIM (``g_flim``, ``s_flim``), espectral
(``g_esp``, ``s_esp``) o la fusión de ambos (4 dimensiones). Ver ``docs/FASE_0_EVALUACION.md``.

Fuentes de datos admitidas
--------------------------
1. ``DataFrame`` de coordenadas ya calculadas (una fila por medición).
2. CSV de coordenadas de phasor (formato compatible con ``napari-phasors``).
3. Imágenes crudas ``.sdt`` / ``.czi`` (se delega el cálculo en ``phasorpy`` a través de
   :mod:`napari_mp_classifier.io_crudo`).

Persistencia
------------
:meth:`Calibracion.guardar_json` / :meth:`Calibracion.cargar_json` guardan y recuperan la
calibración **completa** (centroides, covarianzas, número de mediciones y metadatos de
adquisición). :meth:`Calibracion.guardar_csv` escribe solo un resumen legible de los
centroides y no alcanza para volver a clasificar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Nombres de columna esperados por defecto para cada modalidad.
COLUMNAS_FLIM: tuple[str, str] = ("g_flim", "s_flim")
COLUMNAS_ESPECTRAL: tuple[str, str] = ("g_esp", "s_esp")
COLUMNA_ETIQUETA: str = "polimero"
#: Opciones de medición del phasor por partícula que calibración y muestra deben compartir.
#: En un CSV son columnas opcionales; en la calibración, ``metadatos["preprocesamiento"]``.
CLAVES_PREPROCESAMIENTO: tuple[str, ...] = ("metodo_centro", "erosion_borde_px")


@dataclass
class Calibracion:
    """Firma de referencia de los polímeros en el espacio de phasores.

    Parameters
    ----------
    centroides : dict[str, numpy.ndarray]
        Centroide (vector de dimensión ``n_features``) de cada polímero.
    covarianzas : dict[str, numpy.ndarray]
        Matriz de covarianza ``(n_features, n_features)`` de cada polímero. Se usa para
        la distancia de Mahalanobis y para dibujar las elipses de confianza en el reporte.
    columnas : list[str]
        Nombres de las features, en orden. Define la dimensión del espacio de phasores.
    n_muestras : dict[str, int]
        Cantidad de mediciones que respaldan cada cluster (para trazabilidad).
    metadatos : dict
        Información libre: frecuencia FLIM (MHz), referencia de calibración, rango
        espectral, si incluye polímero envejecido, etc.

    Notes
    -----
    Los 6 polímeros de referencia son los del póster: PET, HDPE, PVC, LDPE, PP, PS
    (códigos SPI ♳–♸). El fundamento es la respuesta diferencial del colorante Nile Red
    según la polaridad/rigidez de cada matriz polimérica, que se traduce en posiciones
    separables en el plano de phasores (Sancataldo et al. 2020 para FLIM).
    """

    centroides: dict[str, np.ndarray]
    covarianzas: dict[str, np.ndarray]
    columnas: list[str]
    n_muestras: dict[str, int] = field(default_factory=dict)
    metadatos: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ propiedades
    @property
    def etiquetas(self) -> list[str]:
        """Lista ordenada de polímeros presentes en la calibración."""
        return list(self.centroides.keys())

    @property
    def n_features(self) -> int:
        """Dimensión del espacio de phasores (2 para una modalidad, 4 para fusión)."""
        return len(self.columnas)

    def matriz_centroides(self) -> np.ndarray:
        """Devuelve los centroides apilados en un array ``(n_polimeros, n_features)``."""
        return np.vstack([self.centroides[e] for e in self.etiquetas])

    # ------------------------------------------------------------------ constructores
    @classmethod
    def desde_dataframe(
        cls,
        df: pd.DataFrame,
        columnas: list[str] | tuple[str, ...] = COLUMNAS_FLIM,
        columna_etiqueta: str = COLUMNA_ETIQUETA,
        metadatos: dict | None = None,
    ) -> Calibracion:
        """Construye una calibración a partir de un ``DataFrame`` de coordenadas.

        Parameters
        ----------
        df : pandas.DataFrame
            Una fila por medición. Debe tener las columnas de ``columnas`` y la de
            ``columna_etiqueta`` con el código del polímero.
        columnas : sequence of str, optional
            Nombres de las columnas de features, en orden. Por defecto FLIM.
        columna_etiqueta : str, optional
            Columna con el polímero de referencia de cada fila.
        metadatos : dict, optional
            Metadatos de adquisición a guardar en la calibración.

        Returns
        -------
        Calibracion

        Raises
        ------
        ValueError
            Si falta alguna columna, o si algún polímero tiene menos de 2 mediciones
            (no se puede estimar covarianza).
        """
        columnas = list(columnas)
        faltantes = [c for c in [*columnas, columna_etiqueta] if c not in df.columns]
        if faltantes:
            raise ValueError(f"El DataFrame no tiene las columnas: {faltantes}")

        centroides: dict[str, np.ndarray] = {}
        covarianzas: dict[str, np.ndarray] = {}
        n_muestras: dict[str, int] = {}

        for etiqueta, grupo in df.groupby(columna_etiqueta, sort=True):
            valores = grupo[columnas].to_numpy(dtype=float)
            valores = valores[~np.isnan(valores).any(axis=1)]
            if len(valores) < 2:
                raise ValueError(
                    f"El polímero '{etiqueta}' tiene {len(valores)} medición(es) válidas; "
                    "se necesitan al menos 2 para estimar la covarianza del cluster."
                )
            centroides[str(etiqueta)] = valores.mean(axis=0)
            covarianzas[str(etiqueta)] = np.cov(valores, rowvar=False)
            n_muestras[str(etiqueta)] = len(valores)

        metadatos = dict(metadatos or {})
        preprocesamiento = _preprocesamiento_de_columnas(df)
        if preprocesamiento:
            metadatos["preprocesamiento"] = preprocesamiento

        return cls(
            centroides=centroides,
            covarianzas=covarianzas,
            columnas=columnas,
            n_muestras=n_muestras,
            metadatos=metadatos,
        )

    def diferencias_preprocesamiento(self, usado: dict) -> tuple[list[str], list[str]]:
        """Compara cómo se midió la calibración con cómo se mide la muestra.

        Parameters
        ----------
        usado : dict
            Valores de :data:`CLAVES_PREPROCESAMIENTO` usados en la muestra.

        Returns
        -------
        incompatibles : list of str
            Opciones registradas con un valor distinto.
        sin_registro : list of str
            Opciones que la calibración no registra y no se pueden verificar.
        """
        registrado = self.metadatos.get("preprocesamiento", {})
        incompatibles = [
            f"{c}: calibración={registrado[c]!r}, muestra={usado[c]!r}"
            for c in CLAVES_PREPROCESAMIENTO
            if c in registrado and registrado[c] != usado[c]
        ]
        sin_registro = [c for c in CLAVES_PREPROCESAMIENTO if c not in registrado]
        return incompatibles, sin_registro

    @classmethod
    def cargar_phasores_csv(
        cls,
        ruta: str | Path,
        columnas: list[str] | tuple[str, ...] = COLUMNAS_FLIM,
        columna_etiqueta: str = COLUMNA_ETIQUETA,
        **kwargs_read_csv,
    ) -> Calibracion:
        """Carga una calibración desde un CSV de coordenadas de phasor.

        Compatible con exportaciones de ``napari-phasors`` siempre que se indiquen los
        nombres de columna correctos vía ``columnas`` y ``columna_etiqueta``.

        Parameters
        ----------
        ruta : str or pathlib.Path
            Ruta al archivo CSV.
        columnas, columna_etiqueta : sequence of str, str
            Ver :meth:`desde_dataframe`.
        **kwargs_read_csv
            Se pasan tal cual a :func:`pandas.read_csv`.

        Returns
        -------
        Calibracion
        """
        df = pd.read_csv(ruta, **kwargs_read_csv)
        return cls.desde_dataframe(df, columnas=columnas, columna_etiqueta=columna_etiqueta)

    # ------------------------------------------------------------------ persistencia
    def a_dataframe(self) -> pd.DataFrame:
        """Serializa los centroides a un ``DataFrame`` (una fila por polímero)."""
        filas = []
        for etiqueta in self.etiquetas:
            fila = {COLUMNA_ETIQUETA: etiqueta, "n_muestras": self.n_muestras.get(etiqueta, 0)}
            fila.update(dict(zip(self.columnas, self.centroides[etiqueta])))
            filas.append(fila)
        return pd.DataFrame(filas)

    def guardar_csv(self, ruta: str | Path) -> None:
        """Guarda los centroides de la calibración en un CSV legible (solo resumen)."""
        self.a_dataframe().to_csv(ruta, index=False)

    def guardar_json(self, ruta: str | Path) -> None:
        """Guarda la calibración completa en JSON (recuperable con :meth:`cargar_json`).

        Incluye centroides, covarianzas, número de mediciones por polímero, nombres de
        columnas y metadatos de adquisición.

        Parameters
        ----------
        ruta : str or pathlib.Path
            Archivo de destino.
        """
        datos = {
            "formato": "napari-mp-classifier/calibracion",
            "version": 1,
            "columnas": list(self.columnas),
            "polimeros": {
                e: {
                    "centroide": np.asarray(self.centroides[e], dtype=float).tolist(),
                    "covarianza": np.asarray(self.covarianzas[e], dtype=float).tolist(),
                    "n_muestras": int(self.n_muestras.get(e, 0)),
                }
                for e in self.etiquetas
            },
            "metadatos": self.metadatos,
        }
        Path(ruta).write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=str),
                              encoding="utf-8")

    @classmethod
    def cargar_json(cls, ruta: str | Path) -> Calibracion:
        """Carga una calibración guardada con :meth:`guardar_json`.

        Parameters
        ----------
        ruta : str or pathlib.Path
            Archivo JSON.

        Returns
        -------
        Calibracion

        Raises
        ------
        ValueError
            Si el archivo no tiene el formato esperado.
        """
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        if datos.get("formato") != "napari-mp-classifier/calibracion":
            raise ValueError(f"{ruta} no es una calibración de napari-mp-classifier.")
        pol = datos["polimeros"]
        return cls(
            centroides={e: np.asarray(v["centroide"], dtype=float) for e, v in pol.items()},
            covarianzas={e: np.asarray(v["covarianza"], dtype=float) for e, v in pol.items()},
            columnas=list(datos["columnas"]),
            n_muestras={e: int(v["n_muestras"]) for e, v in pol.items()},
            metadatos=datos.get("metadatos", {}),
        )


def _preprocesamiento_de_columnas(df: pd.DataFrame) -> dict:
    """Lee las columnas opcionales de preprocesamiento de un CSV de calibración."""
    registrado = {}
    for clave in CLAVES_PREPROCESAMIENTO:
        if clave not in df.columns:
            continue
        valores = df[clave].unique()
        if len(valores) != 1 or pd.isna(valores[0]):
            raise ValueError(
                f"La columna '{clave}' de la calibración debe tener un único valor en todas "
                "las filas: no se pueden mezclar mediciones hechas de distinta forma."
            )
        valor = valores[0]
        registrado[clave] = int(valor) if clave == "erosion_borde_px" else str(valor)
    return registrado


def cargar_calibracion(
    ruta: str | Path, columnas: list[str] | tuple[str, ...]
) -> tuple[Calibracion, tuple[np.ndarray, np.ndarray] | None]:
    """Carga una calibración ``.json`` o un CSV de mediciones para la CLI y el plugin.

    Parameters
    ----------
    ruta : str or pathlib.Path
        ``.json`` de :meth:`Calibracion.guardar_json`, o CSV con una fila por medición.
    columnas : sequence of str
        Columnas de phasor que necesita la modalidad de la muestra.

    Returns
    -------
    calibracion : Calibracion
    mediciones : tuple(numpy.ndarray, numpy.ndarray) or None
        ``(X, y)`` individuales; ``None`` con un ``.json``, que no las guarda.

    Raises
    ------
    FileNotFoundError
        Si ``ruta`` no es un archivo.
    ValueError
        Si las columnas no corresponden a la modalidad.
    """
    ruta = Path(ruta)
    columnas = list(columnas)
    if not ruta.is_file():
        raise FileNotFoundError(f"No encuentro el archivo de calibración: {ruta}")
    if ruta.suffix.lower() == ".json":
        calibracion = Calibracion.cargar_json(ruta)
        if list(calibracion.columnas) != columnas:
            raise ValueError(
                f"La calibración tiene columnas {list(calibracion.columnas)}; la muestra "
                f"necesita {columnas}."
            )
        return calibracion, None
    df = pd.read_csv(ruta)
    faltan = [c for c in [*columnas, COLUMNA_ETIQUETA] if c not in df.columns]
    if faltan:
        raise ValueError(f"El CSV de calibración no tiene las columnas {faltan}.")
    calibracion = Calibracion.desde_dataframe(df, columnas=columnas)
    mediciones = (df[columnas].to_numpy(), df[COLUMNA_ETIQUETA].to_numpy())
    return calibracion, mediciones
