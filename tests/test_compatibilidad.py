"""Controles de compatibilidad entre calibración y muestra, y carga de calibraciones."""

import numpy as np
import pytest
from datos_sinteticos import _columnas, generar_calibracion, generar_imagen_muestra

from napari_mp_classifier import Calibracion, analizar_muestra
from napari_mp_classifier.calibracion import cargar_calibracion
from napari_mp_classifier.cli import main
from napari_mp_classifier.features import modalidad_de_canales

PREPRO = {"metodo_centro": "media", "erosion_borde_px": 3}


def _calibracion_df(**columnas_extra):
    return generar_calibracion("fusion", n_por_polimero=30, semilla=0).assign(**columnas_extra)


def _analizar(df, **kwargs):
    canales, _ = generar_imagen_muestra(semilla=1)
    cal = Calibracion.desde_dataframe(df, columnas=_columnas("fusion"))
    return analizar_muestra(canales, cal, **kwargs)


def test_preprocesamiento_coincidente_sin_avisos():
    assert _analizar(_calibracion_df(**PREPRO)).parametros["avisos"] == []


@pytest.mark.parametrize("opciones", [{"metodo_centro": "mediana"}, {"erosion_borde_px": 0}])
def test_preprocesamiento_distinto_bloquea(opciones):
    with pytest.raises(ValueError, match="se miden de forma distinta"):
        _analizar(_calibracion_df(**PREPRO), **opciones)


def test_calibracion_sin_registro_avisa():
    (aviso,) = _analizar(_calibracion_df()).parametros["avisos"]
    assert "metodo_centro" in aviso and "erosion_borde_px" in aviso


def test_csv_que_mezcla_preprocesamientos_se_rechaza():
    df = _calibracion_df(**PREPRO)
    df.loc[0, "erosion_borde_px"] = 0
    with pytest.raises(ValueError, match="único valor"):
        Calibracion.desde_dataframe(df, columnas=_columnas("fusion"))


def test_preprocesamiento_sobrevive_al_json(tmp_path):
    ruta_csv, ruta_json = tmp_path / "c.csv", tmp_path / "c.json"
    _calibracion_df(**PREPRO).to_csv(ruta_csv, index=False)
    cal, mediciones = cargar_calibracion(ruta_csv, _columnas("fusion"))
    assert mediciones[0].shape[1] == 4
    cal.guardar_json(ruta_json)
    recargada, sin_mediciones = cargar_calibracion(ruta_json, _columnas("fusion"))
    assert recargada.metadatos["preprocesamiento"] == PREPRO
    assert sin_mediciones is None
    with pytest.raises(ValueError, match="necesita"):
        cargar_calibracion(ruta_json, _columnas("flim"))


@pytest.mark.parametrize("canales, esperado", [
    (["g_flim", "s_flim"], "flim"),
    (["g_esp", "s_esp", "g_flim"], "espectral"),
    (["g_flim", "s_flim", "g_esp", "s_esp"], "fusion"),
])
def test_modalidad_de_canales(canales, esperado):
    assert modalidad_de_canales(canales) == esperado


@pytest.mark.parametrize("nombre", ["muestra.sdt", "muestra.czi", "muestra.tif"])
def test_cli_explica_formato_no_admitido(tmp_path, capsys, nombre):
    ruta = tmp_path / nombre
    ruta.write_bytes(b"\x00" * 16)
    assert main(["classify", str(ruta), "--calibracion", "x.csv", "--salida", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "debe ser un archivo .npz" in error and "pickle" not in error


def test_cli_confianza_negativa_es_error(tmp_path, capsys):
    canales, _ = generar_imagen_muestra(semilla=1)
    np.savez(tmp_path / "m.npz", **canales)
    _calibracion_df().to_csv(tmp_path / "c.csv", index=False)
    codigo = main(["classify", str(tmp_path / "m.npz"), "--calibracion",
                   str(tmp_path / "c.csv"), "--salida", str(tmp_path / "o"),
                   "--confianza", "-0.5"])
    assert codigo == 2
    assert "confianza" in capsys.readouterr().err
