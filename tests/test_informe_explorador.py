"""Tests de :mod:`napari_mp_classifier.informe_explorador`."""

import json
import re
import shutil
import subprocess

import numpy as np
import pytest
from datos_sinteticos import _columnas, generar_calibracion, generar_imagen_muestra

from napari_mp_classifier import Calibracion, ClasificadorPhasor, analizar_muestra
from napari_mp_classifier.cli import main
from napari_mp_classifier.informe_explorador import construir_datos, generar_informe_explorador

COLUMNAS = _columnas("fusion")
CHROME = next((c for c in map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))
               if c), None)


def _calibracion(metadatos=None):
    df = generar_calibracion("fusion", n_por_polimero=60, semilla=0)
    return Calibracion.desde_dataframe(df, columnas=COLUMNAS, metadatos=metadatos), df


def _analizar(canales=None, verdad=None, **kwargs):
    if canales is None:
        canales, _ = generar_imagen_muestra(semilla=3)
    cal, _ = _calibracion()
    return analizar_muestra(canales, cal, escala_um_px=0.18, verdad=verdad, **kwargs), canales


def _datos_embebidos(ruta):
    texto = ruta.read_text(encoding="utf-8")
    return json.loads(re.search(r"^const D = (.*);$", texto, re.MULTILINE).group(1))


def test_comparar_polimeros_coincide_con_la_prediccion():
    cal, df = _calibracion()
    X = df[COLUMNAS].to_numpy()[::7] + 0.01
    clasificador = ClasificadorPhasor(cal)
    etiquetas, score = clasificador.predecir_con_score(X)
    cocientes, orden = clasificador.comparar_polimeros(X)
    elegido = orden[:, 0]
    np.testing.assert_allclose(cocientes[np.arange(len(X)), elegido], score)
    asignado = etiquetas != "no_clasificable"
    assert list(np.array(clasificador.etiquetas_)[elegido][asignado]) == list(etiquetas[asignado])


def test_comparar_polimeros_solo_para_centroide():
    cal, df = _calibracion()
    with pytest.raises(ValueError, match="centroide"):
        ClasificadorPhasor(cal, estrategia="gmm").comparar_polimeros(df[COLUMNAS].to_numpy())


def test_datos_completos_y_serializables():
    resultado, canales = _analizar()
    datos = construir_datos(resultado, canales, nombre_muestra="m", frecuencia_mhz=80.0)
    json.dumps(datos, allow_nan=False)
    assert len(datos["particulas"]) == resultado.n_rois
    primera = datos["particulas"][0]
    assert len(primera["candidatos"]) == 6 and len(primera["tau"]) == 2
    assert primera["area"] == pytest.approx(
        resultado.features["area_um2"].iloc[0], abs=0.01)
    assert datos["verificacion"] is None and not datos["validada"]


def test_solo_la_calibracion_puede_declararse_validada():
    resultado, canales = _analizar()
    resultado.calibracion.metadatos["validada"] = "si"  # solo vale el booleano True
    assert not construir_datos(resultado, canales, nombre_muestra="m")["validada"]
    resultado.calibracion.metadatos["validada"] = True
    assert construir_datos(resultado, canales, nombre_muestra="m")["validada"]


def test_sin_escala_ni_frecuencia():
    canales, _ = generar_imagen_muestra(semilla=3)
    cal, _ = _calibracion()
    datos = construir_datos(analizar_muestra(canales, cal), canales, nombre_muestra="m")
    assert datos["escala"] is None and datos["particulas"][0]["tau"] is None


def test_informe_autonomo_y_sin_inyeccion(tmp_path):
    resultado, canales = _analizar()
    nombre = "</script><img src=x onerror=alert(1)> @@JS@@"
    ruta = generar_informe_explorador(resultado, canales, tmp_path / "i.html",
                                      nombre_muestra=nombre)
    texto = ruta.read_text(encoding="utf-8")
    assert nombre not in texto and "<img src=x" not in texto
    assert texto.count("</script>") == 1
    assert _datos_embebidos(ruta)["muestra"] == nombre
    assert not re.search(r"""(src|href)=["']https?://|@import|url\(https?:""", texto)


def test_cli_genera_el_explorador(tmp_path):
    canales, _ = generar_imagen_muestra(semilla=6)
    np.savez(tmp_path / "m.npz", **canales)
    generar_calibracion("fusion", 60, semilla=0).to_csv(tmp_path / "c.csv", index=False)
    assert main(["classify", str(tmp_path / "m.npz"), "--calibracion", str(tmp_path / "c.csv"),
                 "--salida", str(tmp_path / "o"), "--sin-pdf",
                 "--frecuencia-flim-mhz", "80"]) == 0
    datos = _datos_embebidos(tmp_path / "o" / "informe.html")
    assert datos["trazabilidad"]["sha256"] and datos["particulas"][0]["tau"]
    assert not (tmp_path / "o" / "informe_imprimible.html").exists()


# --------------------------------------------------------------------- en el navegador
_RECORRIDO = """
<script>
const fallos = [], hechos = [];
addEventListener("error", e => fallos.push(e.message));
function revisar(paso) {
  const texto = document.querySelector("main").innerText;
  if (/\\bNaN\\b|undefined|\\[object/.test(texto + document.querySelector("main").innerHTML
      .replace(/data:image[^"]+/g, ""))) fallos.push("valor roto en " + paso);
  if (document.documentElement.scrollWidth > innerWidth + 1) fallos.push("desborde en " + paso);
  hechos.push(paso);
}
function clic(s) { const e = document.querySelector(s); if (!e) { fallos.push("falta " + s); return; }
  e.dispatchEvent(new MouseEvent("click", {bubbles: true})); }
try {
  for (const [v] of VISTAS) {
    clic(`[data-vista="${v}"]`); revisar(v);
    if (v === "distribuciones") for (const m of ["diam", "area", "aspecto", "intensidad"]) {
      clic(`[data-medida="${m}"]`); revisar(v + ":" + m); }
  }
  clic('[data-vista="explorar"]');
  for (const f of [...document.querySelectorAll("[data-filtro]")].map(b => b.dataset.filtro)) {
    clic(`[data-filtro="${f}"]`); revisar("filtro:" + f);
    const filas = document.querySelectorAll("#tabla tr.fila").length;
    if (filas !== P.filter(visible).length) fallos.push("filas del filtro " + f);
  }
  clic('[data-filtro="todas"]');
  for (const c of ["contornos", "ids", "contornos", "ids"]) clic(`[data-capa="${c}"]`);
  for (const b of [...document.querySelectorAll("[data-plano]")].map(b => b.dataset.plano))
    { clic(`[data-plano="${b}"]`); revisar("plano:" + b); }
  for (const k of COLS.map(c => c[0])) { clic(`[data-orden="${k}"]`); clic(`[data-orden="${k}"]`); }
  for (const p of P) { elegir(p.id); revisar("particula:" + p.id);
    if (!document.querySelector("#insp").innerText.includes("Partícula " + p.id))
      fallos.push("detalle " + p.id); }
  if (P.length) { clic("#sig"); clic("#ant"); }
  const caja = document.querySelector("#buscar");
  caja.value = "zzz-sin-resultados"; caja.dispatchEvent(new Event("input", {bubbles: true}));
  if (document.querySelectorAll("#tabla tr.fila").length) fallos.push("busqueda");
  caja.value = ""; caja.dispatchEvent(new Event("input", {bubbles: true}));
  if (csv().split("\\n").length !== P.length + 1) fallos.push("csv");
} catch (e) { fallos.push(String(e.stack || e)); }
const pre = document.createElement("pre"); pre.id = "diag";
pre.textContent = "DIAG" + JSON.stringify({fallos: [...new Set(fallos)], pasos: hechos.length}) + "FIN";
document.body.appendChild(pre);
</script>
"""


def _caso(nombre):
    if nombre == "con_verdad":
        canales, verdad = generar_imagen_muestra(semilla=11)
        return _analizar(canales, verdad)
    if nombre == "sin_rechazo":
        return _analizar(confianza=None)
    if nombre == "gmm":
        return _analizar(estrategia="gmm")
    if nombre == "sin_particulas":
        vacio = {k: np.full((80, 80), np.nan) for k in COLUMNAS}
        return _analizar({"intensidad": np.zeros((80, 80)), **vacio})
    if nombre == "solo_espectral":
        canales, _ = generar_imagen_muestra(semilla=3)
        df = generar_calibracion("espectral", n_por_polimero=60, semilla=0)
        cal = Calibracion.desde_dataframe(df, columnas=_columnas("espectral"))
        solo = {k: canales[k] for k in ("intensidad", "g_esp", "s_esp")}
        return analizar_muestra(solo, cal), solo
    canales, _ = generar_imagen_muestra(semilla=3)
    canales["g_flim"] = np.full_like(canales["g_flim"], np.nan)  # ningún phasor FLIM válido
    return _analizar(canales)


@pytest.mark.skipif(CHROME is None, reason="necesita Chrome o Chromium")
@pytest.mark.parametrize("caso", ["con_verdad", "sin_rechazo", "gmm", "sin_particulas",
                                  "solo_espectral", "phasor_invalido"])
def test_recorrido_en_navegador(tmp_path, caso):
    resultado, canales = _caso(caso)
    ruta = generar_informe_explorador(resultado, canales, tmp_path / "i.html",
                                      nombre_muestra=caso, frecuencia_mhz=80.0)
    ruta.write_text(ruta.read_text(encoding="utf-8").replace("</body>", _RECORRIDO + "</body>"),
                    encoding="utf-8")
    salida = subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--window-size=1366,900",
         f"--user-data-dir={tmp_path / 'perfil'}", "--virtual-time-budget=20000",
         "--dump-dom", ruta.as_uri()],
        check=False, capture_output=True, text=True, timeout=120,
    ).stdout
    diagnostico = re.search(r'<pre id="diag">DIAG(.*?)FIN</pre>', salida, re.DOTALL)
    assert diagnostico, "el recorrido no terminó"
    informe = json.loads(diagnostico.group(1).replace("&lt;", "<").replace("&gt;", ">")
                         .replace("&amp;", "&"))
    assert informe["fallos"] == []
    assert informe["pasos"] >= 9


def test_control_de_adquisicion_exige_fecha_equipo_y_protocolo():
    resultado, canales = _analizar()

    def control():
        datos = construir_datos(resultado, canales, nombre_muestra="m")
        return next(c for c in datos["controles"] if "adquisición" in c["texto"])

    resultado.calibracion.metadatos.update(origen="x", fecha="2026-01-01")
    assert not control()["ok"] and "equipo" in control()["detalle"]
    resultado.calibracion.metadatos.update(equipo="y", protocolo_envejecimiento="z")
    assert control()["ok"]
