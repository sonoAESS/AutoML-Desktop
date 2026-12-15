"""Prueba de humo del ejecutable construido.

Se salta sola si no hay binario, para que `pytest -q` siga valiendo en un
clon recién descargado. En el CI se ejecuta después de PyInstaller y es lo
único que comprueba el paquete real: el resto de tests miran el código.

El ejecutable es `onefile`: todos los plugins, bibliotecas y recursos viajan
dentro del propio fichero. Por eso la estructura se inspecciona leyendo el
archivo CArchive de PyInstaller, sin depender de una carpeta `_internal/`.

Comprueba dos cosas:

1. **Estructura**: que dentro del ejecutable estén los plugins que la
   aplicación necesita (`platforms`, `imageformats`) y que no se hayan colado
   los que el `.spec` elimina. Un recorte de más aquí no da error hasta que
   alguien abre la aplicación.
2. **Arranque**: que el proceso siga vivo quince segundos después de lanzarlo
   con la plataforma `offscreen` y que no haya escrito una traza.

La ruta se puede forzar con `AUTOML_BINARY`; si no, se busca el binario en
`dist/`.
"""

import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent


def _ruta_binario() -> Path:
    forzada = os.environ.get("AUTOML_BINARY")
    if forzada:
        return Path(forzada)
    nombre = (
        "AutoML_MEC_Desktop.exe" if sys.platform == "win32" else "AutoML_MEC_Desktop"
    )
    return RAIZ / "dist" / nombre


BINARIO = _ruta_binario()

pytestmark = pytest.mark.skipif(
    not BINARIO.is_file(), reason="no hay binario compilado en dist/"
)


@lru_cache(maxsize=1)
def _entradas() -> frozenset[str]:
    """Nombres de todos los ficheros empaquetados dentro del ejecutable."""
    readers = pytest.importorskip(
        "PyInstaller.archive.readers",
        reason="hace falta PyInstaller para leer el paquete",
    )
    archivo = readers.CArchiveReader(str(BINARIO))
    return frozenset(nombre.replace("\\", "/") for nombre in archivo.toc)


def _archivos_qt(nombre: str) -> list[str]:
    """Rutas relativas dentro de una carpeta de Qt del ejecutable.

    PyInstaller monta los plugins en `PySide6/Qt/...` en Linux y macOS, pero
    en `PySide6/...` en Windows: el wheel de PySide6 cambia de raíz según el
    sistema (`qt_rel_dir` en el hook de PyInstaller). Buscar solo una de las
    dos rutas deja el test roto en el otro sistema, y peor: en verde sin
    comprobar nada si se salta con un `return`.
    """
    prefijos = ("PySide6/Qt/plugins/", "PySide6/plugins/")
    if nombre == "translations":
        prefijos = ("PySide6/Qt/translations/", "PySide6/translations/")
    for prefijo in prefijos:
        dentro = [n[len(prefijo) :] for n in _entradas() if n.startswith(prefijo)]
        if dentro:
            return dentro
    pytest.fail(
        f"no encuentro «{nombre}» dentro del ejecutable; ¿cambió el layout de PySide6?"
    )


def test_el_paquete_trae_los_plugins_necesarios():
    archivos = _archivos_qt("plugins")
    presentes = {n.split("/", 1)[0] for n in archivos}

    for necesario in ("platforms", "imageformats", "iconengines"):
        assert necesario in presentes, f"falta el plugin «{necesario}»"

    # El icono de la app es un SVG: sin estos dos, la ventana sale sin icono.
    formatos = {
        n.split("/", 1)[1]
        for n in archivos
        if n.startswith("imageformats/") and "/" in n
    }
    assert any("qsvg" in n for n in formatos), "falta imageformats/qsvg"

    # Recortes del .spec: si vuelven, es que el filtro dejó de aplicarse.
    for sobrante in ("qmltooling", "virtualkeyboard", "tls", "sqldrivers"):
        assert sobrante not in presentes, f"no se recortó el plugin «{sobrante}»"

    assert not any("qgtk3" in n for n in _entradas()), "no se recortó el tema GTK"


def test_el_paquete_solo_trae_las_traducciones_en_espanol():
    traducciones = _archivos_qt("translations")
    ajenas = [n for n in traducciones if not n.rsplit("/", 1)[-1].endswith("_es.qm")]
    assert not ajenas, f"quedaron traducciones sin usar: {ajenas[:5]}"


def test_el_paquete_trae_los_dos_recursos():
    for nombre in ("resources/escudo-mec.png", "resources/icono-app.svg"):
        assert nombre in _entradas(), f"falta {nombre} dentro del ejecutable"


def test_no_hay_carpeta_internal_al_lado_del_ejecutable():
    assert not (BINARIO.parent / "_internal").exists()


def test_el_binario_arranca_y_no_muere():
    entorno = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    proceso = subprocess.Popen(
        [str(BINARIO)],
        env=entorno,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # 15 s y no 10: en un runner de Windows en frío, con el antivirus
        # revisando 1500 ficheros la primera vez, el arranque se nota.
        time.sleep(15)
        vivo = proceso.poll() is None
    finally:
        if proceso.poll() is None:
            proceso.terminate()
            try:
                proceso.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proceso.kill()
                proceso.wait(timeout=15)

    salida = ""
    try:
        restante_out, restante_err = proceso.communicate(timeout=5)
        salida = f"{restante_out or ''}{restante_err or ''}"
    except (subprocess.TimeoutExpired, ValueError):
        pass

    assert vivo, "el binario murió al arrancar. Salida:\n" + salida[-3000:]
    for sintoma in ("Traceback", "ModuleNotFoundError", "cannot open shared object"):
        assert (
            sintoma not in salida
        ), f"el binario arrancó con «{sintoma}»:\n{salida[-3000:]}"
