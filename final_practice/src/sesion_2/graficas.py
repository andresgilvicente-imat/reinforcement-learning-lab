"""Curvas por interacción y comparación de configuraciones y semillas."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _leer(ruta):
    if not ruta.is_file() or not ruta.stat().st_size:
        return []
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def _dibujar_entreno(ejes, carpeta, etiqueta, color):
    filas = _leer(carpeta / "entrenamiento.csv")
    if not filas:
        return
    x = np.asarray([int(f["interacciones"]) for f in filas])
    ventana = min(100, len(x))
    for eje, valores in zip(ejes, (
        [float(f["retorno"]) for f in filas], [int(f["pasos"]) for f in filas],
        [f["exito"] == "True" for f in filas], [f["evento_final"] == "choque" for f in filas],
        [float(f["epsilon"]) for f in filas],
    ), strict=True):
        media = np.convolve(valores, np.ones(ventana) / ventana, mode="valid")
        eje.plot(x[ventana - 1:], media, label=etiqueta, color=color, alpha=0.8)


def _dibujar_validacion(ejes, grupos):
    claves = ("tasa_exito", "pasos_medios_exitos", "tasa_choque", "tasa_corte_evaluacion")
    for configuracion, corridas in grupos.items():
        por_paso = defaultdict(list)
        for carpeta in corridas:
            for fila in _leer(carpeta / "validacion.csv"):
                por_paso[int(fila["interacciones"])].append(fila)
        pasos = sorted(por_paso)
        for eje, clave in zip(ejes, claves, strict=True):
            xs, medias, desv = [], [], []
            for paso in pasos:
                mediciones = [float(f[clave]) for f in por_paso[paso] if f[clave] != ""]
                if mediciones:
                    xs.append(paso)
                    medias.append(np.mean(mediciones))
                    desv.append(np.std(mediciones))
            if xs:
                eje.plot(xs, medias, marker=".", label=f"{configuracion} (n={len(corridas)})")
                eje.fill_between(xs, np.asarray(medias) - desv, np.asarray(medias) + desv, alpha=0.13)


def graficar(carpeta_corridas: list[Path], destino: Path) -> None:
    """Una curva por semilla en entrenamiento. Media ± DE en validación."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if destino.exists():
        raise FileExistsError(destino)
    grupos = defaultdict(list)
    fig, ejes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    ejes = ejes.ravel()
    titulos = ("Retorno en entrenamiento", "Duración en entrenamiento", "Éxito en entrenamiento",
               "Choque en entrenamiento", "Epsilon", "Éxito en validación",
               "Pasos en éxitos de validación", "Choque en validación", "Corte en validación")
    for i, carpeta in enumerate(carpeta_corridas):
        config = json.loads((carpeta / "configuracion.json").read_text(encoding="utf-8"))
        nombre = f"E{config['entorno']} {config['run_id']}"
        grupos[nombre].append(carpeta)
        _dibujar_entreno(ejes[:5], carpeta, f"{nombre} s{config['seed']}", f"C{i % 10}")
    _dibujar_validacion(ejes[5:], grupos)
    for eje, titulo in zip(ejes, titulos, strict=True):
        eje.set_title(titulo)
        eje.set_xlabel("Pasos de interacción acumulados")
        eje.xaxis.set_major_locator(MaxNLocator(nbins=6))
        eje.xaxis.set_major_formatter(
            FuncFormatter(lambda valor, _: f"{valor / 1000:g} k" if valor else "0")
        )
        eje.grid(alpha=0.25)
        if eje.lines:
            eje.legend(fontsize="x-small")
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=145)
    plt.close(fig)
