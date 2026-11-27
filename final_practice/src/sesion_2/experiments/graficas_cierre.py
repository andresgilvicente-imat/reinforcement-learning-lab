"""Gráficas de comparación de políticas evaluadas en los mismos escenarios."""

from pathlib import Path
import json

import numpy as np

from .eficiencia import leer_episodios


def comparacion(datos: dict, raiz: Path, destino: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if destino.exists():
        raise FileExistsError(destino)
    fig, ejes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    resultado, fracasos, duracion, excesos, eficiencia, fases = ejes.ravel()
    etiquetas = [n.replace("binaria-v2_seed_", "Binaria ") for n in datos]
    x = np.arange(len(datos))
    ancho = 0.8 / len(datos)
    categorias = sorted(set().union(*(json.loads(
        (raiz / n / "diagnostico" / "diagnostico.json").read_text())["por_categoria"] for n in datos)))
    categorias = [c for c in categorias if c != "entrega_fuera_de_zona"]
    for i, (nombre, m) in enumerate(datos.items()):
        color = f"C{i}"
        etiqueta = etiquetas[i]
        corr = (i - (len(datos) - 1) / 2) * ancho
        p = m["tasa_exito"]
        inf, sup = m["ic95_exito_wilson"]
        resultado.errorbar(i, p, yerr=[[max(0, p - inf)], [max(0, sup - p)]],
                            fmt="o", color=color, capsize=4)
        fracaso = [m[k] for k in ("tasa_choque", "tasa_entrega_fallida", "tasa_truncamiento", "tasa_corte")]
        fracasos.bar(np.arange(4) + corr, fracaso, ancho, color=color, label=etiqueta)
        barras = [m[k] for k in ("pasos_minimos_media_exitos", "pasos_dqn_media_exitos",
                                 "pasos_minimos_mediana_exitos", "pasos_dqn_mediana_exitos")]
        duracion.bar(np.arange(4) + corr, [v or 0 for v in barras], ancho, color=color)
        registros = leer_episodios(raiz / nombre / "eficiencia.csv")
        exceso = sorted(int(f["pasos_adicionales"]) for f in registros if f["pasos_adicionales"] != "")
        if exceso:
            excesos.step(exceso, np.arange(1, len(exceso) + 1) / len(exceso),
                         where="post", color=color)
        eficiencia.bar(np.arange(3) + corr, [m["eficiencia_global"],
                       m["eficiencia_media_exitos"] or 0, m["tasa_optimas_exitos"] or 0], ancho, color=color)
        diag = json.loads((raiz / nombre / "diagnostico" / "diagnostico.json").read_text())
        fases.bar(np.arange(len(categorias) + 2) + corr,
                  [m["tasa_recogida"], p,
                   *(diag["por_categoria"].get(c, 0) / m["episodios"] for c in categorias)],
                  ancho, color=color)
    resultado.set_xticks(x, etiquetas)
    fracasos.set_xticks(range(4), ("Choque", "Entrega\nfallida", "Truncamiento", "Corte"))
    fracasos.legend(fontsize="small")
    duracion.set_xticks(range(4), ("BFS media", "DQN media", "BFS mediana", "DQN mediana"))
    excesos.set_xlabel("Pasos adicionales")
    eficiencia.set_xticks(range(3), ("Global", "En éxitos", "Óptimas en éxitos"))
    fases.set_xticks(range(len(categorias) + 2), ["Recoge", "Completa",
                    *(c.replace("_", "\n", 1).replace("_", " ") for c in categorias)],
                    rotation=22, ha="right")
    titulos = ("Éxito e IC de Wilson del 95 %", "Resultados de fracaso", "Duración de los éxitos",
               "Distribución acumulada del exceso", "Eficiencia frente a BFS", "Fases y bloqueos")
    for eje, titulo in zip(ejes.ravel(), titulos, strict=True):
        eje.set_title(titulo)
        eje.grid(axis="y", alpha=0.25)
    fig.savefig(destino, dpi=145)
    plt.close(fig)
