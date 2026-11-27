"""Referencia de evaluación por BFS y métricas de eficiencia de la DQN."""

from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np

from ..env import DROP, MOVES, PICK, WarehouseEnv, can_pick, in_delivery, is_collision
from ..evaluacion import escribir_csv, escribir_json
from ..recompensa import crear_entorno


def ruta_minima(env: WarehouseEnv) -> tuple[int, ...] | None:
    """BFS desde un reset real, con transiciones unitarias del simulador.

    La fase de carga basta para el grafo. La identidad del objeto portado
    afecta a la observación, pero no a movimientos ni a la entrega. Se suma
    cada desplazamiento a las coordenadas físicas como hace WarehouseEnv.
    """
    inicio = (*env.agent_pos, env.agent_has_object)
    objetos = tuple(env.objects)
    pendientes = deque([inicio])
    padres = {inicio: None}
    while pendientes:
        estado = pendientes.popleft()
        x, y, carga = estado
        recogida = not carga and any(can_pick((x, y), obj) for obj in objetos)
        if (recogida and not env.drop) or (carga and in_delivery(x, y)):
            acciones = [DROP if carga else PICK]
            while padres[estado] is not None:
                estado, accion = padres[estado]
                acciones.append(accion)
            return tuple(reversed(acciones))

        for accion, (dx, dy) in MOVES.items():
            siguiente = x + dx, y + dy, carga
            if siguiente not in padres and not is_collision(*siguiente[:2]):
                padres[siguiente] = estado, accion
                pendientes.append(siguiente)
        if recogida:
            siguiente = x, y, True
            if siguiente not in padres:
                padres[siguiente] = estado, PICK
                pendientes.append(siguiente)
    return None


@lru_cache(maxsize=10_000)
def minimo_escenario(nivel: int, semilla: int) -> int:
    """Reconstruye el estado de doble precisión y verifica la ruta en el simulador."""
    with crear_entorno(nivel) as env:
        env.reset(seed=semilla)
        ruta = ruta_minima(env)
        if ruta is None:
            raise ValueError(f"No hay ruta de éxito en E{nivel}, semilla {semilla}.")
        for i, accion in enumerate(ruta, 1):
            _, _, term, trunc, info = env.step(accion)
            if trunc or term != (i == len(ruta)):
                raise RuntimeError(f"Ruta BFS no reproducible en E{nivel}, semilla {semilla}.")
        if info["evento"] != ("recogida" if nivel == 1 else "entrega"):
            raise RuntimeError(f"La ruta BFS no completa E{nivel}, semilla {semilla}.")
        return len(ruta)


def leer_episodios(ruta: Path) -> list[dict]:
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def _exito(fila: dict) -> bool:
    return fila["exito"] in (True, "True")


def intervalo_wilson(positivos: int, n: int) -> list[float]:
    """Intervalo bilateral de Wilson del 95 % para una proporción."""
    z = 1.959963984540054
    p = positivos / n
    centro = p + z**2 / (2 * n)
    radio = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    factor = 1 + z**2 / n
    return [max(0., (centro - radio) / factor), min(1., (centro + radio) / factor)]


def resumir_eficiencia(filas: list[dict]) -> dict:
    exitos = [f for f in filas if f["exito"]]
    n = len(filas)
    if not n:
        raise ValueError("Se necesitan episodios para calcular la eficiencia.")
    excesos = [f["pasos_adicionales"] for f in exitos]
    n_optimos = excesos.count(0)
    n_choques = sum(f["evento_final"] == "choque" for f in filas)

    def media(datos):
        return float(np.mean(datos)) if datos else None

    def mediana(datos):
        return float(np.median(datos)) if datos else None

    return {
        "episodios": n, "exitos": len(exitos), "tasa_exito": len(exitos) / n,
        "ic95_exito_wilson": intervalo_wilson(len(exitos), n),
        "ic95_choque_wilson": intervalo_wilson(n_choques, n),
        "tasa_choque": n_choques / n,
        "tasa_entrega_fallida": sum(f["evento_final"] == "entrega_fallida" for f in filas) / n,
        "tasa_truncamiento": sum(f["evento_final"] == "truncamiento" for f in filas) / n,
        "tasa_corte": sum(f["evento_final"] == "corte" for f in filas) / n,
        "pasos_dqn_media_global": media([f["pasos_dqn"] for f in filas]),
        "pasos_dqn_mediana_global": mediana([f["pasos_dqn"] for f in filas]),
        "pasos_minimos_media_exitos": media([f["pasos_minimos"] for f in exitos]),
        "pasos_minimos_mediana_exitos": mediana([f["pasos_minimos"] for f in exitos]),
        "pasos_dqn_media_exitos": media([f["pasos_dqn"] for f in exitos]),
        "pasos_dqn_mediana_exitos": mediana([f["pasos_dqn"] for f in exitos]),
        "exceso_media": media(excesos),
        "exceso_mediana": mediana(excesos),
        "exceso_de": float(np.std(excesos)) if excesos else None,
        "exceso_maximo": max(excesos) if excesos else None,
        "exceso_percentiles": {str(p): float(np.percentile(excesos, p))
                               for p in (5, 25, 50, 75, 90, 95, 99)} if excesos else None,
        "trayectorias_optimas": n_optimos,
        "tasa_optimas_exitos": n_optimos / len(exitos) if exitos else None,
        "tasa_optimas_global": n_optimos / n,
        "eficiencia_media_exitos": media([f["eficiencia"] for f in exitos]),
        "eficiencia_global": media([f["eficiencia"] for f in filas]),
        "tasa_recogida": sum(f["recogidas"] > 0 for f in filas) / n,
        "pasos_media_recogida_exitos": media([f["paso_recogida"] for f in exitos
                                             if f["paso_recogida"] is not None]),
        "pasos_media_transporte_exitos": media([f["pasos_recogida_entrega"] for f in exitos
                                               if f["pasos_recogida_entrega"] is not None]),
    }


def calcular(nivel: int, episodios: list[dict]) -> tuple[dict, list[dict]]:
    filas = []
    for episodio in episodios:
        seed = int(episodio["seed"])
        pasos = int(episodio["pasos"])
        minimo = minimo_escenario(nivel, seed)
        exito = _exito(episodio)
        if exito and pasos < minimo:
            raise ValueError(f"La DQN figura con menos pasos que la ruta BFS para {seed}.")
        recogida = episodio.get("paso_recogida")
        transporte = episodio.get("pasos_recogida_entrega")
        filas.append({
            "seed": seed, "exito": exito, "evento_final": episodio["evento_final"],
            "pasos_minimos": minimo, "pasos_dqn": pasos,
            "pasos_adicionales": pasos - minimo if exito else None,
            "eficiencia": minimo / pasos if exito else 0.,
            "recogidas": int(episodio["recogidas"]),
            "sin_efecto": int(episodio["sin_efecto"]),
            "paso_recogida": int(recogida) if recogida else None,
            "pasos_recogida_entrega": int(transporte) if transporte else None,
        })
    return resumir_eficiencia(filas), filas


def exportar(nivel: int, episodios: list[dict], salida: Path) -> tuple[dict, list[dict]]:
    metricas, filas = calcular(nivel, episodios)
    salida.mkdir(parents=True, exist_ok=True)
    if (salida / "eficiencia.json").exists():
        raise FileExistsError(salida / "eficiencia.json")
    escribir_csv(salida / "eficiencia.csv", filas)
    escribir_json(salida / "eficiencia.json", metricas)
    return metricas, filas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--episodios", type=Path, required=True, help="CSV de la evaluación DQN.")
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    datos, _ = exportar(args.entorno, leer_episodios(args.episodios), args.salida)
    print(json.dumps(datos, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
