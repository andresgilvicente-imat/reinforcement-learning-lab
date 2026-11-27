"""Reproduce fallos de políticas greedy y localiza repeticiones físicas exactas."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import hypot
from pathlib import Path

import torch

from ..env import (ACTION_NAMES, AGENT_RADIUS, DELIVERY_AREA, DROP, MOVES, PICK,
                   PICKUP_DISTANCE, UP, can_pick, in_delivery, is_collision)
from ..evaluacion import _abrir_entorno, _cargar, escribir_csv, escribir_json
from .eficiencia import leer_episodios, minimo_escenario

_RADIO = AGENT_RADIUS + PICKUP_DISTANCE


def estado_fisico(env) -> tuple:
    return env.agent_pos, env.held, tuple(env.objects), env.collision, env.delivery


def clasificar(traza: list[dict], inicio_ciclo: int | None) -> tuple[str, list[str]]:
    if traza[-1]["evento"] == "entrega_fallida":
        return "entrega_fuera_de_zona", []
    segmento = traza[inicio_ciclo:] if inicio_ciclo is not None else traza
    etiquetas = []
    if any(f["puede_recoger"] and f["accion"] != PICK for f in segmento):
        etiquetas.append("recogida_disponible_no_ejecutada")
    if inicio_ciclo is not None:
        acciones = {f["accion"] for f in segmento}
        if acciones <= MOVES.keys():
            return "ciclo_movimiento", etiquetas
        if acciones == {PICK} and not segmento[0]["carga"] and not segmento[0]["puede_recoger"]:
            return "recogida_fuera_de_alcance", etiquetas
        if acciones == {DROP} and not segmento[0]["carga"]:
            return "soltar_sin_carga", etiquetas
    return (etiquetas[0] if etiquetas else "otros"), etiquetas


def reproducir(agente, env, seed: int, limite_auxiliar: int | None = None) -> tuple[dict, list[dict]]:
    observacion, _ = env.reset(seed=seed)
    oficial = env.unwrapped
    visitados = {}
    traza = []
    inicio_ciclo = None
    terminal = None
    while True:
        clave = estado_fisico(oficial)
        if clave in visitados:
            inicio_ciclo = visitados[clave]
            break
        visitados[clave] = len(traza)
        with torch.inference_mode():
            tensor, _ = agente.policy.obs_to_tensor(observacion)
            q = agente.q_net(tensor)[0].detach().cpu().tolist()
        accion = max(range(len(q)), key=q.__getitem__)
        ordenados = sorted(q)
        x, y = oficial.agent_pos
        carga = oficial.agent_has_object
        posiciones = [oficial.agent_pos if i == oficial.held else obj
                      for i, obj in enumerate(oficial.objects)]
        distancias = [hypot(x - ox, y - oy) for ox, oy in posiciones]
        lx, by, ancho, alto = DELIVERY_AREA
        dx, dy = MOVES[UP]
        arriba = x + dx, y + dy
        fila = {
            "paso": len(traza) + 1, "posicion": (x, y), "x": x, "y": y,
            "observacion_cruda": oficial._get_obs().tolist(),
            "caracteristicas": observacion.tolist(),
            "accion": accion, "nombre_accion": ACTION_NAMES[accion],
            "q": q, "margen_q_1_2": ordenados[-1] - ordenados[-2],
            "distancias_objetos": distancias, "margenes_recogida": [_RADIO - d for d in distancias],
            "radio_recogida": _RADIO,
            "puede_recoger": not carga and any(can_pick((x, y), o) for o in oficial.objects),
            "carga": carga, "objeto_portado": oficial.held,
            "dentro_entrega": in_delivery(x, y),
            "margen_entrega_x": min(x - lx, lx + ancho - x),
            "margen_entrega_y": min(y - by, by + alto - y),
            "arriba_permite_entrega": carga and not is_collision(*arriba) and in_delivery(*arriba),
        }
        observacion, _, term, trunc, info = env.step(accion)
        traza.append({**fila, "evento": info["evento"]})
        if term or trunc:
            terminal = "truncamiento" if trunc else info["evento"]
            break
        if limite_auxiliar is not None and len(traza) >= limite_auxiliar:
            terminal = "corte"
            break
    categoria, etiquetas = clasificar(traza, inicio_ciclo)
    ciclo = traza[inicio_ciclo:] if inicio_ciclo is not None else []
    return {
        "seed": seed, "categoria": categoria, "etiquetas": etiquetas,
        "evento_terminal_reproducido": terminal, "pasos_simulados": len(traza),
        "inicio_ciclo_indice_0": inicio_ciclo,
        "periodo": len(ciclo) if ciclo else None,
        "acciones_ciclo": [t["nombre_accion"] for t in ciclo],
        "posiciones_ciclo": [t["posicion"] for t in ciclo],
        "recogida_disponible_en_ciclo": any(t["puede_recoger"] for t in ciclo),
        "recogida_observada": any(t["evento"] == "recogida" for t in traza),
        "posicion_entrega_fallida": traza[-1]["posicion"] if terminal == "entrega_fallida" else None,
        "arriba_permite_entrega": traza[-1]["arriba_permite_entrega"]
        if terminal == "entrega_fallida" else None,
    }, traza


def diagnosticar(nivel: int, modelo: Path, episodios: list[dict], salida: Path) -> dict:
    salida.mkdir(parents=True, exist_ok=False)
    agente, cfg = _cargar(modelo, nivel, "cpu")
    resultados = []
    with _abrir_entorno(nivel, cfg["representacion"], cfg["variante"], cfg["dqn"]["gamma"]) as env:
        for episodio in episodios:
            if episodio["exito"] in (True, "True"):
                continue
            seed = int(episodio["seed"])
            evento = episodio["evento_final"]
            limite = int(episodio["pasos"]) if evento == "corte" else None
            fila, traza = reproducir(agente, env, seed, limite)
            verificado = (fila["evento_terminal_reproducido"] == evento
                          and fila["pasos_simulados"] == int(episodio["pasos"])) or (
                              evento in ("truncamiento", "corte") and fila["periodo"] is not None
                              and fila["pasos_simulados"] <= int(episodio["pasos"]))
            resultados.append({**fila, "evento_registrado": evento, "coincide": verificado,
                               "pasos_dqn": int(episodio["pasos"]),
                               "pasos_minimos": minimo_escenario(nivel, seed)})
            escribir_csv(salida / f"traza_{seed}.csv", traza)
    datos = {"episodios": len(episodios), "fallos": len(resultados),
             "coincidencias": sum(r["coincide"] for r in resultados),
             "por_categoria": dict(Counter(r["categoria"] for r in resultados)),
             "casos": resultados}
    escribir_json(salida / "diagnostico.json", datos)
    escribir_csv(salida / "diagnostico.csv", resultados)
    return datos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--episodios", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    resumen = diagnosticar(args.entorno, args.modelo, leer_episodios(args.episodios), args.salida)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
