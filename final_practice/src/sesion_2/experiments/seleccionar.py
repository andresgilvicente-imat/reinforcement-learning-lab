"""Compara configuraciones en un segundo banco de validación, sin consultar test."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import torch

from ..evaluacion import escribir_csv, escribir_json, evaluar, leer_configuracion


def _criterio(fila):
    pasos = fila["pasos_medios_exitos"]
    return fila["tasa_exito"], -pasos if pasos is not None else -float("inf"), -fila["tasa_choque"]


def seleccionar(entorno, corridas, salida, episodios, seed, limite):
    salida.mkdir(parents=True, exist_ok=False)
    por_config = defaultdict(list)
    firmas = {}
    for corrida in corridas:
        modelo = corrida / "mejor_modelo.zip"
        config = leer_configuracion(modelo)
        nombre = config["run_id"]
        firma = (config["dqn"], config["variante"], config["representacion"],
                 config["total_timesteps"], config.get("transferencia_origen"))
        if nombre in firmas and firma != firmas[nombre]:
            raise ValueError(f"{nombre} agrupa hiperparámetros o presupuestos distintos.")
        firmas[nombre] = firma
        if any(f["seed_entrenamiento"] == config["seed"] for f in por_config[nombre]):
            raise ValueError(f"Semilla de entrenamiento repetida en {nombre}.")
        if config["seeds_validacion"] and seed == (config["seeds_validacion"][0] >> 32) % 2**32:
            raise ValueError("Usa un banco de selección diferente al empleado durante el entrenamiento.")
        fila = evaluar(entorno_id=entorno, modelo=modelo, episodios=episodios, seed=seed,
                       conjunto="validacion", salida=salida / corrida.name, limite=limite)
        por_config[nombre].append({"run_id": nombre, "seed_entrenamiento": config["seed"], **fila})
        print(f"{corrida.name} | éxito {fila['tasa_exito']:.1%} | "
              f"pasos éxito {fila['pasos_medios_exitos']}", flush=True)
    filas = []
    for nombre, datos in por_config.items():
        exitos = [r["tasa_exito"] for r in datos]
        pasos = [r["pasos_medios_exitos"] for r in datos if r["pasos_medios_exitos"] is not None]
        filas.append({
            "run_id": nombre, "semillas": len(datos), "tasa_exito": mean(exitos),
            "desv_tasa_exito": pstdev(exitos), "pasos_medios_exitos": mean(pasos) if pasos else None,
            "tasa_choque": mean(r["tasa_choque"] for r in datos),
        })
    filas.sort(key=_criterio, reverse=True)
    elegida = filas[0]
    mejor = max(por_config[elegida["run_id"]], key=_criterio)
    escribir_csv(salida / "por_semilla.csv", [fila for grupo in por_config.values() for fila in grupo])
    escribir_csv(salida / "por_configuracion.csv", filas)
    resultado = {"entorno": entorno, "seed_seleccion": seed, "episodios": episodios,
                 "limite_auxiliar": limite, "configuracion": elegida, "modelo_elegido": mejor}
    escribir_json(salida / "seleccion.json", resultado)
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--corridas", type=Path, nargs="+", required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--episodios", type=int, default=128)
    parser.add_argument("--seed", type=int, default=9113)
    parser.add_argument("--limite", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seleccionado = seleccionar(args.entorno, args.corridas, args.salida, args.episodios,
                               args.seed, args.limite or None)
    print(f"Modelo elegido mediante validación: {seleccionado['modelo_elegido']['modelo']}")


if __name__ == "__main__":
    main()
