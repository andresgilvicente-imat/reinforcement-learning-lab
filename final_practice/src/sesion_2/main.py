"""CLI del almacén, como script directo o como módulo Python."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

if __package__:
    from .agente import ConfigDQN, REPRESENTACIONES, preparar_observaciones
    from .evaluacion import SEMILLAS, evaluar, visualizar
    from .recompensa import RECOMPENSAS, crear_entorno
else:
    from agente import ConfigDQN, REPRESENTACIONES, preparar_observaciones
    from evaluacion import SEMILLAS, evaluar, visualizar
    from recompensa import RECOMPENSAS, crear_entorno

RESULTADOS = Path(__file__).resolve().parent / "experiments" / "resultados"


def build_parser():
    parser = argparse.ArgumentParser(description="Práctica 3: almacén y DQN.")
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--modo", choices=("comprobar", "entrenar", "evaluar", "visualizar", "graficar"),
                        default="comprobar")
    parser.add_argument("--seed", type=int, default=42, help="Semilla de entrenamiento.")
    parser.add_argument("--seed-eval", type=int, help="Semilla raíz del banco elegido.")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Interacciones adicionales al reanudar.")
    parser.add_argument("--episodios-eval", type=int, default=64)
    parser.add_argument("--checkpoint-cada", type=int, default=50_000)
    parser.add_argument("--evalua-cada", type=int, default=10_000)
    parser.add_argument("--limite-validacion", type=int, default=256,
                        help="Corte auxiliar de validación (0 usa el horizonte oficial).")
    parser.add_argument("--run-id", default="baseline")
    parser.add_argument("--salida", type=Path, default=RESULTADOS)
    parser.add_argument("--modelo", type=Path, help="Por defecto, mejor_modelo.zip si existe.")
    parser.add_argument("--reanudar", type=Path, help="Checkpoint con su replay comprimido.")
    parser.add_argument("--transferir", type=Path, help="Inicializa los pesos desde el nivel anterior.")
    parser.add_argument("--resultados", type=Path,
                        help="Directorio de evaluación o grabación, o archivo PNG para graficar.")
    parser.add_argument("--conjunto", choices=SEMILLAS, default="test")
    parser.add_argument("--representacion", choices=REPRESENTACIONES, default="geometrica")
    parser.add_argument("--recompensa", choices=RECOMPENSAS, default="shaping")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hilos", type=int, default=1)
    parser.add_argument("--graficas", action="store_true")
    parser.add_argument("--grabacion", action="store_true")
    parser.add_argument("--escenarios", nargs="+", type=int,
                        help="Semillas completas (columna seed de la evaluación).")
    parser.add_argument("--corridas", type=Path, nargs="+", help="Carpetas para comparar en una gráfica.")
    for campo in fields(ConfigDQN):
        argumentos = {"default": campo.default, "type": type(campo.default)}
        if campo.name == "red":
            argumentos.update(nargs="+", type=int)
        if campo.name == "programa_epsilon":
            argumentos.update(choices=("lineal", "tres-fases"))
        parser.add_argument("--" + campo.name.replace("_", "-"), **argumentos)
    return parser


def comprobar_entorno(entorno_id: int, seed: int, representacion: str = "geometrica"):
    """Comprueba las interfaces oficial y transformada sin entrenar."""
    from stable_baselines3.common.env_checker import check_env

    with crear_entorno(entorno_id) as oficial:
        obs, _ = oficial.reset(seed=seed)
        assert oficial.observation_space.contains(obs)
        check_env(oficial, warn=False)
        env = preparar_observaciones(oficial, entorno_id, representacion)
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        check_env(env, warn=False)
        print(f"Entorno {entorno_id} OK | {env.action_space.n} acciones | "
              f"{env.observation_space.shape[0]} características.")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.modo == "comprobar":
        comprobar_entorno(args.entorno, args.seed, args.representacion)
        return
    if __package__:
        from .entrenamiento import entrenar, ruta_experimento
    else:
        from entrenamiento import entrenar, ruta_experimento

    carpeta = ruta_experimento(args.salida, args.entorno, args.run_id, args.seed)
    mejor = carpeta / "mejor_modelo.zip"
    modelo = args.modelo or (mejor if mejor.is_file() else carpeta / "dqn_model.zip")
    if args.modo == "entrenar":
        config = ConfigDQN(**{campo.name: getattr(args, campo.name) for campo in fields(ConfigDQN)})
        ruta = entrenar(
            entorno_id=args.entorno, total_timesteps=args.timesteps, seed=args.seed,
            salida=args.salida, run_id=args.run_id, config=config,
            checkpoint_cada=args.checkpoint_cada, evalua_cada=args.evalua_cada,
            episodios_eval=args.episodios_eval, seed_eval=args.seed_eval,
            limite_validacion=args.limite_validacion or None, representacion=args.representacion,
            variante=args.recompensa, device=args.device, hilos=args.hilos,
            graficas=args.graficas, reanudar=args.reanudar, transferir=args.transferir,
        )
        print(f"Modelo guardado en {ruta}.")
        return

    if args.modo == "graficar":
        if __package__:
            from .graficas import graficar
        else:
            from graficas import graficar
        graficar(args.corridas or [carpeta], args.resultados or carpeta / "comparacion.png")
        return

    import torch

    torch.set_num_threads(args.hilos)
    destino_base = modelo.parent if args.modelo else carpeta
    if args.modo == "evaluar":
        destino = args.resultados or destino_base / f"evaluacion_{args.conjunto}"
        metricas = evaluar(
            entorno_id=args.entorno, modelo=modelo, episodios=args.episodios_eval,
            seed=args.seed_eval, salida=destino, conjunto=args.conjunto, device=args.device,
            limite=(args.limite_validacion or None)
            if args.conjunto in ("validacion", "seleccion") else None,
        )
        print(json.dumps(metricas, indent=2, ensure_ascii=False))
    else:
        destino = args.resultados or (destino_base / "grabaciones" if args.grabacion else None)
        visualizar(entorno_id=args.entorno, modelo=modelo, episodios=args.episodios_eval,
                   seed=args.seed_eval, salida=destino, semillas=args.escenarios, device=args.device)


if __name__ == "__main__":
    main()
