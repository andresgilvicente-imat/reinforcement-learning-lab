"""Interfaz de línea de comandos de la sesión 2.

Ejecutar desde src/sesion_2: python main.py --modo comprobar --entorno 1
O desde src: python -m sesion_2.main --modo comprobar --entorno 1
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description="Práctica 3: almacén y DQN.")
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--modo",
        choices=("comprobar", "entrenar", "evaluar", "visualizar"),
        default="comprobar",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Semilla de entrenamiento."
    )
    parser.add_argument(
        "--seed-eval",
        type=int,
        default=2627,
        help="Semilla INDEPENDIENTE de evaluación.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Pasos de entrenamiento, no episodios (provisional).",
    )
    parser.add_argument("--episodios-eval", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--checkpoint-cada",
        type=int,
        default=0,
        help="Frecuencia de guardado de checkpoints (0=ninguno).",
    )
    parser.add_argument(
        "--evalua-cada",
        type=int,
        default=0,
        help="Validación periódica (TODO; 0=desactivada).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="baseline",
        help="Identificador del experimento.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path(__file__).resolve().parent
        / "experiments"
        / "resultados",
    )
    parser.add_argument(
        "--modelo",
        type=Path,
        default=None,
        help="Ruta al .zip del DQN; por defecto usa run-id y seed.",
    )
    # TODO [P2] Añadir --graficas cuando se diseñen las curvas de validación.
    return parser


def comprobar_entorno(entorno_id: int, seed: int):
    """Prueba rápida del entorno oficial sin depender de recompensas pendientes."""
    if __package__:
        from .env import ENTORNOS, WarehouseEnv
    else:
        from env import ENTORNOS, WarehouseEnv

    env = WarehouseEnv(
        **ENTORNOS[entorno_id], recompensa=lambda *_: 0.0, max_steps=20
    )
    try:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        assert obs.shape == (11,)
        for _ in range(20):
            accion = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(accion)
            assert obs.shape == (11,) and reward == 0.0
            if terminated or truncated:
                env.reset()
        print(f"Entorno {entorno_id} OK: {env.action_space.n} acciones.")
    finally:
        env.close()


def main():
    args = build_parser().parse_args()
    if args.modo == "comprobar":
        comprobar_entorno(args.entorno, args.seed)
        return

    if args.entorno != 1:
        raise SystemExit("Primero debemos resolver y evaluar el entorno 1.")

    if __package__:
        from .entrenamiento import entrenar, ruta_experimento
        from .evaluacion import evaluar, visualizar
    else:
        from entrenamiento import entrenar, ruta_experimento
        from evaluacion import evaluar, visualizar

    carpeta = ruta_experimento(
        args.salida, args.entorno, args.run_id, args.seed
    )
    modelo = args.modelo or (carpeta / "dqn_model.zip")
    try:
        if args.modo == "entrenar":
            ruta = entrenar(
                entorno_id=args.entorno,
                total_timesteps=args.timesteps,
                seed=args.seed,
                salida=args.salida,
                run_id=args.run_id,
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                checkpoint_cada=args.checkpoint_cada,
                evalua_cada=args.evalua_cada,
            )
            print(f"Modelo guardado: {ruta}")
        elif args.modo == "evaluar":
            metricas = evaluar(
                entorno_id=args.entorno,
                modelo=modelo,
                episodios=args.episodios_eval,
                seed=args.seed_eval,
                salida=carpeta / "evaluacion",
            )
            for clave, valor in metricas.items():
                print(f"{clave}: {valor}")
        else:
            visualizar(
                entorno_id=args.entorno,
                modelo=modelo,
                episodios=args.episodios_eval,
                seed=args.seed_eval,
            )
    except NotImplementedError as exc:
        raise SystemExit(f"Pendiente de implementar: {exc}") from exc


if __name__ == "__main__":
    main()
