"""Entrenamiento DQN del almacén: un modelo independiente por entorno.

total_timesteps son pasos de interacción (NO episodios). Cada episodio del
almacén puede durar hasta 20 000 pasos.
"""

from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from .agente import (
        VERSION_REPRESENTACION,
        crear_agente_dqn,
        preparar_observaciones,
    )
    from .recompensa import crear_entorno
else:
    from agente import (
        VERSION_REPRESENTACION,
        crear_agente_dqn,
        preparar_observaciones,
    )
    from recompensa import crear_entorno


def ruta_experimento(salida, entorno_id: int, run_id: str, seed: int) -> Path:
    """Evita mezclar resultados de niveles y semillas distintas."""
    if (
        not run_id
        or any(c in run_id for c in "/\\")
        or run_id.startswith(".")
    ):
        raise ValueError("run_id debe ser un nombre sencillo, sin rutas.")
    return Path(salida) / f"entorno_{entorno_id}" / f"{run_id}_seed_{seed}"


def entrenar(
    *,
    entorno_id: int,
    total_timesteps: int,
    seed: int,
    salida: str | Path,
    run_id: str = "baseline",
    gamma: float = 0.99,
    learning_rate: float = 1e-4,
    checkpoint_cada: int = 0,
    evalua_cada: int = 0,
) -> Path:
    """Entrena y guarda el modelo, Monitor CSV y configuración JSON."""
    if entorno_id != 1:
        raise NotImplementedError("Resolver y evaluar el entorno 1 primero.")
    if total_timesteps <= 0 or checkpoint_cada < 0 or evalua_cada < 0:
        raise ValueError(
            "timesteps debe ser > 0; frecuencias deben ser >= 0."
        )
    if evalua_cada:
        # No fingir una validación sobre posiciones independientes:
        # hay que fijar su protocolo antes de implementar el callback.
        raise NotImplementedError(
            "TODO: validación periódica con semillas fijas."
        )

    try:
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise RuntimeError(
            "Instala stable-baselines3 para entrenar."
        ) from exc

    carpeta = ruta_experimento(salida, entorno_id, run_id, seed)
    if (carpeta / "dqn_model.zip").exists():
        raise FileExistsError(
            f"Ya hay un modelo en {carpeta}; elige otro --run-id "
            "para no sobrescribir los resultados."
        )
    carpeta.mkdir(parents=True, exist_ok=True)
    env = crear_entorno(entorno_id)
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env_transformado = preparar_observaciones(env, entorno_id)
        monitor = Monitor(
            env_transformado,
            filename=str(carpeta / "entrenamiento"),
            info_keywords=("evento",),
        )
        try:
            modelo = crear_agente_dqn(
                monitor, seed=seed, gamma=gamma, learning_rate=learning_rate
            )
            callback = None
            if checkpoint_cada:
                callback = CheckpointCallback(
                    save_freq=checkpoint_cada,
                    save_path=str(carpeta / "checkpoints"),
                    name_prefix="dqn",
                )
            # ============================================================
            # START CODE HERE — EXTENSIONES EXPERIMENTALES
            # TODO [P1] Callback: éxitos, choques, truncamientos,
            #           recogidas, entregas y acciones sin efecto.
            # TODO [P1] Validación periódica: política determinista y
            #           posiciones/semillas fijas, distintas del entrenamiento.
            # TODO [P1] Experimentos con varias semillas e hiperparámetros.
            # TODO [P2] Gráficas basadas en Monitor CSV y validación.
            # END CODE HERE
            # ============================================================
            modelo.learn(total_timesteps=total_timesteps, callback=callback)
            ruta = carpeta / "dqn_model.zip"
            modelo.save(str(ruta))
            config = {
                "entorno": entorno_id,
                "algoritmo": "DQN",
                "total_timesteps": total_timesteps,
                "seed": seed,
                "gamma": gamma,
                "learning_rate": learning_rate,
                "checkpoint_cada": checkpoint_cada,
                "version_representacion": VERSION_REPRESENTACION,
                "run_id": run_id,
                # TODO [P1] Guardar TODOS los hiperparámetros y las
                # versiones de librerías de los experimentos definitivos.
            }
            (carpeta / "configuracion.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return ruta
        finally:
            monitor.close()
    finally:
        env.close()
