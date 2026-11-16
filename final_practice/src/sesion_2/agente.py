"""Representación del estado y construcción del agente DQN (Práctica 3, sesión 2).

Un solo modelo debe resolver cada entorno completo. Por ahora desarrollamos
el entorno 1; la representación se ampliará al 2 y 3 más adelante.
"""

from __future__ import annotations

VERSION_REPRESENTACION = "pendiente_v1"


def preparar_observaciones(env, entorno_id: int):
    """Devuelve un Gymnasium ObservationWrapper para el almacén.

    La observación original tiene 11 elementos:
    posición del agente, tres posiciones de objetos, lleva_objeto,
    colisión y entrega. NO utilizar imágenes como entrada.
    """
    if entorno_id != 1:
        raise NotImplementedError("Primero diseñar y evaluar el entorno 1.")

    # ============================================================
    # START CODE HERE — INGENIERÍA DE VARIABLES
    # TODO [P0] Definir variables para localizar y recoger UNO de los objetos:
    #           posición del agente, posiciones de los tres objetos y
    #           relaciones espaciales útiles (dx, dy, distancia, etc.).
    # TODO [P0] Tener presentes las estanterías: distancia euclídea por sí
    #           sola no representa la posibilidad de llegar sin colisión.
    # TODO [P0] Implementar gym.ObservationWrapper y transformar reset/step.
    # TODO [P0] Declarar observation_space: Box, shape correcto, float32.
    # TODO [P0] Normalizar entradas y descartar valores NaN/inf.
    # TODO [P1] Garantizar la MISMA transformación al entrenar y evaluar.
    # TODO [P1] Actualizar VERSION_REPRESENTACION cuando se implemente.
    # TODO [FUTURO] Añadir lleva_objeto, objetivo de entrega y posiciones
    #               variables para los entornos 2 y 3.
    raise NotImplementedError(
        "TODO: representación del estado del entorno 1."
    )
    # END CODE HERE
    # ============================================================


def crear_agente_dqn(
    env, *, seed: int = 42, gamma: float = 0.99, learning_rate: float = 1e-4
):
    """Crea un DQN con MlpPolicy; hiperparámetros iniciales, NO optimizados."""
    try:
        from stable_baselines3 import DQN
    except ImportError as exc:
        raise RuntimeError(
            "Instala stable-baselines3 para entrenar DQN."
        ) from exc

    # ============================================================
    # START CODE HERE — CONFIGURACIÓN DEL ALGORITMO
    # TODO [P0] Justificar el uso de DQN (acciones discretas, entrada vectorial).
    # TODO [P1] Ajustar exploración, learning_starts, buffer_size, batch_size,
    #           train_freq, target_update_interval y arquitectura de la red.
    # TODO [P1] Comparar semillas y separar ajuste de hiperparámetros y test.
    return DQN(
        "MlpPolicy",
        env,
        seed=seed,
        gamma=gamma,
        learning_rate=learning_rate,
        verbose=1,
    )
    # END CODE HERE
    # ============================================================
