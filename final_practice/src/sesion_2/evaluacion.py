"""Evaluación independiente de DQN: política determinista y métricas por evento.

Éxito en entorno 1 = "recogida".
Éxito en entornos 2/3 = "entrega" (recoger NO es suficiente).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .agente import preparar_observaciones
    from .recompensa import crear_entorno
else:
    from agente import preparar_observaciones
    from recompensa import crear_entorno


def _abrir_entorno(entorno_id: int, *, render_mode=None):
    env = crear_entorno(entorno_id, render_mode=render_mode)
    try:
        return preparar_observaciones(env, entorno_id)
    except Exception:
        env.close()
        raise


def _episodio(modelo, env, seed: int, *, render: bool = False) -> dict:
    obs, _ = env.reset(seed=seed)
    retorno, pasos, sin_efecto, recogidas = 0.0, 0, 0, 0
    if render:
        env.render()
    while True:
        accion, _ = modelo.predict(obs, deterministic=True)
        obs, recompensa, terminated, truncated, info = env.step(int(accion))
        evento = info["evento"]
        retorno += float(recompensa)
        pasos += 1
        sin_efecto += evento == "sin_efecto"
        recogidas += evento == "recogida"
        if render:
            env.render()
        if terminated or truncated:
            return {
                "seed": seed,
                "retorno": retorno,
                "pasos": pasos,
                "evento_final": evento if terminated else "truncamiento",
                "recogidas": recogidas,
                "sin_efecto": sin_efecto,
            }


def evaluar(
    *,
    entorno_id: int,
    modelo: str | Path,
    episodios: int,
    seed: int,
    salida: str | Path | None = None,
) -> dict:
    """Carga el DQN y evalúa con semillas reproducibles no exploratorias."""
    if entorno_id != 1:
        raise NotImplementedError("Evaluar primero el entorno 1.")
    if episodios <= 0:
        raise ValueError("episodios debe ser positivo.")

    from stable_baselines3 import DQN

    env = _abrir_entorno(entorno_id)
    try:
        agente = DQN.load(str(modelo))
        registros = [
            _episodio(agente, env, seed + k) for k in range(episodios)
        ]
    finally:
        env.close()

    exito_evento = "recogida" if entorno_id == 1 else "entrega"
    exitos = [r for r in registros if r["evento_final"] == exito_evento]

    def proporcion(evento):
        return sum(r["evento_final"] == evento for r in registros) / episodios

    resultado = {
        "entorno": entorno_id,
        "episodios": episodios,
        "seed_eval": seed,
        "tasa_exito": len(exitos) / episodios,
        "tasa_choque": proporcion("choque"),
        "tasa_entrega_fallida": proporcion("entrega_fallida"),
        "tasa_truncamiento": proporcion("truncamiento"),
        "tasa_recogida": sum(r["recogidas"] > 0 for r in registros)
        / episodios,
        "pasos_medios_exitos": (
            float(np.mean([r["pasos"] for r in exitos])) if exitos else None
        ),
        "retorno_medio": float(np.mean([r["retorno"] for r in registros])),
        "fraccion_sin_efecto": sum(r["sin_efecto"] for r in registros)
        / sum(r["pasos"] for r in registros),
    }

    # ============================================================
    # START CODE HERE — AMPLIACIÓN DE EVALUACIÓN
    # TODO [P1] Establecer validación y test independientes, con
    #           semillas fijas (NO seleccionar hiperparámetros sobre test).
    # TODO [P1] Repetir con varias semillas de entrenamiento.
    # TODO [P1] Analizar distribución de pasos, no solo su media.
    # TODO [FUTURO] Para entorno 3, evaluar objetos no vistos en entrenamiento.
    # END CODE HERE
    # ============================================================

    if salida is not None:
        carpeta = Path(salida)
        carpeta.mkdir(parents=True, exist_ok=True)
        (carpeta / "metricas_eval.json").write_text(
            json.dumps(resultado, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with (carpeta / "episodios_eval.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(registros[0]))
            writer.writeheader()
            writer.writerows(registros)
    return resultado


def visualizar(
    *, entorno_id: int, modelo: str | Path, episodios: int, seed: int
) -> None:
    """Ejecuta episodios de la política greedy, mostrando el almacén."""
    if entorno_id != 1:
        raise NotImplementedError("Visualizar primero el entorno 1.")
    if episodios <= 0:
        raise ValueError("episodios debe ser positivo.")
    from stable_baselines3 import DQN

    env = _abrir_entorno(entorno_id, render_mode="human")
    try:
        agente = DQN.load(str(modelo))
        for k in range(episodios):
            resultado = _episodio(agente, env, seed + k, render=True)
            print(
                f"Episodio {k + 1}: {resultado['evento_final']}, "
                f"{resultado['pasos']} pasos."
            )
    finally:
        env.close()
    # TODO [P2] Guardar vídeos para la presentación (al final).
