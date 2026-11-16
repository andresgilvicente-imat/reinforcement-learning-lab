"""Pruebas del almacén y contratos del código propio.

Ejecutar desde src/:
    python -m pytest tests/test_entorno.py -v

Los tests del código aún no implementado quedan SKIPPED, no "PASSED".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# src/tests/test_entorno.py -> src/ (permite ejecutar pytest desde cualquier cwd)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sesion_2.env import (
    ENTORNOS,
    WarehouseEnv,
    PICK,
    DROP,
    LEFT,
    FIXED_OBJECTS,
)
from src.sesion_2.recompensa import (
    crear_entorno,
    recompensa,
    recompensa_para_entorno,
)
from src.sesion_2.agente import preparar_observaciones

RECOMPENSA_NULA = lambda *_: 0.0


@pytest.mark.parametrize("nivel,acciones", [(1, 5), (2, 6), (3, 6)])
def test_espacios_de_accion_y_observacion(nivel, acciones):
    env = WarehouseEnv(**ENTORNOS[nivel], recompensa=RECOMPENSA_NULA)
    try:
        obs, _ = env.reset(seed=123)
        assert env.action_space.n == acciones
        assert obs.shape == (11,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
    finally:
        env.close()


def test_recogida_termina_entorno_1():
    env = WarehouseEnv(**ENTORNOS[1], recompensa=RECOMPENSA_NULA)
    try:
        env.reset(seed=3, options={"posicion": (2.6, 3.0)})
        obs, _, term, trunc, info = env.step(PICK)
        assert info["evento"] == "recogida"
        assert term and not trunc and obs[8] == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("nivel", [2, 3])
def test_recogida_no_termina_entornos_entrega(nivel):
    env = WarehouseEnv(**ENTORNOS[nivel], recompensa=RECOMPENSA_NULA)
    try:
        env.reset(seed=4, options={"posicion": (2.6, 3.0)})
        if nivel == 3:
            # Poner el agente a distancia segura de un objeto sorteado.
            obj_x, obj_y = env.objects[0]
            env.agent_pos = (obj_x + 0.6, obj_y)
        obs, _, term, trunc, info = env.step(PICK)
        assert info["evento"] == "recogida"
        assert not term and not trunc and obs[8] == 1.0
    finally:
        env.close()


def test_soltar_fuera_es_fracaso():
    env = WarehouseEnv(**ENTORNOS[2], recompensa=RECOMPENSA_NULA)
    try:
        env.reset(seed=5, options={"posicion": (2.6, 3.0)})
        env.step(PICK)
        obs, _, term, trunc, info = env.step(DROP)
        assert info["evento"] == "entrega_fallida"
        assert term and not trunc and obs[8] == 0.0 and obs[10] == 0.0
    finally:
        env.close()


def test_soltar_en_zona_es_exito():
    env = WarehouseEnv(**ENTORNOS[2], recompensa=RECOMPENSA_NULA)
    try:
        env.reset(seed=6)
        # Preparar artificialmente la situación justo antes de la entrega:
        # prueba de transición, no de búsqueda de ruta.
        env.agent_pos = (4.0, 9.5)
        env.held = 0
        obs, _, term, trunc, info = env.step(DROP)
        assert info["evento"] == "entrega"
        assert term and not trunc and obs[10] == 1.0
    finally:
        env.close()


def test_choque_es_terminal():
    env = WarehouseEnv(**ENTORNOS[1], recompensa=RECOMPENSA_NULA)
    try:
        env.reset(seed=7, options={"posicion": (0.3, 7.0)})
        obs, _, term, trunc, info = env.step(LEFT)
        assert info["evento"] == "choque"
        assert term and not trunc and obs[9] == 1.0
    finally:
        env.close()


def test_semilla_reproduce_posiciones():
    env = WarehouseEnv(**ENTORNOS[3], recompensa=RECOMPENSA_NULA)
    try:
        obs1, _ = env.reset(seed=1234)
        obs2, _ = env.reset(seed=1234)
        np.testing.assert_array_equal(obs1, obs2)
    finally:
        env.close()


@pytest.mark.parametrize("nivel", [1, 2, 3])
def test_recompensa_es_finita_cuando_se_implemente(nivel):
    funcion = recompensa_para_entorno(nivel)
    obs = np.zeros(11, dtype=np.float32)
    evento = "recogida" if nivel == 1 else "entrega"
    try:
        r = funcion(obs, PICK, obs.copy(), evento)
    except NotImplementedError:
        pytest.skip(f"Recompensa del entorno {nivel} todavía pendiente.")
    assert np.isscalar(r) and np.isfinite(r)


def test_observation_wrapper_cuando_se_implemente():
    env = WarehouseEnv(**ENTORNOS[1], recompensa=RECOMPENSA_NULA)
    try:
        try:
            env2 = preparar_observaciones(env, 1)
        except NotImplementedError:
            pytest.skip("Ingeniería de variables todavía pendiente.")
        obs, _ = env2.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert env2.observation_space.contains(obs)
        obs, *_ = env2.step(PICK)
        assert env2.observation_space.contains(obs)
    finally:
        env.close()


def test_recompensa_1_prefiere_exito_y_evitar_choque():
    funcion = recompensa_para_entorno(1)
    obs = np.zeros(11, dtype=np.float32)
    try:
        r_normal = funcion(obs, 0, obs.copy(), "movimiento")
        r_exito = funcion(obs, PICK, obs.copy(), "recogida")
        r_choque = funcion(obs, LEFT, obs.copy(), "choque")
    except NotImplementedError:
        pytest.skip("Diseño de recompensa 1 pendiente.")
    assert r_exito > r_normal > r_choque


def test_main_comprobar_entorno_1():
    # Detecta importaciones antiguas (NavigationEnv, TileCoder, SARSA...).
    from src.sesion_2.main import comprobar_entorno

    comprobar_entorno(entorno_id=1, seed=42)


# ---------------------------------------------------------
# Contrato: la fábrica selecciona SIEMPRE la recompensa del nivel.
# ---------------------------------------------------------
@pytest.mark.parametrize(
    "nivel,acciones,aleatorios,soltar",
    [
        (1, 5, False, False),
        (2, 6, False, True),
        (3, 6, True, True),
    ],
)
def test_crear_entorno_configura_nivel_y_recompensa(
    nivel, acciones, aleatorios, soltar
):
    env = crear_entorno(nivel)
    try:
        assert env.action_space.n == acciones
        assert env.random_objects is aleatorios
        assert env.drop is soltar
        assert env.recompensa is recompensa_para_entorno(nivel)
        obs, _ = env.reset(seed=123)
        assert obs.shape == (11,)
    finally:
        env.close()


def test_crear_entorno_acepta_opciones_adicionales():
    env = crear_entorno(1, max_steps=17)
    try:
        assert env.max_steps == 17
    finally:
        env.close()


@pytest.mark.parametrize("nivel", [0, 4, -1])
def test_crear_entorno_rechaza_nivel_desconocido(nivel):
    with pytest.raises(ValueError, match="Entorno desconocido"):
        crear_entorno(nivel)


@pytest.mark.parametrize(
    "clave,valor",
    [
        ("recompensa", RECOMPENSA_NULA),
        ("drop", True),
        ("random_objects", True),
    ],
)
def test_crear_entorno_no_acepta_configuracion_incoherente(clave, valor):
    with pytest.raises(TypeError, match="se determinan automáticamente"):
        crear_entorno(1, **{clave: valor})


def test_recompensa_por_defecto_no_silencia_error():
    obs = np.zeros(11, dtype=np.float32)
    with pytest.raises(RuntimeError, match="crear_entorno"):
        recompensa(obs, 0, obs, "movimiento")
