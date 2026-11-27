"""Pruebas del almacén. Desde la raíz: python -m pytest final_practice/tests."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# Conserva los imports desde final_practice, también al llamar pytest desde la raíz.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sesion_2.env import (
    ENTORNOS,
    WarehouseEnv,
    PICK,
    DROP,
    LEFT,
    UP,
    FIXED_OBJECTS,
)
from src.sesion_2.recompensa import (
    crear_entorno,
    potencial,
    recompensa,
    recompensa_para_entorno,
)
from src.sesion_2.agente import (
    ConfigDQN, ExploracionTresFases, crear_agente_dqn, preparar_observaciones, transferir_pesos,
)
from src.sesion_2.evaluacion import semillas_banco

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
def test_recompensa_es_finita(nivel):
    funcion = recompensa_para_entorno(nivel)
    obs = np.zeros(11, dtype=np.float32)
    evento = "recogida" if nivel == 1 else "entrega"
    r = funcion(obs, PICK, obs.copy(), evento)
    assert np.isscalar(r) and np.isfinite(r)


@pytest.mark.parametrize("nivel,dimension", [(1, 15), (2, 18), (3, 18)])
@pytest.mark.parametrize("representacion", ["compacta", "geometrica"])
def test_observation_wrapper(nivel, dimension, representacion):
    env = WarehouseEnv(**ENTORNOS[nivel], recompensa=RECOMPENSA_NULA)
    with preparar_observaciones(env, nivel, representacion) as env2:
        obs, _ = env2.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (dimension - 4 * (representacion == "compacta"),)
        assert obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert env2.observation_space.contains(obs)
        obs, *_ = env2.step(PICK)
        assert env2.observation_space.contains(obs)


def test_recompensa_1_prefiere_exito_y_evitar_choque():
    funcion = recompensa_para_entorno(1)
    obs = np.zeros(11, dtype=np.float32)
    r_normal = funcion(obs, 0, obs.copy(), "movimiento")
    r_exito = funcion(obs, PICK, obs.copy(), "recogida")
    r_choque = funcion(obs, LEFT, obs.copy(), "choque")
    assert r_exito > r_normal > r_choque


@pytest.mark.parametrize("nivel", [1, 2, 3])
def test_main_comprobar_todos_los_entornos(nivel):
    # Detecta importaciones antiguas (NavigationEnv, TileCoder, SARSA...).
    from src.sesion_2.main import comprobar_entorno

    comprobar_entorno(entorno_id=nivel, seed=42)


@pytest.mark.parametrize("forma", ["script", "modulo"])
def test_main_es_ejecutable_desde_la_raiz(forma):
    raiz = Path(__file__).resolve().parents[2]
    programa = (["-m", "final_practice.src.sesion_2.main"] if forma == "modulo"
                else ["final_practice/src/sesion_2/main.py"])
    proceso = subprocess.run([sys.executable, *programa, "--modo", "comprobar", "--entorno", "3"],
                             cwd=raiz, capture_output=True, text=True, check=True)
    assert "Entorno 3 OK" in proceso.stdout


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


def test_truncamiento_preserva_el_potencial_del_sucesor():
    gamma = 0.95
    with crear_entorno(1, variante="shaping", gamma=gamma, max_steps=2) as env:
        inicio, _ = env.reset(seed=1, options={"posicion": (3.0, 6.5)})
        _, r1, term, trunc, _ = env.step(UP)
        assert not term and not trunc
        final, r2, term, trunc, _ = env.step(UP)
        assert trunc and not term
        esperado = -0.08 * (1 + gamma) + gamma**2 * potencial(final, 1) - potencial(inicio, 1)
        assert r1 + gamma * r2 == pytest.approx(esperado)


def test_episodio_completo_con_shaping_entorno_2():
    gamma = 0.99
    acciones = [PICK, *([UP] * 28), DROP]
    with (crear_entorno(2, variante="shaping", gamma=gamma) as shaped,
          crear_entorno(2) as base):
        inicial = (4.45, 2.0)
        obs, _ = shaped.reset(seed=5, options={"posicion": inicial})
        base.reset(seed=5, options={"posicion": inicial})
        diferencia = 0.0
        for i, accion in enumerate(acciones):
            _, r0, term0, trunc0, info0 = base.step(accion)
            _, r1, term1, trunc1, info1 = shaped.step(accion)
            assert (term0, trunc0, info0) == (term1, trunc1, info1)
            diferencia += gamma**i * (r1 - r0)
            assert term0 is (i == len(acciones) - 1)
            assert not trunc0
        assert info0["evento"] == "entrega"
        assert diferencia == pytest.approx(-potencial(obs, 2))


def test_la_recogida_no_puede_repetirse():
    with crear_entorno(2, variante="shaping") as env:
        env.reset(seed=5, options={"posicion": (4.45, 2.0)})
        _, _, term, _, info = env.step(PICK)
        assert info["evento"] == "recogida" and not term
        _, r, term, _, info = env.step(PICK)
        assert info["evento"] == "sin_efecto" and not term
        assert r < 0


@pytest.mark.parametrize("semilla", [7, 15, 90])
def test_entrega_con_objetos_aleatorios(semilla):
    gamma = 0.97
    with crear_entorno(3, variante="shaping-valor", gamma=gamma) as env:
        datos, _ = env.reset(seed=semilla)
        obs, _ = env.reset(seed=semilla, options={"posicion": (4.45, float(datos[5]))})
        acciones = [PICK, *([UP] * math.ceil((9 - float(datos[5])) / 0.25)), DROP]
        retorno = 0.0
        for i, a in enumerate(acciones):
            _, reward, term, trunc, info = env.step(a)
            retorno += gamma**i * reward
            assert not trunc
            assert term is (i == len(acciones) - 1)
        assert info["evento"] == "entrega"
        base = -0.08 * sum(gamma**i for i in range(len(acciones) - 1))
        base += gamma**(len(acciones) - 1) * 10
        assert retorno == pytest.approx(base - potencial(obs, 3, gamma=gamma, shaping="shaping-valor"))


def test_nivel_3_depende_de_la_posicion_observada_de_los_objetos():
    with preparar_observaciones(crear_entorno(3, variante="shaping"), 3) as env:
        a, _ = env.reset(seed=100, options={"posicion": (4.45, 2.0)})
        cruda_a = env.observacion_inicial.copy()
        b, _ = env.reset(seed=101, options={"posicion": (4.45, 2.0)})
        np.testing.assert_array_equal(a[:2], b[:2])
        assert not np.array_equal(a[2:11], b[2:11])
        assert potencial(cruda_a, 3) != pytest.approx(potencial(env.observacion_inicial, 3))


@pytest.mark.parametrize("accion,posicion,base", [
    (LEFT, (0.3, 7.0), -12), (PICK, (2.6, 3.0), 10),
])
def test_shaping_anula_potencial_terminal(accion, posicion, base):
    with crear_entorno(1, variante="shaping", max_steps=1) as env:
        inicio, _ = env.reset(seed=1, options={"posicion": posicion})
        _, r, term, trunc, _ = env.step(accion)
        assert term and not trunc
        assert r == pytest.approx(base - potencial(inicio, 1))


def test_bancos_semillas_disjuntos_y_repetibles():
    validacion = semillas_banco("validacion", 10, seed=42)
    test = semillas_banco("test", 10, seed=42)
    assert validacion == semillas_banco("validacion", 10, seed=42)
    assert set(validacion).isdisjoint(test)
    assert min(validacion + test) >= 2**64


def test_programa_epsilon_tres_fases():
    programa = ExploracionTresFases(0.8, 0.05, 0.1, 0.5)
    assert programa(1.0) == pytest.approx(0.8)
    assert programa(0.7) == pytest.approx(0.2)
    assert programa(0.5) == programa(0) == pytest.approx(0.05)


def test_transferencia_conserva_q_de_las_cinco_acciones_originales():
    import torch

    with (preparar_observaciones(crear_entorno(1), 1) as env1,
          preparar_observaciones(crear_entorno(2), 2) as env2):
        config = ConfigDQN(red=(16,), buffer_size=128)
        original = crear_agente_dqn(env1, config=config)
        ampliado = crear_agente_dqn(env2, config=config)
        transferir_pesos(original, ampliado, amplia_tarea=True)
        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2[:len(obs1)])
        with torch.no_grad():
            q1 = original.q_net(torch.tensor(obs1[None, :]))
            q2 = ampliado.q_net(torch.tensor(obs2[None, :]))
            objetivo = ampliado.q_net_target(torch.tensor(obs2[None, :]))
        torch.testing.assert_close(q1, q2[:, :5])
        torch.testing.assert_close(q2, objetivo)


def test_entrenamiento_checkpoint_y_evaluacion_determinista(tmp_path):
    import torch
    from stable_baselines3 import DQN

    from src.sesion_2.entrenamiento import entrenar
    from src.sesion_2.evaluacion import OPCIONES_CARGA_DQN, evaluar

    config = ConfigDQN(learning_starts=8, red=(16,), buffer_size=256, n_steps=3,
                       programa_epsilon="tres-fases")
    opciones = dict(entorno_id=1, total_timesteps=64, seed=7, salida=tmp_path,
                    evalua_cada=32, checkpoint_cada=32, episodios_eval=3,
                    limite_validacion=12, config=config)
    modelo = entrenar(**opciones)
    carpeta = modelo.parent
    assert modelo.is_file()
    for nombre in ("configuracion.json", "mejor_modelo.zip", "validacion.csv",
                   "mejor_episodios_validacion.csv", "entrenamiento.csv"):
        assert (carpeta / nombre).is_file()
    evaluar_kwargs = dict(entorno_id=1, modelo=modelo, episodios=3,
                          conjunto="validacion", limite=12)
    assert evaluar(**evaluar_kwargs, salida=tmp_path / "validacion") == evaluar(**evaluar_kwargs)
    with pytest.raises(FileExistsError):
        entrenar(**opciones)
    checkpoint = carpeta / "checkpoints" / "dqn_32_steps.zip"
    continuado = entrenar(**opciones, run_id="continuado", reanudar=checkpoint)
    anterior = DQN.load(checkpoint, custom_objects=OPCIONES_CARGA_DQN)
    posterior = DQN.load(continuado, custom_objects=OPCIONES_CARGA_DQN)
    assert anterior.num_timesteps == 32 and posterior.num_timesteps == 96
    assert posterior._n_updates > anterior._n_updates
    assert not all(torch.equal(a, b) for a, b in zip(
        anterior.q_net.parameters(), posterior.q_net.parameters(), strict=True
    ))
