"""Contratos de la referencia BFS, el diagnóstico y las entradas del cierre."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3.common.buffers import NStepReplayBuffer
from stable_baselines3.common.env_checker import check_env

from src.sesion_2.agente import ConfigDQN, crear_agente_dqn, preparar_observaciones, transferir_pesos
from src.sesion_2.env import DROP, PICK, UP, can_pick
from src.sesion_2.evaluacion import _cargar, evaluar, leer_configuracion, semillas_banco
from src.sesion_2.experiments.cierre import clave_seleccion
from src.sesion_2.experiments.diagnostico import reproducir
from src.sesion_2.experiments.eficiencia import calcular, minimo_escenario, ruta_minima
from src.sesion_2.recompensa import crear_entorno


@pytest.mark.parametrize("nivel", [1, 2, 3])
@pytest.mark.parametrize("representacion", ["compacta", "geometrica", "geometrica-binaria"])
def test_check_env_y_prefijo_historico(nivel, representacion):
    with (preparar_observaciones(crear_entorno(nivel), nivel, representacion) as env,
          preparar_observaciones(crear_entorno(nivel), nivel, "geometrica") as historico):
        check_env(env, warn=False)
        obs, _ = env.reset(seed=59)
        original, _ = historico.reset(seed=59)
        if representacion == "geometrica-binaria":
            assert obs.shape == ((16,) if nivel == 1 else (20,))
            np.testing.assert_array_equal(obs[:len(original)], original)


def test_fronteras_de_recogida_con_float32():
    frontera = np.float32(4.2)
    dentro = np.nextafter(frontera, np.float32(np.inf))
    fuera = np.nextafter(frontera, np.float32(-np.inf))
    assert can_pick((0., 0.), (0.8, 0.))  # Inclusivo en la física.
    with preparar_observaciones(crear_entorno(1), 1, "geometrica-binaria") as env:
        # x=4.2 se redondea a 4.19999981 en la observación oficial.
        for x, esperado in [(dentro, 1), (frontera, 0), (fuera, 0)]:
            datos, _ = env.reset(seed=2, options={"posicion": (float(x), 2.)})
            assert datos[-1] == esperado
            cruda = env.observacion_inicial.copy()
            cruda[8] = 1
            assert env.observation(cruda)[-1] == 0


@pytest.mark.parametrize("x,y,esperado", [
    (4.0, np.nextafter(np.float32(9), np.float32(-np.inf)), 0),
    (4.0, 9.0, 1),
    (4.0, np.nextafter(np.float32(9), np.float32(np.inf)), 1),
    (2.5, 9.25, 1),
    (np.nextafter(np.float32(2.5), np.float32(-np.inf)), 9.25, 0),
    (7.5, 9.25, 1),
    (np.nextafter(np.float32(7.5), np.float32(np.inf)), 9.25, 0),
])
def test_fronteras_de_entrega(x, y, esperado):
    with preparar_observaciones(crear_entorno(2), 2, "geometrica-binaria") as env:
        obs, _ = env.reset(seed=8, options={"posicion": (x, y)})
        assert obs[-1] == esperado


@pytest.mark.parametrize("nivel,pasos", [(1, 1), (2, 30)])
def test_bfs_exacta_desde_posicion_conocida(nivel, pasos):
    with crear_entorno(nivel) as env:
        env.reset(seed=3, options={"posicion": (4.45, 2.)})
        ruta = ruta_minima(env)
        assert len(ruta) == pasos
        if nivel == 1:
            assert ruta == (PICK,)
        else:
            assert ruta[-1] == DROP and ruta.count(PICK) == 1 and ruta.count(UP) == 28
        assert env.steps == 0
        for n, a in enumerate(ruta, 1):
            _, _, term, trunc, info = env.step(a)
            assert not trunc
            assert term == (n == pasos)
        assert info["evento"] == ("recogida" if nivel == 1 else "entrega")


@pytest.mark.parametrize("nivel", [1, 2, 3])
@pytest.mark.parametrize("seed", [48, 4410, 92831])
def test_rutas_de_semilla_reproducidas_en_simulador(nivel, seed):
    assert 1 <= minimo_escenario(nivel, seed) < 100


def test_metricas_bfs_exito_y_fallo_emparejados():
    seed = 55
    minimo = minimo_escenario(1, seed)
    ok = {"seed": seed, "pasos": minimo, "evento_final": "recogida",
          "exito": "True", "recogidas": 1, "sin_efecto": 0}
    mal = {**ok, "seed": seed + 1, "pasos": 20_000, "evento_final": "truncamiento",
           "exito": "False", "recogidas": 0}
    metricas, filas = calcular(1, [ok, mal])
    assert metricas["tasa_exito"] == metricas["eficiencia_global"] == 0.5
    assert metricas["exceso_media"] == 0 and metricas["trayectorias_optimas"] == 1
    assert filas[1]["pasos_adicionales"] is None and filas[1]["eficiencia"] == 0
    assert metricas["ic95_exito_wilson"][0] < 0.5 < metricas["ic95_exito_wilson"][1]


def test_diagnostico_detecta_punto_fijo_fisico():
    agente = SimpleNamespace(
        policy=SimpleNamespace(obs_to_tensor=lambda obs: (obs, False)),
        q_net=lambda obs: torch.tensor([[0., -1., 0., 0., 1.]]),
    )
    with preparar_observaciones(crear_entorno(1), 1) as env:
        diagnostico, traza = reproducir(agente, env, 1)
        assert diagnostico["categoria"] == "recogida_fuera_de_alcance"
        assert diagnostico["inicio_ciclo_indice_0"] == 0 and diagnostico["periodo"] == 1
        assert traza[0]["margen_q_1_2"] == 1.0 and traza[0]["evento"] == "sin_efecto"


def test_bancos_cierre_disjuntos_y_test_sin_corte():
    bancos = [semillas_banco(n, 100) for n in ("validacion", "seleccion", "test", "test_cierre")]
    assert len(set().union(*bancos)) == 400
    assert semillas_banco("test_cierre", 1000)[:100] == bancos[-1]
    with pytest.raises(ValueError, match="horizonte oficial"):
        evaluar(entorno_id=1, modelo="sin-modelo.zip", episodios=1, conjunto="test_cierre", limite=256)


def test_seleccion_prioriza_seguridad_antes_de_eficiencia():
    base = {"tasa_exito": 1., "tasa_choque": 0., "tasa_entrega_fallida": 0., "exceso_media": 3.}
    peor = {**base, "tasa_choque": 0.01, "exceso_media": 0.}
    assert clave_seleccion(base) > clave_seleccion(peor)


def test_transferencia_e2_e3_ampliada_conserva_q():
    cfg = ConfigDQN(red=(16,), buffer_size=32)
    with (preparar_observaciones(crear_entorno(2), 2, "geometrica") as env2,
          preparar_observaciones(crear_entorno(3), 3, "geometrica-binaria") as env3):
        fuente = crear_agente_dqn(env2, config=cfg)
        destino = crear_agente_dqn(env3, config=cfg)
        transferir_pesos(fuente, destino, amplia_tarea=False, entradas_adicionales=2)
        datos, _ = env3.reset(seed=7)
        datos = torch.from_numpy(datos[None, :])
        with torch.no_grad():
            q = fuente.q_net(datos[:, :-2])
            torch.testing.assert_close(q, destino.q_net(datos))
            torch.testing.assert_close(q, destino.q_net_target(datos))
        assert torch.count_nonzero(destino.q_net.q_net[0].weight[:, -2:]) == 0


@pytest.mark.parametrize("trunc", [False, True])
def test_sb3_nstep_corta_en_fin_y_bootstrap_solo_en_truncamiento(trunc):
    with preparar_observaciones(crear_entorno(1), 1) as env:
        buffer = NStepReplayBuffer(16, env.observation_space, env.action_space,
                                   device="cpu", gamma=0.9, n_steps=3)
        for i, (r, done) in enumerate([(2, False), (3, True), (100, False)]):
            obs = np.full((1, 15), i / 10, dtype=np.float32)
            buffer.add(obs, obs + 0.1, np.array([[PICK]]), np.array([r]),
                       np.array([done]), [{"TimeLimit.truncated": done and trunc}])
        muestra = buffer._get_samples(np.array([0]))
        assert muestra.rewards.item() == pytest.approx(2 + 0.9 * 3)
        assert muestra.discounts.item() == pytest.approx(0.9**2)
        assert muestra.dones.item() == (0 if trunc else 1)
        assert muestra.next_observations[0, 0].item() == pytest.approx(0.2)


@pytest.mark.parametrize("representacion", ["geometrica", "geometrica-binaria"])
def test_carga_configuracion_portable_y_evaluacion(tmp_path, representacion):
    from shutil import copy2

    from src.sesion_2.entrenamiento import entrenar

    ruta = entrenar(
        entorno_id=1, total_timesteps=32, seed=12, salida=tmp_path,
        config=ConfigDQN(red=(16,), buffer_size=64, n_steps=3, learning_starts=4),
        representacion=representacion, evalua_cada=16, checkpoint_cada=16, episodios_eval=2,
        limite_validacion=12,
    )
    destino = tmp_path / "transportado"
    destino.mkdir()
    modelo = destino / "renombrado.zip"
    copy2(ruta, modelo)
    copy2(ruta.parent / "configuracion.json", destino)
    assert leer_configuracion(modelo)["representacion"] == representacion
    original, _ = _cargar(ruta, 1, "cpu")
    cargado, _ = _cargar(modelo, 1, "cpu")
    with preparar_observaciones(crear_entorno(1), 1, representacion) as env:
        obs, _ = env.reset(seed=3)
        assert original.predict(obs, deterministic=True)[0] == cargado.predict(obs, deterministic=True)[0]
    if representacion == "geometrica-binaria":
        checkpoint = ruta.parent / "checkpoints" / "dqn_16_steps.zip"
        continuado = entrenar(entorno_id=1, total_timesteps=8, seed=12, salida=tmp_path,
                              run_id="retoma", reanudar=checkpoint, episodios_eval=0)
        red, cfg = _cargar(continuado, 1, "cpu")
        assert red.num_timesteps == 24
        assert cfg["representacion"] == representacion and cfg["interacciones_previas"] == 16
