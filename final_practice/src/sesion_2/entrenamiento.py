"""Entrenamiento, validación y checkpoints de una DQN por nivel."""

from __future__ import annotations

import csv
import gzip
import io
import platform
import re
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

if __package__:
    from .agente import (VERSIONES_REPRESENTACION, ConfigDQN, configurar_exploracion,
                         crear_agente_dqn, transferir_pesos)
    from .evaluacion import (OPCIONES_CARGA_DQN, _abrir_entorno, _inicio, _registrar_paso,
                             evaluar_politica, escribir_csv, escribir_json, leer_configuracion,
                             semillas_banco)
    from .recompensa import VERSION_RECOMPENSA
else:
    from agente import (
        VERSIONES_REPRESENTACION, ConfigDQN, configurar_exploracion, crear_agente_dqn, transferir_pesos,
    )
    from evaluacion import (
        OPCIONES_CARGA_DQN, _abrir_entorno, _inicio, _registrar_paso, evaluar_politica,
        escribir_csv, escribir_json, leer_configuracion, semillas_banco,
    )
    from recompensa import VERSION_RECOMPENSA


def ruta_experimento(salida, entorno_id: int, run_id: str, seed: int) -> Path:
    if not re.fullmatch(r"[\w-]+", run_id):
        raise ValueError("run_id debe ser un nombre sencillo, sin rutas.")
    return Path(salida) / f"entorno_{entorno_id}" / f"{run_id}_seed_{seed}"


def _banco_checkpoint(carpeta: Path, modelo, nombre: str) -> None:
    carpeta.mkdir(exist_ok=True)
    destino = carpeta / f"{nombre}_replay.pkl.gz"
    temporal = carpeta / f".{nombre}_replay.pkl.gz"
    with gzip.open(temporal, "wb", compresslevel=1) as archivo:
        with io.BufferedWriter(archivo) as buffer:
            modelo.save_replay_buffer(buffer)
    temporal.replace(destino)
    ruta = carpeta / f"{nombre}.zip"
    temporal = carpeta / f".{nombre}.zip"
    modelo.save(temporal)
    temporal.replace(ruta)


class RegistroEntrenamiento(BaseCallback):
    def __init__(self, carpeta, entorno_id, env, opciones, seeds, evalua_cada,
                 checkpoint_cada, limite, archivo):
        super().__init__()
        self.carpeta = carpeta
        self.entorno_id = entorno_id
        self.env_almacen = env
        self.opciones = opciones
        self.seeds = seeds
        self.evalua_cada = evalua_cada
        self.checkpoint_cada = checkpoint_cada
        self.limite = limite
        self.archivo = archivo
        self.escritor = None
        self.registro = None
        self.episodios = 0
        self.validaciones = []
        self.mejor = None
        self.ultimo_checkpoint = None
        self.segundos_validacion = 0.0
        self.segundos_checkpoints = 0.0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        done = bool(self.locals["dones"][0])
        truncado = info["TimeLimit.truncated"]
        recompensa = self.locals["rewards"][0]
        if _registrar_paso(self.registro, self.entorno_id, recompensa,
                           done and not truncado, truncado, info["evento"], None):
            self.episodios += 1
            fila = {**self.registro, "interacciones": self.num_timesteps,
                    "episodio": self.episodios, "actualizaciones": self.model._n_updates,
                    "epsilon": (1.0 if self.num_timesteps <= self.model.learning_starts
                                else self.model.exploration_rate)}
            if self.escritor is None:
                self.escritor = csv.DictWriter(self.archivo, fieldnames=list(fila))
                self.escritor.writeheader()
            self.escritor.writerow(fila)
            if self.episodios % 100 == 0:
                self.archivo.flush()
            # DummyVecEnv ya reinició el escenario al detectar done.
            self.registro = _inicio(None, self.env_almacen.observacion_inicial)
        return True

    def _validar(self):
        inicio = perf_counter()
        metricas, registros = evaluar_politica(
            self.model, self.entorno_id, self.seeds, limite=self.limite, **self.opciones
        )
        fila = {"interacciones": self.num_timesteps, "actualizaciones": self.model._n_updates,
                "epsilon": self.model.exploration_rate, **metricas}
        self.validaciones.append(fila)
        escribir_csv(self.carpeta / "validacion.csv", self.validaciones)
        exito, pasos, choque = (metricas[k] for k in
                                ("tasa_exito", "pasos_medios_exitos", "tasa_choque"))
        criterio = (exito, -choque, -metricas["tasa_entrega_fallida"],
                    -(pasos if pasos is not None else float("inf")))
        if self.mejor is None or criterio > self.mejor:
            self.mejor = criterio
            self.model.save(self.carpeta / "mejor_modelo.zip")
            escribir_json(self.carpeta / "mejor_validacion.json", fila)
            escribir_csv(self.carpeta / "mejor_episodios_validacion.csv", registros)
        print(f"Validación E{self.entorno_id} | {self.num_timesteps} pasos | "
              f"éxito {exito:.1%} | choque {choque:.1%} | pasos éxito {pasos}",
              flush=True)
        self.segundos_validacion += perf_counter() - inicio

    def _guardar_si_corresponde(self, frecuencia, ultima):
        return frecuencia and (
            self.num_timesteps // frecuencia > ultima // frecuencia
        )

    def _on_training_start(self):
        self.ultima_validacion = self.num_timesteps
        self.ultimo_guardado = self.num_timesteps
        self.registro = _inicio(None, self.env_almacen.observacion_inicial)

    def _on_rollout_start(self):
        # En SB3 el optimizador del rollout anterior ha concluido en este punto.
        if self.seeds and self._guardar_si_corresponde(self.evalua_cada, self.ultima_validacion):
            self._validar()
            self.ultima_validacion = self.num_timesteps
        if self._guardar_si_corresponde(self.checkpoint_cada, self.ultimo_guardado):
            self._checkpoint()

    def _checkpoint(self):
        inicio = perf_counter()
        self.archivo.flush()
        nombre = f"dqn_{self.num_timesteps}_steps"
        _banco_checkpoint(self.carpeta / "checkpoints", self.model, nombre)
        self.ultimo_guardado = self.num_timesteps
        self.ultimo_checkpoint = nombre
        self.segundos_checkpoints += perf_counter() - inicio

    def _on_training_end(self):
        if self.seeds and self.ultima_validacion != self.num_timesteps:
            self._validar()
        if self._guardar_si_corresponde(self.checkpoint_cada, self.ultimo_guardado):
            self._checkpoint()


def _reanudar(checkpoint: Path, monitor, config: ConfigDQN, seed: int, device: str):
    modelo = DQN.load(checkpoint, env=monitor, device=device, seed=seed,
                      custom_objects=OPCIONES_CARGA_DQN)
    archivo = checkpoint.with_name(f"{checkpoint.stem}_replay.pkl.gz")
    # SB3 admite BufferedReader. Se descomprime al leer el replay.
    with gzip.open(archivo, "rb") as comprimido:
        with io.BufferedReader(comprimido) as buffer_replay:
            modelo.load_replay_buffer(buffer_replay)
    buffer = modelo.replay_buffer
    if buffer.size():
        ultimo = (buffer.pos - 1) % buffer.buffer_size
        if not buffer.dones[ultimo, 0]:
            # El simulador se reinicia. La última transición permite bootstrap
            # pero una muestra n-step no debe cruzar al nuevo episodio.
            buffer.dones[ultimo, 0] = True
            buffer.timeouts[ultimo, 0] = True
    configurar_exploracion(modelo, config)
    return modelo


def entrenar(
    *, entorno_id: int, total_timesteps: int, seed: int, salida: str | Path,
    run_id: str = "baseline", gamma: float = 0.99, learning_rate: float = 5e-4,
    checkpoint_cada: int = 50_000, evalua_cada: int = 10_000,
    episodios_eval: int = 64, seed_eval: int | None = None, limite_validacion: int | None = 256,
    config: ConfigDQN | None = None, representacion: str = "geometrica", variante: str = "shaping",
    device: str = "cpu", hilos: int = 1, graficas: bool = False,
    reanudar: str | Path | None = None, transferir: str | Path | None = None,
) -> Path:
    """Guarda pesos, configuración y métricas en un directorio exclusivo."""
    if (total_timesteps <= 0 or min(checkpoint_cada, evalua_cada) < 0
            or not 0 <= seed < 2**32 or hilos <= 0
            or (limite_validacion is not None and limite_validacion <= 0)):
        raise ValueError("Comprueba pasos, semilla, hilos y frecuencias.")
    config = config or ConfigDQN(gamma=gamma, learning_rate=learning_rate)
    if reanudar is not None and transferir is not None:
        raise ValueError("Elige entre reanudar la misma tarea o transferir a la siguiente.")
    if reanudar is not None:
        reanudar = Path(reanudar)
        previa = leer_configuracion(reanudar)
        if previa["entorno"] != entorno_id:
            raise ValueError("El checkpoint corresponde a otro entorno.")
        config = ConfigDQN(**{**previa["dqn"], "red": tuple(previa["dqn"]["red"])})
        variante, representacion = previa["variante"], previa["representacion"]
    entradas_adicionales = 0
    if transferir is not None:
        transferir = Path(transferir)
        previa = leer_configuracion(transferir)
        cambio = (previa["representacion"], representacion)
        if cambio == ("geometrica", "geometrica-binaria"):
            entradas_adicionales = 2
        misma = previa["representacion"] == representacion
        # De E1 a E2, los prefijos coinciden solo antes de añadir la fase.
        if (previa["entorno"] != entorno_id - 1
                or not (misma or entradas_adicionales)
                or (entorno_id == 2 and previa["representacion"] == "geometrica-binaria")
                or tuple(previa["dqn"]["red"]) != tuple(config.red)):
            raise ValueError("La transferencia requiere el nivel anterior, capas iguales y entradas compatibles.")
    opciones = {"representacion": representacion, "variante": variante, "gamma": config.gamma}
    seeds = semillas_banco("validacion", episodios_eval, seed_eval) if episodios_eval else []
    carpeta = ruta_experimento(salida, entorno_id, run_id, seed)
    carpeta.mkdir(parents=True, exist_ok=False)
    metadatos = {
        "entorno": entorno_id, "algoritmo": "DQN", "politica": "MlpPolicy",
        "total_timesteps": total_timesteps, "seed": seed, "run_id": run_id,
        "representacion": representacion,
        "version_representacion": VERSIONES_REPRESENTACION[representacion],
        "variante": variante, "version_recompensa": VERSION_RECOMPENSA,
        "dqn": asdict(config), "evalua_cada": evalua_cada, "seeds_validacion": seeds,
        "limite_validacion": limite_validacion, "checkpoint_cada": checkpoint_cada,
        "device_solicitado": device, "hilos_torch": hilos, "plataforma": platform.platform(),
        "python": platform.python_version(), "comando": [sys.executable, *sys.argv],
        "checkpoint_origen": str(reanudar.resolve()) if reanudar else None,
        "transferencia_origen": str(transferir.resolve()) if transferir else None,
        "versiones": {p: version(p) for p in
                      ("gymnasium", "stable-baselines3", "torch", "numpy", "matplotlib", "pillow")},
    }
    escribir_json(carpeta / "configuracion.json", metadatos)
    torch.set_num_threads(hilos)
    env = _abrir_entorno(entorno_id, **opciones)
    monitor = Monitor(env, filename=str(carpeta / "monitor"), info_keywords=("evento",))
    inicio = perf_counter()
    try:
        # DQN.load puede fijar semillas globales. Creando el destino después,
        # el comportamiento y el replay parten de la semilla de esta corrida.
        origen = (DQN.load(transferir, device=device, custom_objects=OPCIONES_CARGA_DQN)
                  if transferir else None)
        modelo = (_reanudar(reanudar, monitor, config, seed, device) if reanudar else
                  crear_agente_dqn(monitor, seed=seed, config=config, device=device))
        if origen is not None:
            transferir_pesos(origen, modelo, amplia_tarea=entorno_id == 2,
                             entradas_adicionales=entradas_adicionales)
        metadatos["interacciones_previas"] = (
            origen.num_timesteps + previa.get("interacciones_previas", 0) if origen else
            previa.get("interacciones_previas", 0) + modelo.num_timesteps if reanudar else 0
        )
        metadatos["inicio"] = "transferencia" if origen else "continuacion" if reanudar else "desde_cero"
        escribir_json(carpeta / "configuracion.json", metadatos)
        with (carpeta / "entrenamiento.csv").open("w", newline="", encoding="utf-8") as archivo:
            callback = RegistroEntrenamiento(
                carpeta, entorno_id, env, opciones, seeds, evalua_cada,
                checkpoint_cada, limite_validacion, archivo,
            )
            modelo.learn(total_timesteps=total_timesteps, callback=callback,
                         reset_num_timesteps=reanudar is None)
        ruta = carpeta / "dqn_model.zip"
        modelo.save(ruta)
        segundos = perf_counter() - inicio
        if callback.registro["pasos"]:
            escribir_json(carpeta / "episodio_parcial.json", callback.registro)
        escribir_json(carpeta / "resumen_entrenamiento.json", {
            "segundos": segundos, "interacciones": modelo.num_timesteps,
            "segundos_validacion": callback.segundos_validacion,
            "segundos_checkpoints": callback.segundos_checkpoints,
            "segundos_entrenamiento_aprox": (
                segundos - callback.segundos_validacion - callback.segundos_checkpoints
            ),
            "episodios_ejecucion": callback.episodios, "actualizaciones": modelo._n_updates,
            "dispositivo": str(modelo.device), "epsilon_final": modelo.exploration_rate,
            "ultimo_checkpoint": callback.ultimo_checkpoint,
        })
        if graficas:
            if __package__:
                from .graficas import graficar
            else:
                from graficas import graficar
            graficar([carpeta], carpeta / "aprendizaje.png")
        return ruta
    finally:
        monitor.close()
