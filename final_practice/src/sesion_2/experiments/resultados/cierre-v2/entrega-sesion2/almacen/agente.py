"""Características geométricas y construcción de la DQN del almacén."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

import gymnasium as gym
import numpy as np

if __package__:
    from .env import (AGENT_RADIUS, DELIVERY_AREA, HEIGHT, MOVES, PICKUP_DISTANCE, SHELVES, WIDTH,
                      can_pick, in_delivery)
else:
    from env import (AGENT_RADIUS, DELIVERY_AREA, HEIGHT, MOVES, PICKUP_DISTANCE, SHELVES, WIDTH,
                     can_pick, in_delivery)

VERSION_REPRESENTACION = "geometria-v1"
REPRESENTACIONES = ("compacta", "geometrica", "geometrica-binaria")
VERSIONES_REPRESENTACION = dict.fromkeys(REPRESENTACIONES[:2], VERSION_REPRESENTACION)
VERSIONES_REPRESENTACION["geometrica-binaria"] = "geometria-binaria-v2"
_RADIO_RECOGIDA = AGENT_RADIUS + PICKUP_DISTANCE
_OBSTACULOS = tuple(
    (x - AGENT_RADIUS, x + w + AGENT_RADIUS, y - AGENT_RADIUS, y + h + AGENT_RADIUS)
    for x, y, w, h in SHELVES
)


def _holgura(x: float, y: float) -> float:
    """Distancia firmada L-infinito al obstáculo o al perímetro más cercano."""
    margen = min(x - AGENT_RADIUS, WIDTH - AGENT_RADIUS - x,
                 y - AGENT_RADIUS, HEIGHT - AGENT_RADIUS - y)
    return min(margen, *(max(l - x, x - r, b - y, y - t) for l, r, b, t in _OBSTACULOS))


class ObservacionAlmacen(gym.ObservationWrapper):
    """Posición, objetos y geometría local, sin filtrar ninguna acción."""

    def __init__(self, env: gym.Env, entorno_id: int, representacion: str):
        super().__init__(env)
        if entorno_id not in (1, 2, 3) or representacion not in REPRESENTACIONES:
            raise ValueError("Nivel o representación no disponible.")
        if env.action_space.n != (5 if entorno_id == 1 else 6):
            raise ValueError("El espacio de acciones no corresponde al nivel indicado.")
        self.representacion = representacion
        self.observacion_inicial: np.ndarray
        self.con_entrega = entorno_id != 1
        self.binaria = representacion == "geometrica-binaria"
        dimension = (11 + 4 * (representacion != "compacta") + 3 * self.con_entrega
                     + self.binaria * (1 + self.con_entrega))
        self.observation_space = gym.spaces.Box(
            low=-1, high=1, shape=(dimension,), dtype=np.float32,
        )

    def reset(self, **kwargs):
        cruda, info = self.env.reset(**kwargs)
        self.observacion_inicial = cruda.copy()
        return self.observation(cruda), info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        x, y = map(float, observation[:2])
        datos = [x / WIDTH, y / HEIGHT]
        objetos = observation[2:8].reshape(3, 2).tolist()
        for ox, oy in objetos:
            dx, dy = ox - x, oy - y
            alcance = (np.hypot(dx, dy) - _RADIO_RECOGIDA) / 2
            datos.extend((dx / WIDTH, dy / HEIGHT, min(float(alcance), 1.0)))
        if self.representacion != "compacta":
            datos.extend(
                max(-1.0, min(1.0, _holgura(x + dx, y + dy) / 0.75))
                for dx, dy in MOVES.values()
            )
        if self.con_entrega:
            lx, by, ancho, alto = DELIVERY_AREA
            margen_x = min(x - lx, lx + ancho - x)
            margen_y = min(y - by, by + alto - y)
            datos.extend((float(observation[8]), max(-1.0, margen_x / 2.5),
                          max(-1.0, margen_y / 2.5)))
        if self.binaria:
            datos.append(float(not observation[8] and any(can_pick((x, y), o) for o in objetos)))
            if self.con_entrega:
                datos.append(float(in_delivery(x, y)))
        return np.asarray(datos, dtype=np.float32)


def preparar_observaciones(env, entorno_id: int, representacion: str = "geometrica"):
    return ObservacionAlmacen(env, entorno_id, representacion)


@dataclass(frozen=True)
class ConfigDQN:
    gamma: float = 0.99
    learning_rate: float = 5e-4
    red: tuple[int, ...] = (128, 128)
    buffer_size: int = 100_000
    batch_size: int = 64
    learning_starts: int = 1_000
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 750
    n_steps: int = 1
    epsilon_inicial: float = 1.0
    epsilon_final: float = 0.03
    fraccion_exploracion: float = 0.65
    meseta_epsilon: float = 0.05
    programa_epsilon: str = "lineal"

    def __post_init__(self):
        if not 0 < self.gamma < 1 or not 0 < self.learning_rate or not isfinite(self.learning_rate):
            raise ValueError("Se requiere 0 < gamma < 1 y learning_rate positivo.")
        if min(self.buffer_size, self.batch_size, self.train_freq, self.gradient_steps,
               self.target_update_interval, self.n_steps, *self.red) <= 0 or not self.red:
            raise ValueError("Los tamaños y frecuencias de DQN deben ser positivos.")
        if self.learning_starts < 0 or self.buffer_size <= self.n_steps:
            raise ValueError("learning_starts debe ser >= 0 y buffer_size mayor que n_steps.")
        if not 0 <= self.epsilon_final <= self.epsilon_inicial <= 1:
            raise ValueError("Se requiere 0 <= epsilon final <= epsilon inicial <= 1.")
        if not 0 <= self.meseta_epsilon < self.fraccion_exploracion <= 1:
            raise ValueError("La meseta debe preceder al final del decaimiento.")
        if self.programa_epsilon not in ("lineal", "tres-fases"):
            raise ValueError("Programa epsilon desconocido.")


@dataclass(frozen=True)
class ExploracionTresFases:
    inicio: float
    fin: float
    meseta: float
    estabilizacion: float

    def __call__(self, progreso_restante: float) -> float:
        cumplido = 1 - progreso_restante
        if cumplido <= self.meseta:
            return self.inicio
        if cumplido >= self.estabilizacion:
            return self.fin
        fraccion = (cumplido - self.meseta) / (self.estabilizacion - self.meseta)
        if self.fin == 0:
            return self.inicio * (1 - fraccion)
        return self.inicio * (self.fin / self.inicio) ** fraccion


def configurar_exploracion(modelo, config: ConfigDQN) -> None:
    if config.programa_epsilon == "tres-fases":
        modelo.exploration_schedule = ExploracionTresFases(
            config.epsilon_inicial, config.epsilon_final,
            config.meseta_epsilon, config.fraccion_exploracion,
        )


def crear_agente_dqn(
    env, *, seed: int = 42, gamma: float = 0.99, learning_rate: float = 5e-4,
    config: ConfigDQN | None = None, device: str = "cpu",
):
    """Una MLP produce los Q de todas las acciones del nivel."""
    from stable_baselines3 import DQN

    config = config or ConfigDQN(gamma=gamma, learning_rate=learning_rate)
    parametros = asdict(config)
    red = parametros.pop("red")
    parametros.pop("programa_epsilon")
    parametros.pop("meseta_epsilon")
    parametros["exploration_initial_eps"] = parametros.pop("epsilon_inicial")
    parametros["exploration_final_eps"] = parametros.pop("epsilon_final")
    parametros["exploration_fraction"] = parametros.pop("fraccion_exploracion")
    modelo = DQN("MlpPolicy", env, seed=seed, device=device, policy_kwargs={"net_arch": list(red)},
                 **parametros)
    configurar_exploracion(modelo, config)
    return modelo


def transferir_pesos(origen, destino, *, amplia_tarea: bool, entradas_adicionales: int = 0) -> None:
    """Inicializa una sola red. La fase adicional entra con pesos cero."""
    import torch
    from torch import nn

    capas_origen = [capa for capa in origen.q_net.q_net if isinstance(capa, nn.Linear)]
    capas_destino = [capa for capa in destino.q_net.q_net if isinstance(capa, nn.Linear)]
    if len(capas_origen) != len(capas_destino):
        raise ValueError("La transferencia requiere la misma arquitectura oculta.")
    with torch.no_grad():
        for i, (anterior, nueva) in enumerate(zip(capas_origen, capas_destino, strict=True)):
            mas_entradas = (3 * amplia_tarea + entradas_adicionales) if i == 0 else 0
            mas_acciones = 1 if amplia_tarea and i == len(capas_origen) - 1 else 0
            if (nueva.in_features != anterior.in_features + mas_entradas
                    or nueva.out_features != anterior.out_features + mas_acciones):
                raise ValueError("Dimensiones incompatibles para transferir DQN.")
            compartidas, entradas = anterior.weight.shape
            nueva.weight[:compartidas, :entradas].copy_(anterior.weight)
            nueva.weight[:compartidas, entradas:].zero_()
            nueva.bias[:compartidas].copy_(anterior.bias)
            if mas_acciones:
                nueva.weight[compartidas:].zero_()
                nueva.bias[compartidas:].fill_(-2.0)
        destino.q_net_target.load_state_dict(destino.q_net.state_dict())
