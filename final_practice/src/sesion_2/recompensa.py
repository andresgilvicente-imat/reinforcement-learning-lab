"""Recompensas del almacén y fábrica que inyecta la correspondiente a cada nivel."""

from __future__ import annotations

from functools import lru_cache, partial

if __package__:
    from .env import AGENT_RADIUS, AGENT_STEP, DELIVERY_AREA, ENTORNOS, FIXED_OBJECTS, SHELVES, WarehouseEnv
else:
    from env import AGENT_RADIUS, AGENT_STEP, DELIVERY_AREA, ENTORNOS, FIXED_OBJECTS, SHELVES, WarehouseEnv

VERSION_RECOMPENSA = "almacen-v1"
RECOMPENSAS = ("base", "shaping", "shaping-valor")
BASE = {
    "movimiento": -0.08,
    "choque": -12.0,
    "recogida": -0.08,
    "entrega": 10.0,
    "entrega_fallida": -14.0,
    "sin_efecto": -0.35,
}
_PASO_BAJO = SHELVES[0][1] - AGENT_RADIUS - 0.02
_PASO_ALTO = SHELVES[0][1] + SHELVES[0][3] + AGENT_RADIUS + 0.02


def _rectangulos_recogida(objetos):
    """Dos pequeñas zonas accesibles dentro del radio de cada objeto."""
    for (ox, oy), (sx, _, sw, _) in zip(objetos, SHELVES):
        yield ox - 0.68, sx - AGENT_RADIUS - 0.02, oy - 0.38, oy + 0.38
        yield sx + sw + AGENT_RADIUS + 0.02, ox + 0.68, oy - 0.38, oy + 0.38


_RECTANGULOS_FIJOS = tuple(_rectangulos_recogida(FIXED_OBJECTS))
_EJES = tuple(x for x, _ in FIXED_OBJECTS)
_DX, _DY, _DW, _DH = DELIVERY_AREA
_ZONA_ENTREGA = (_DX, _DX + _DW, _DY, _DY + _DH)


def _distancia(x, y, rectangulo):
    """Estimación Manhattan con desvío por los pasillos comunes."""
    l, r, b, t = rectangulo
    tx = min(max(x, l), r)
    ty = min(max(y, b), t)
    dx = abs(tx - x)
    izquierda, derecha = (x, tx) if x <= tx else (tx, x)
    if any(izquierda <= eje < derecha for eje in _EJES):
        return dx + min(abs(y - _PASO_ALTO) + abs(ty - _PASO_ALTO),
                        abs(y - _PASO_BAJO) + abs(ty - _PASO_BAJO))
    return dx + abs(ty - y)


def _costes_recogida_entrega(rectangulos):
    return tuple(
        (zona, _distancia((zona[0] + zona[1]) / 2, (zona[2] + zona[3]) / 2,
                          _ZONA_ENTREGA) + AGENT_STEP)
        for zona in rectangulos
    )


_COSTES_FIJOS_ENTREGA = _costes_recogida_entrega(_RECTANGULOS_FIJOS)


@lru_cache(maxsize=1024)
def _costes_objetos_variables(coordenadas):
    objetos = zip(coordenadas[::2], coordenadas[1::2], strict=True)
    return _costes_recogida_entrega(_rectangulos_recogida(objetos))


def potencial(obs, entorno_id: int, *, gamma=0.99, shaping=True) -> float:
    """Potencial escalar de entrenamiento, omitido en la observación del agente."""
    x, y = map(float, obs[:2])
    if entorno_id == 1:
        distancia = min(_distancia(x, y, zona) for zona in _RECTANGULOS_FIJOS)
    elif obs[8] == 1:
        distancia = _distancia(x, y, _ZONA_ENTREGA)
    else:
        costes = (_costes_objetos_variables(tuple(map(float, obs[2:8])))
                  if entorno_id == 3 else _COSTES_FIJOS_ENTREGA)
        distancia = min(_distancia(x, y, zona) + coste for zona, coste in costes)
    if shaping == "shaping-valor":
        descuento = gamma ** (distancia / AGENT_STEP)
        coste = -BASE["movimiento"] * (1 - descuento) / (1 - gamma)
        return BASE["entrega"] * descuento - coste
    return -(0.8 if entorno_id == 1 else 0.6) * distancia


def _con_shaping(base, obs, nueva_obs, entorno_id, terminal, gamma, shaping):
    if not shaping:
        return base
    phi_sig = 0.0 if terminal else potencial(nueva_obs, entorno_id, gamma=gamma, shaping=shaping)
    return base + gamma * phi_sig - potencial(obs, entorno_id, gamma=gamma, shaping=shaping)


def recompensa_1(obs, accion, nueva_obs, evento, *, gamma=0.99, shaping=False) -> float:
    """Éxito terminal al recoger cualquiera de los objetos."""
    base = 10.0 if evento == "recogida" else BASE[evento]
    return _con_shaping(base, obs, nueva_obs, 1, evento in ("recogida", "choque"),
                        gamma, shaping)


def recompensa_2(obs, accion, nueva_obs, evento, *, gamma=0.99, shaping=False) -> float:
    """La recogida paga el coste de un paso y la entrega concede el éxito."""
    return _recompensa_entrega(obs, nueva_obs, evento, 2, gamma, shaping)


def recompensa_3(obs, accion, nueva_obs, evento, *, gamma=0.99, shaping=False) -> float:
    """La señal de recogida depende de las coordenadas observadas en el episodio."""
    return _recompensa_entrega(obs, nueva_obs, evento, 3, gamma, shaping)


def _recompensa_entrega(obs, nueva_obs, evento, entorno_id, gamma, shaping):
    terminal = evento in ("entrega", "choque", "entrega_fallida")
    return _con_shaping(BASE[evento], obs, nueva_obs, entorno_id, terminal, gamma, shaping)


def recompensa_para_entorno(entorno_id: int):
    funciones = {1: recompensa_1, 2: recompensa_2, 3: recompensa_3}
    try:
        return funciones[entorno_id]
    except KeyError as exc:
        raise ValueError(f"Entorno desconocido: {entorno_id}") from exc


def crear_entorno(entorno_id: int, *, variante: str = "base", gamma: float = 0.99, **kwargs):
    """Vincula la recompensa al nivel y al descuento que utiliza el agente."""
    if any(clave in kwargs for clave in ("random_objects", "drop", "recompensa")):
        raise TypeError("random_objects, drop y recompensa se determinan automáticamente.")
    if variante not in RECOMPENSAS or not 0 < gamma < 1:
        raise ValueError("Variante de recompensa o gamma inválidos.")
    funcion = recompensa_para_entorno(entorno_id)
    if variante != "base":
        funcion = partial(funcion, gamma=gamma, shaping=variante)
    return WarehouseEnv(**ENTORNOS[entorno_id], recompensa=funcion, **kwargs)


def recompensa(obs, accion, nueva_obs, evento) -> float:
    """El constructor oficial carece de contexto de nivel para este fallback."""
    raise RuntimeError("Recompensa sin configurar. Usa crear_entorno(1), (2) o (3).")
