"""Recompensas de los tres entornos del almacén.

El env.py del profesor NO se modifica. Los entornos del proyecto deben crearse
con crear_entorno(entorno_id), que configura la dinámica y recompensa adecuadas.

Evitar instanciar WarehouseEnv directamente sin pasar recompensa: su constructor
original no puede determinar por sí solo qué variante se quiere utilizar.
"""

from __future__ import annotations


def recompensa_1(obs, accion, nueva_obs, evento) -> float:
    """Entorno 1: éxito al RECOGER cualquier objeto (cinco acciones)."""
    # ============================================================
    # START CODE HERE — ENTORNO 1
    # TODO [P0] Premiar la recogida; penalizar la colisión y el tiempo.
    # TODO [P0] Decidir qué hacer ante "sin_efecto" (coger demasiado lejos).
    # TODO [P0] Justificar por qué el retorno favorece las rutas cortas.
    # TODO [P1] Probar primero una recompensa base y, si hace falta,
    #           potential-based shaping, sin atraer al agente a una pared.
    #           Para el shaping, coherencia con gamma y estados terminales.
    raise NotImplementedError("TODO: recompensa del entorno 1.")
    # END CODE HERE
    # ============================================================


def recompensa_2(obs, accion, nueva_obs, evento) -> float:
    """Entorno 2: recoger Y ENTREGAR, con objetos fijos (seis acciones)."""
    # ============================================================
    # START CODE HERE — ENTORNO 2 (DESPUÉS DEL 1)
    # TODO [FUTURO] Premiar entrega exitosa, no confundirla con recogida.
    # TODO [FUTURO] Diferenciar choque, entrega_fallida y sin_efecto.
    # TODO [FUTURO] Considerar el estado agent_has_object antes/después.
    # TODO [FUTURO] Mantener UNA sola política para las dos etapas.
    raise NotImplementedError("TODO: recompensa del entorno 2.")
    # END CODE HERE
    # ============================================================


def recompensa_3(obs, accion, nueva_obs, evento) -> float:
    """Entorno 3: misma tarea que 2, objetos en posiciones aleatorias."""
    # ============================================================
    # START CODE HERE — ENTORNO 3 (DESPUÉS DEL 2)
    # TODO [FUTURO] Generalizar a coordenadas de objetos variables.
    # TODO [FUTURO] Evitar recompensas basadas en posiciones fijas.
    # TODO [FUTURO] Comprobar la invariancia del shaping, si se usa.
    raise NotImplementedError("TODO: recompensa del entorno 3.")
    # END CODE HERE
    # ============================================================


def recompensa_para_entorno(entorno_id: int):
    """Selecciona la recompensa que debe inyectarse en WarehouseEnv."""
    funciones = {1: recompensa_1, 2: recompensa_2, 3: recompensa_3}
    try:
        return funciones[entorno_id]
    except KeyError as exc:
        raise ValueError(f"Entorno desconocido: {entorno_id}") from exc


def crear_entorno(entorno_id: int, **kwargs):
    """Construye WarehouseEnv para un nivel y asigna su recompensa.

    Ejemplos:
        env = crear_entorno(1)
        env = crear_entorno(2, max_steps=500, render_mode="human")

    No se aceptan random_objects, drop ni recompensa en kwargs: los fija
    automáticamente el número de entorno para evitar inconsistencias.
    """
    if any(
        clave in kwargs for clave in ("random_objects", "drop", "recompensa")
    ):
        raise TypeError(
            "No pases random_objects, drop ni recompensa a crear_entorno: "
            "se determinan automáticamente mediante entorno_id."
        )

    # Compatible tanto con python main.py (desde sesion_2)
    # como con python -m sesion_2.main (desde src).
    if __package__:
        from .env import ENTORNOS, WarehouseEnv
    else:
        from env import ENTORNOS, WarehouseEnv

    funcion = recompensa_para_entorno(entorno_id)
    return WarehouseEnv(
        **ENTORNOS[entorno_id],
        recompensa=funcion,
        **kwargs,
    )


def recompensa(obs, accion, nueva_obs, evento) -> float:
    """Fallback para detectar entornos creados sin recompensa explícita.

    IMPORTANTE: en el entorno oficial, WarehouseEnv() sin recompensa usa una
    importación absoluta 'from recompensa import recompensa'. Esa importación
    depende de cómo se ejecute el proyecto. Usar siempre crear_entorno(n).
    """
    raise RuntimeError(
        "Recompensa no configurada. Crea el almacén con "
        "crear_entorno(1), crear_entorno(2) o crear_entorno(3)."
    )
