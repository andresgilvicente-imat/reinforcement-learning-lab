"""Evaluación determinista, bancos de episodios y exportación de evidencias."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .agente import VERSIONES_REPRESENTACION, preparar_observaciones
    from .recompensa import VERSION_RECOMPENSA, crear_entorno
else:
    from agente import VERSIONES_REPRESENTACION, preparar_observaciones
    from recompensa import VERSION_RECOMPENSA, crear_entorno

SEMILLAS = {"validacion": 2627, "test": 4242, "demostracion": 7733,
            "seleccion": 19039113, "test_cierre": 19034242}
_DOMINIOS = {nombre: i for i, nombre in enumerate(SEMILLAS, 1)}
OPCIONES_CARGA_DQN = {"replay_buffer_class": None, "exploration_schedule": None}


def semillas_banco(conjunto: str, episodios: int, seed: int | None = None) -> list[int]:
    """Enteros disjuntos por conjunto, semilla del banco e índice de escenario."""
    seed = SEMILLAS[conjunto] if seed is None else seed
    if not 0 <= seed < 2**32 or not 0 < episodios < 2**32:
        raise ValueError("La semilla debe estar en [0, 2**32) y el tamaño en (0, 2**32).")
    comienzo = (_DOMINIOS[conjunto] << 64) | (seed << 32)
    return list(range(comienzo, comienzo + episodios))


def escribir_json(ruta: Path, datos) -> None:
    temporal = ruta.with_suffix(ruta.suffix + ".tmp")
    temporal.write_text(json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    temporal.replace(ruta)


def escribir_csv(ruta: Path, filas: list[dict]) -> None:
    if not filas:
        return
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def leer_configuracion(modelo: Path) -> dict:
    """Los checkpoints comparten la configuración del directorio de ejecución."""
    for carpeta in (modelo.parent, modelo.parent.parent):
        ruta = carpeta / "configuracion.json"
        if ruta.is_file():
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            if (datos["version_representacion"] != VERSIONES_REPRESENTACION.get(datos["representacion"])
                    or datos["version_recompensa"] != VERSION_RECOMPENSA):
                raise ValueError(f"Versión incompatible con el código actual: {ruta}")
            return datos
    raise FileNotFoundError(f"Falta configuracion.json junto al modelo {modelo}.")


def _abrir_entorno(entorno_id: int, representacion: str, variante: str, gamma: float,
                    render_mode=None):
    env = crear_entorno(entorno_id, variante=variante, gamma=gamma, render_mode=render_mode)
    try:
        return preparar_observaciones(env, entorno_id, representacion)
    except Exception:
        env.close()
        raise


def _inicio(seed, observacion_cruda):
    return {
        "seed": seed,
        "retorno": 0.0,
        "pasos": 0,
        "evento_final": "",
        "exito": False,
        "truncado": False,
        "corte_evaluacion": False,
        "recogidas": 0,
        "sin_efecto": 0,
        "paso_recogida": None,
        "pasos_recogida_entrega": None,
        "posicion_inicial": observacion_cruda[:2].tolist(),
        "objetos_iniciales": observacion_cruda[2:8].reshape(3, 2).tolist(),
    }


def _registrar_paso(registro, entorno_id, reward, term, trunc, evento, limite):
    registro["retorno"] += float(reward)
    registro["pasos"] += 1
    registro["sin_efecto"] += evento == "sin_efecto"
    registro["exito"] = term and evento == ("recogida" if entorno_id == 1 else "entrega")
    registro["truncado"] = trunc
    if evento == "recogida":
        registro["recogidas"] += 1
        registro["paso_recogida"] = registro["pasos"]
    if evento == "entrega":
        registro["pasos_recogida_entrega"] = registro["pasos"] - registro["paso_recogida"]
    corte = limite is not None and registro["pasos"] >= limite and not (term or trunc)
    registro["corte_evaluacion"] = corte
    if term or trunc or corte:
        registro["evento_final"] = "truncamiento" if trunc else "corte" if corte else evento
        return True
    return False


def episodios_greedy(modelo, entorno_id, entornos, seeds, *, limite=None,
                     dibujar=None) -> list[dict]:
    """Ejecuta el simulador oficial con inferencia en lotes de escenarios activos."""
    registros = []
    activas = {}
    for indice, (env, seed) in enumerate(zip(entornos, seeds, strict=True)):
        activas[indice], _ = env.reset(seed=seed)
        registros.append(_inicio(seed, env.observacion_inicial))
        if dibujar:
            dibujar(env, registros[indice])
    cache = {}
    while activas:
        claves = {i: obs.tobytes() for i, obs in activas.items()}
        nuevas = {claves[i]: obs for i, obs in activas.items() if claves[i] not in cache}
        if nuevas:
            acciones, _ = modelo.predict(np.stack(list(nuevas.values())), deterministic=True)
            cache.update(zip(nuevas, map(int, acciones), strict=True))
        siguientes = {}
        for i in activas:
            env = entornos[i]
            obs, reward, term, trunc, info = env.step(cache[claves[i]])
            fin = _registrar_paso(registros[i], entorno_id, reward, term, trunc, info["evento"], limite)
            if dibujar:
                dibujar(env, registros[i])
            if not fin:
                siguientes[i] = obs
        activas = siguientes
    return registros


def resumen_episodios(registros: list[dict]) -> dict:
    n = len(registros)
    exitos = [r["pasos"] for r in registros if r["exito"]]
    recogidas = [r["paso_recogida"] for r in registros if r["recogidas"]]
    entregas = [r["pasos_recogida_entrega"] for r in registros
                if r["pasos_recogida_entrega"] is not None]
    pasos = [r["pasos"] for r in registros]

    def media(datos):
        return float(np.mean(datos)) if datos else None

    def tasa(evento):
        return sum(r["evento_final"] == evento for r in registros) / n

    return {
        "episodios": n,
        "tasa_exito": len(exitos) / n,
        "tasa_choque": tasa("choque"),
        "tasa_entrega_fallida": tasa("entrega_fallida"),
        "tasa_truncamiento": tasa("truncamiento"),
        "tasa_corte_evaluacion": tasa("corte"),
        "tasa_recogida": len(recogidas) / n,
        "tasa_recogidas_entregadas": len(entregas) / len(recogidas) if recogidas else None,
        "pasos_hasta_recogida": media(recogidas),
        "pasos_desde_recogida": media(entregas),
        "pasos_medios": media(pasos),
        "desv_pasos": float(np.std(pasos)),
        "pasos_medios_exitos": media(exitos),
        "desv_pasos_exitos": float(np.std(exitos)) if exitos else None,
        "retorno_medio": media([r["retorno"] for r in registros]),
        "fraccion_sin_efecto": sum(r["sin_efecto"] for r in registros) / sum(pasos),
    }


def evaluar_politica(agente, entorno_id, seeds, *, representacion, variante, gamma,
                     limite=None, lote=64):
    registros = []
    for inicio in range(0, len(seeds), lote):
        bloque = seeds[inicio:inicio + lote]
        entornos = [
            _abrir_entorno(entorno_id, representacion, variante, gamma) for _ in bloque
        ]
        try:
            registros.extend(episodios_greedy(agente, entorno_id, entornos, bloque, limite=limite))
        finally:
            for env in entornos:
                env.close()
    return resumen_episodios(registros), registros


def _cargar(modelo: Path, entorno_id: int, device: str):
    from stable_baselines3 import DQN

    config = leer_configuracion(modelo)
    if config["entorno"] != entorno_id:
        raise ValueError(f"El modelo pertenece al entorno {config['entorno']}.")
    agente = DQN.load(modelo, device=device, custom_objects=OPCIONES_CARGA_DQN)
    with _abrir_entorno(entorno_id, config["representacion"], config["variante"],
                        config["dqn"]["gamma"]) as env:
        if (agente.observation_space != env.observation_space
                or agente.action_space != env.action_space):
            raise ValueError("Los espacios del modelo guardado no coinciden con su configuración.")
    return agente, config


def evaluar(*, entorno_id: int, modelo: str | Path, episodios: int,
            seed: int | None = None, salida: str | Path | None = None,
            conjunto: str = "test", device: str = "cpu", limite: int | None = None) -> dict:
    """Reconstruye el preprocesamiento del modelo y mide los eventos oficiales."""
    if limite is not None and (limite <= 0 or conjunto in ("test", "test_cierre")):
        raise ValueError("El test utiliza el horizonte oficial. El límite auxiliar debe ser positivo.")
    seeds = semillas_banco(conjunto, episodios, seed)
    modelo = Path(modelo)
    agente, config = _cargar(modelo, entorno_id, device)
    carpeta = Path(salida) if salida is not None else None
    if carpeta is not None:
        carpeta.mkdir(parents=True, exist_ok=False)
    metricas, registros = evaluar_politica(
        agente, entorno_id, seeds, representacion=config["representacion"],
        variante=config["variante"], gamma=config["dqn"]["gamma"], limite=limite,
    )
    resultado = {"entorno": entorno_id, "conjunto": conjunto,
                 "seed_eval": SEMILLAS[conjunto] if seed is None else seed,
                 "limite_auxiliar": limite, "modelo": str(modelo.resolve()), **metricas}
    if entorno_id == 1:
        # Esta tarea no incluye entrega.
        for clave in ("tasa_recogidas_entregadas", "pasos_desde_recogida"):
            resultado[clave] = None
    if carpeta is not None:
        escribir_json(carpeta / "metricas_eval.json", resultado)
        escribir_csv(carpeta / "episodios_eval.csv", registros)
    return resultado


def visualizar(*, entorno_id: int, modelo: str | Path, episodios: int, seed=None,
               salida: str | Path | None = None, semillas: list[int] | None = None,
               device: str = "cpu", max_fotogramas: int = 160) -> list[dict]:
    """Reproduce episodios reales en ventana o los graba como GIF del render oficial."""
    from PIL import Image

    agente, config = _cargar(Path(modelo), entorno_id, device)
    seeds = semillas if semillas is not None else semillas_banco("demostracion", episodios, seed)
    carpeta = Path(salida) if salida is not None else None
    if carpeta is not None:
        carpeta.mkdir(parents=True, exist_ok=False)
    resultados = []
    env = _abrir_entorno(entorno_id, config["representacion"], config["variante"],
                         config["dqn"]["gamma"], "rgb_array" if carpeta else "human")
    try:
        for i, escenario in enumerate(seeds, 1):
            fotogramas = []
            salto = 1
            if carpeta is not None:
                previo = episodios_greedy(agente, entorno_id, [env], [escenario])[0]
                salto = max(1, (previo["pasos"] + max_fotogramas - 1) // max_fotogramas)

            def dibujar(entorno, registro):
                if carpeta is None:
                    entorno.render()
                elif registro["pasos"] % salto == 0 or registro["evento_final"]:
                    frame = Image.fromarray(entorno.render()).convert("RGB")
                    frame.thumbnail((400, 400))
                    fotogramas.append(frame)

            registro = episodios_greedy(agente, entorno_id, [env], [escenario], dibujar=dibujar)[0]
            resultados.append(registro)
            if carpeta is not None:
                destino = carpeta / f"episodio_{i:02d}_{registro['evento_final']}.gif"
                fotogramas[0].save(destino, save_all=True, append_images=fotogramas[1:],
                                   duration=max(50, 80 // salto), loop=0)
            print(f"Episodio {i} | {registro['evento_final']} | {registro['pasos']} pasos.")
    finally:
        env.close()
    if carpeta is not None:
        escribir_csv(carpeta / "episodios.csv", resultados)
    return resultados
