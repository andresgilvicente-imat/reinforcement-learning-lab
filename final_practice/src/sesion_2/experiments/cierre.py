"""Ejecuta el protocolo registrado de la segunda ronda del almacén."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from ..agente import ConfigDQN
from ..entrenamiento import entrenar, ruta_experimento
from ..evaluacion import escribir_csv, escribir_json, evaluar, leer_configuracion, visualizar
from ..graficas import graficar
from .diagnostico import diagnosticar
from .eficiencia import exportar, leer_episodios

PROTOCOLO = Path(__file__).with_name("protocolo_cierre.json")


def leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _modelo_original(raiz: Path, protocolo: dict, nivel: int) -> Path:
    return raiz / protocolo["niveles"][str(nivel)]["modelo_original"]


def _modelo_binario(cierre: Path, nivel: int, seed: int) -> Path:
    return ruta_experimento(cierre, nivel, "binaria-v2", seed) / "mejor_modelo.zip"


def entrenar_candidato(raiz, cierre, protocolo, nivel, seed):
    p = protocolo["niveles"][str(nivel)]
    if seed not in p["semillas"]:
        raise ValueError("Semilla de entrenamiento fuera del protocolo.")
    if nivel > 1 and not (cierre / f"entorno_{nivel - 1}" / "decision.json").is_file():
        raise ValueError("Completa el nivel anterior antes de entrenar.")
    cfg = leer_configuracion(_modelo_original(raiz, protocolo, nivel))
    origen = _modelo_original(raiz, protocolo, 2) if nivel == 3 else None
    return entrenar(
        entorno_id=nivel, total_timesteps=p["presupuesto"], seed=seed, salida=cierre,
        run_id="binaria-v2", evalua_cada=p["validar_cada"],
        checkpoint_cada=p["presupuesto"] // 2, episodios_eval=protocolo["validacion"]["episodios"],
        seed_eval=protocolo["validacion"]["raiz"],
        limite_validacion=protocolo["validacion"]["limite"], config=ConfigDQN(**cfg["dqn"]),
        representacion="geometrica-binaria", variante=cfg["variante"],
        graficas=True, transferir=origen,
    )


def _evaluar(nivel: int, modelo: Path, salida: Path, bloque: dict, conjunto: str) -> tuple[dict, list[dict]]:
    limite = None if conjunto == "test_cierre" else bloque["limite"]
    evaluar(entorno_id=nivel, modelo=modelo, episodios=bloque["episodios"], seed=bloque["raiz"],
            salida=salida, conjunto=conjunto, limite=limite)
    episodios = leer_episodios(salida / "episodios_eval.csv")
    return exportar(nivel, episodios, salida)


def clave_seleccion(fila: dict) -> tuple:
    exceso = fila["exceso_media"]
    return (fila["tasa_exito"], -fila["tasa_choque"], -fila["tasa_entrega_fallida"],
            -exceso if exceso is not None else -float("inf"))


def seleccionar(raiz, cierre, protocolo, nivel):
    carpeta = cierre / f"entorno_{nivel}"
    if (carpeta / "decision.json").exists():
        raise FileExistsError(carpeta / "decision.json")
    original = _modelo_original(raiz, protocolo, nivel)
    candidatos = [_modelo_binario(cierre, nivel, seed)
                  for seed in protocolo["niveles"][str(nivel)]["semillas"]]
    modelos = {"original": original, **{m.parent.name: m for m in candidatos}}
    datos = {}
    filas = []
    for nombre, modelo in modelos.items():
        p = protocolo["validacion"]
        # Mismo banco de validación para los tres pesos que llegan a selección.
        _evaluar(nivel, modelo, carpeta / "validacion_comun" / nombre, p, "validacion")
        salida = carpeta / "seleccion" / nombre
        metricas, _ = _evaluar(nivel, modelo, salida, protocolo["seleccion"], "seleccion")
        diagnosticar(nivel, modelo, leer_episodios(salida / "episodios_eval.csv"), salida / "diagnostico")
        datos[nombre] = metricas
        config = leer_configuracion(modelo)
        filas.append({"modelo": nombre, "seed": config["seed"], **metricas})
    claves = ["tasa_exito", "tasa_choque", "tasa_entrega_fallida", "exceso_media"]
    candidatas = [datos[m.parent.name] for m in candidatos]
    promedio = {k: (mean(d[k] for d in candidatas) if all(d[k] is not None for d in candidatas)
                    else None) for k in claves}
    mejor = max(candidatos, key=lambda m: clave_seleccion(datos[m.parent.name]))
    mejora = (clave_seleccion(promedio) > clave_seleccion(datos["original"])
              and clave_seleccion(datos[mejor.parent.name]) > clave_seleccion(datos["original"]))
    modelo = mejor if mejora else original
    decision = {"entorno": nivel, "promocion": mejora,
                "elegido": str(modelo.relative_to(raiz)), "original": str(original.relative_to(raiz)),
                "mejor_binario": str(mejor.relative_to(raiz)),
                "media_binaria": promedio, "modelos": datos}
    escribir_csv(carpeta / "seleccion.csv", filas)
    graficar([original.parent, *(m.parent for m in candidatos)], carpeta / "aprendizaje.png")
    from .graficas_cierre import comparacion
    comparacion(datos, carpeta / "seleccion", carpeta / "comparacion_seleccion.png")
    escribir_json(carpeta / "decision.json", decision)
    print(f"E{nivel} | elección mediante selección: {decision['elegido']}", flush=True)
    return decision


def congelar(raiz, cierre):
    destino = cierre / "congelado.json"
    if destino.exists():
        raise FileExistsError(destino)
    niveles = {}
    for n in (1, 2, 3):
        decision = leer_json(cierre / f"entorno_{n}" / "decision.json")
        modelos = {}
        for rol in ("original", "elegido"):
            ruta = raiz / decision[rol]
            modelos[rol] = {"modelo": decision[rol], "sha256": sha256(ruta),
                             "config_sha256": sha256(ruta.parent / "configuracion.json")}
        niveles[str(n)] = modelos
    escribir_json(destino, {"protocolo_sha256": sha256(cierre / "protocolo.json"), "niveles": niveles})


def test_final(raiz, cierre, protocolo, nivel):
    congelado = leer_json(cierre / "congelado.json")
    if sha256(cierre / "protocolo.json") != congelado["protocolo_sha256"]:
        raise ValueError("El protocolo cambió después de la congelación.")
    for modelos in congelado["niveles"].values():
        for ref in modelos.values():
            ruta = raiz / ref["modelo"]
            if (sha256(ruta) != ref["sha256"] or
                    sha256(ruta.parent / "configuracion.json") != ref["config_sha256"]):
                raise ValueError(f"Modelo o configuración alterados después de congelar: {ruta}")
    if nivel > 1 and not (cierre / f"entorno_{nivel - 1}" / "test" / "emparejado.json").is_file():
        raise ValueError("El test del nivel anterior aún no ha terminado.")
    modelos = congelado["niveles"][str(nivel)]
    carpeta = cierre / f"entorno_{nivel}" / "test"
    carpeta.mkdir(parents=True, exist_ok=False)
    datos, filas = {}, {}
    nombres = ("original", "elegido") if modelos["original"] != modelos["elegido"] else ("elegido",)
    for nombre in nombres:
        modelo = raiz / modelos[nombre]["modelo"]
        salida = carpeta / nombre
        datos[nombre], filas[nombre] = _evaluar(nivel, modelo, salida, protocolo["test"], "test_cierre")
        diagnosticar(nivel, modelo, leer_episodios(salida / "episodios_eval.csv"), salida / "diagnostico")
    if len(nombres) == 1:
        datos["original"] = datos["elegido"]
        filas["original"] = filas["elegido"]
    emparejado = []
    for a, b in zip(filas["original"], filas["elegido"], strict=True):
        if (a["seed"], a["pasos_minimos"]) != (b["seed"], b["pasos_minimos"]):
            raise ValueError("El test requiere exactamente los mismos escenarios.")
        emparejado.append({
            "seed": a["seed"], "exito_original": a["exito"], "exito_elegido": b["exito"],
            "evento_original": a["evento_final"], "evento_elegido": b["evento_final"],
            "pasos_minimos": a["pasos_minimos"], "pasos_original": a["pasos_dqn"],
            "pasos_elegido": b["pasos_dqn"],
            "eficiencia_original": a["eficiencia"], "eficiencia_elegido": b["eficiencia"],
        })
    media = datos["elegido"]["pasos_dqn_media_exitos"]
    ejemplos = filas["elegido"]
    exito = min((f for f in ejemplos if f["exito"]), key=lambda f: abs(f["pasos_dqn"] - media))
    semillas = [exito["seed"]]
    fallos = [f for f in ejemplos if not f["exito"]]
    if fallos:
        semillas.append(min(fallos, key=lambda f: f["pasos_dqn"])["seed"])
    visualizar(entorno_id=nivel, modelo=raiz / modelos["elegido"]["modelo"],
               episodios=len(semillas), semillas=semillas, salida=carpeta / "grabaciones")
    from .graficas_cierre import comparacion
    comparacion({n: datos[n] for n in nombres}, carpeta, carpeta / "comparacion.png")
    escribir_csv(carpeta / "emparejado.csv", emparejado)
    informe = {
        "misma_politica": len(nombres) == 1, "modelos": datos,
        "solo_original": sum(x["exito_original"] and not x["exito_elegido"] for x in emparejado),
        "solo_elegido": sum(x["exito_elegido"] and not x["exito_original"] for x in emparejado),
        "exito_en_ambos": sum(x["exito_original"] and x["exito_elegido"] for x in emparejado),
        "cambio_eficiencia_global": datos["elegido"]["eficiencia_global"]
        - datos["original"]["eficiencia_global"],
    }
    escribir_json(carpeta / "emparejado.json", informe)
    print(f"E{nivel} | test: {datos['elegido']['exitos']}/{datos['elegido']['episodios']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, required=True)
    parser.add_argument("--modo", choices=("entrenar", "seleccionar", "congelar", "test"), required=True)
    parser.add_argument("--entorno", type=int, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raiz = args.resultados
    cierre = raiz / "cierre-v2"
    protocolo = leer_json(cierre / "protocolo.json")
    if protocolo != leer_json(PROTOCOLO):
        raise ValueError("El protocolo registrado no coincide con el del código.")
    n = args.entorno
    if n is None and args.modo != "congelar":
        parser.error("--entorno es obligatorio para este modo.")
    if args.modo == "entrenar":
        entrenar_candidato(raiz, cierre, protocolo, n, args.seed)
    elif args.modo == "seleccionar":
        seleccionar(raiz, cierre, protocolo, n)
    elif args.modo == "congelar":
        congelar(raiz, cierre)
    else:
        test_final(raiz, cierre, protocolo, n)


if __name__ == "__main__":
    main()
