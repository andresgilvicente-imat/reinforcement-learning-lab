"""Copia los modelos congelados y las evidencias finales a un paquete portable."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZipFile

from .cierre import leer_json, sha256
from ..evaluacion import escribir_csv

INSTRUCCIONES = r"""# Almacén · Sesión 2

Requisitos verificados en Python 3.11. Con el entorno Python activo:

```bash
python -m pip install -r requirements.txt
python -m almacen.main --modo comprobar --entorno 1
```

Cada modelo tiene su configuración original en la misma carpeta. Las rutas
de la corrida original en ese JSON se conservan como metadatos. La carga
usa el archivo local de pesos y la configuración contigua.

```bash
for n in 1 2 3; do
  modelo="modelos/entorno_$n/modelo.zip"
  destino="reproduccion/entorno_$n"
  python -m almacen.main --modo evaluar --entorno "$n" --modelo "$modelo" \
    --conjunto test_cierre --episodios-eval 1000 --resultados "$destino"
  python -m almacen.experiments.eficiencia --entorno "$n" \
    --episodios "$destino/episodios_eval.csv" --salida "$destino"
  python -m almacen.main --modo visualizar --entorno "$n" --modelo "$modelo" \
    --grabacion --episodios-eval 2 --resultados "$destino/grabaciones"
done
```

`resultados/` contiene el test emparejado, el banco histórico, curvas,
diagnósticos y grabaciones. Las semillas completas de reproducción están
en los CSV. `congelado.json` y `protocolo.json` documentan la selección
previa al test. `sha256_modelos.txt` permite comprobar los pesos locales.
"""


def empaquetar(raiz: Path, salida: Path) -> Path:
    cierre = raiz / "cierre-v2"
    congelado = leer_json(cierre / "congelado.json")
    fuentes = Path(__file__).resolve().parents[1]
    salida.mkdir(parents=True, exist_ok=False)
    codigo = salida / "almacen"
    codigo.mkdir()
    for modulo in fuentes.glob("*.py"):
        copy2(modulo, codigo)
    analisis = codigo / "experiments"
    analisis.mkdir()
    for modulo in ("eficiencia.py", "diagnostico.py"):
        copy2(fuentes / "experiments" / modulo, analisis)
    (salida / "README.md").write_text(INSTRUCCIONES, encoding="utf-8")
    resumen = []
    hashes = []
    for nivel in range(1, 4):
        ref = congelado["niveles"][str(nivel)]["elegido"]
        modelo = raiz / ref["modelo"]
        cfg = modelo.parent / "configuracion.json"
        if sha256(modelo) != ref["sha256"] or sha256(cfg) != ref["config_sha256"]:
            raise ValueError(f"El modelo E{nivel} no coincide con el congelado.")
        carpeta = f"entorno_{nivel}"
        entrega = salida / "modelos" / carpeta
        entrega.mkdir(parents=True)
        for origen, nombre in ((modelo, "modelo.zip"), (cfg, "configuracion.json")):
            archivo = entrega / nombre
            copy2(origen, archivo)
            hashes.append(f"{sha256(archivo)}  {archivo.relative_to(salida)}")
        origen = cierre / carpeta
        resultado = salida / "resultados" / carpeta
        resultado.mkdir(parents=True)
        copytree(origen / "test", resultado / "test")
        copytree(cierre / "historico" / carpeta, resultado / "historico")
        for nombre in ("decision.json", "seleccion.csv", "aprendizaje.png", "comparacion_seleccion.png"):
            copy2(origen / nombre, resultado)
        for rol, datos in leer_json(origen / "test" / "emparejado.json")["modelos"].items():
            resumen.append({"entorno": nivel, "rol": rol, **datos})
    (salida / "sha256_modelos.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    cfg = leer_json(salida / "modelos" / "entorno_1" / "configuracion.json")
    versiones = "\n".join(f"{k}=={v}" for k, v in cfg["versiones"].items())
    (salida / "requirements.txt").write_text(versiones + "\n", encoding="utf-8")
    for nombre in ("congelado.json", "protocolo.json"):
        copy2(cierre / nombre, salida)
    escribir_csv(salida / "resumen_test.csv", resumen)
    archivo = salida.with_suffix(".zip")
    with ZipFile(archivo, "x", compression=ZIP_DEFLATED, compresslevel=6) as zip_cierre:
        for ruta in sorted(salida.rglob("*")):
            if ruta.is_file():
                zip_cierre.write(ruta, ruta.relative_to(salida))
    return archivo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    print(empaquetar(args.resultados, args.salida))


if __name__ == "__main__":
    main()
