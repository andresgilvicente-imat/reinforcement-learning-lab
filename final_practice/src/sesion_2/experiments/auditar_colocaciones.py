"""Comprueba las tripletas de objetos registradas en los bancos del nivel 3."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..evaluacion import escribir_json


def _tripleta(fila):
    objetos = fila["objetos_iniciales"]
    if isinstance(objetos, str):
        objetos = json.loads(objetos)
    return tuple(tuple(objeto) for objeto in objetos)


def _leer_csv(ruta):
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return {_tripleta(fila) for fila in csv.DictReader(archivo)}


def auditar(nivel: Path, destino: Path) -> dict:
    """Cuenta coincidencias a la precisión de la observación oficial."""
    entreno, validacion = set(), set()
    for corrida in sorted(nivel.glob("*_seed_*")):
        entreno.update(_leer_csv(corrida / "entrenamiento.csv"))
        validacion.update(_leer_csv(corrida / "mejor_episodios_validacion.csv"))
        parcial = corrida / "episodio_parcial.json"
        if parcial.is_file():
            entreno.add(_tripleta(json.loads(parcial.read_text(encoding="utf-8"))))
    seleccion = set().union(*(_leer_csv(archivo) for archivo in
                              (nivel / "seleccion").glob("*/episodios_eval.csv")))
    test = _leer_csv(nivel / "test_definitivo" / "episodios_eval.csv")
    if not all((entreno, validacion, seleccion, test)):
        raise ValueError("La auditoría requiere evidencia de entrenamiento, validación, selección y test.")
    datos = {
        "colocaciones_entrenamiento": len(entreno),
        "colocaciones_validacion_periodica": len(validacion),
        "colocaciones_seleccion": len(seleccion),
        "colocaciones_test": len(test),
        "test_en_entrenamiento": len(test & entreno),
        "test_en_validacion": len(test & validacion),
        "test_en_seleccion": len(test & seleccion),
    }
    if destino.exists():
        raise FileExistsError(destino)
    escribir_json(destino, datos)
    return datos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nivel", type=Path)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    datos = auditar(args.nivel, args.salida or args.nivel / "auditoria_colocaciones.json")
    print(json.dumps(datos, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
