# Almacén · Sesión 2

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
